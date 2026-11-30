import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.objectives import joint_loss, pairwise_loss, classification_logits, geometry_metrics

from models.legacy_objectives import LegacyObjectives


class ctp(LegacyObjectives, nn.Module):
    def __init__(self, text_encoder, image_encoder, lidar_encoder, loss_fn, alpha=1/3, beta=1/3, gamma=1/3, tau=1/2, masked=True, objective_options=None, fusion_weight=None, max_logit_scale=100.):
        super().__init__()
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.lidar_encoder = lidar_encoder
        self.projector = nn.Linear(getattr(lidar_encoder, "output_dim", 1024), 512)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.tau = tau if fusion_weight is None else fusion_weight
        self.objective_options = dict(objective_options or {})
        self.max_logit_scale = max_logit_scale
        self.masked = masked
        self.loss_fn = loss_fn
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, text_ids, image, lidar, lidar_mask=None, return_loss=False, candidate_seed=831):
        if getattr(self.lidar_encoder, "accepts_point_mask", False):
            lidar_features = self.lidar_encoder(lidar, valid_mask=lidar_mask)
        else:
            lidar_features = self.lidar_encoder(lidar)
        lidar_features = self.projector(lidar_features) # project to match text feature dimension
        image_features = self.image_encoder(image)
        if return_loss and self.loss_fn == 'lidarclip_mse':
            # Regress raw CLIP features; normalizing would change the teacher target.
            if torch.distributed.is_initialized():
                raise ValueError('Transfer baseline queue currently supports one GPU')
            with torch.autocast(device_type=lidar_features.device.type, enabled=False):
                from models.transfer_objectives import lidarclip_loss
                loss = lidarclip_loss(lidar_features, image_features)
            return loss, {'teacher_norm': image_features.float().norm(dim=-1).mean().detach(),
                          'point_norm': lidar_features.float().norm(dim=-1).mean().detach()}
        text_features = self.text_encoder(text_ids)
        # Encoder matmuls can use BF16, but normalize in FP32 for shared-space scores.
        # This avoids rounding vector norms in BF16 before casting the loss to FP32.
        with torch.autocast(device_type=lidar_features.device.type, enabled=False):
            text_features = F.normalize(text_features.float(), dim=-1)
            image_features = F.normalize(image_features.float(), dim=-1)
            lidar_features = F.normalize(lidar_features.float(), dim=-1)

        if return_loss and self.loss_fn == 'clip2':
            if torch.distributed.is_initialized():
                raise ValueError('Transfer baseline queue currently supports one GPU')
            from models.transfer_objectives import clip2_loss
            with torch.autocast(device_type=lidar_features.device.type, enabled=False):
                scale = self.logit_scale.exp().clamp(max=self.max_logit_scale)
                loss, stats = clip2_loss(text_features, image_features, lidar_features, scale, text_ids)
                stats.update(geometry_metrics(text_features, image_features, lidar_features))
                stats['scale'] = scale.detach()
            return loss, stats
        if return_loss:
            if torch.distributed.is_initialized():
                from torch.distributed.nn.functional import all_gather
                text_features, image_features, lidar_features = [
                    torch.cat(all_gather(v.contiguous()), dim=0)
                    for v in (text_features, image_features, lidar_features)]
            if self.loss_fn in ('pairwise', 'joint'):
                with torch.autocast(device_type=text_features.device.type, enabled=False):
                    text_features, image_features, lidar_features = [v.float() for v in (text_features, image_features, lidar_features)]
                    scale = self.logit_scale.exp().clamp(max=self.max_logit_scale)
                    if self.loss_fn == 'pairwise':
                        loss = pairwise_loss(text_features, image_features, lidar_features, scale)
                        stats = {'scale': scale.detach()}
                    else:
                        loss, stats = joint_loss(text_features, image_features, lidar_features, scale,
                                                 candidate_seed=candidate_seed, **self.objective_options)
                    stats.update(geometry_metrics(text_features, image_features, lidar_features))
            else:
                loss, _ = self.get_loss(text_features, image_features, lidar_features)
                stats = {'scale': self.logit_scale.exp().detach()}
            return loss, stats
        return text_features, image_features, lidar_features

    def classify(self, text_features, image_features, lidar_features, mode='point', fusion_weight=None):
        return classification_logits(text_features, image_features, lidar_features, mode,
                                     self.tau if fusion_weight is None else fusion_weight,
                                     self.logit_scale.exp().clamp(max=self.max_logit_scale))

    def get_loss(self, text_features, image_features, lidar_features):
        if self.loss_fn == 'pairwise':
            return pairwise_loss(text_features, image_features, lidar_features, self.logit_scale.exp().clamp(max=self.max_logit_scale)), None
        if self.loss_fn == 'joint':
            return joint_loss(text_features, image_features, lidar_features,
                              self.logit_scale.exp().clamp(max=self.max_logit_scale), **self.objective_options)[0], None
        if self.loss_fn != 'cosine_matrix_loss_eval' and not (len(text_features) == len(image_features) == len(lidar_features)):
            raise ValueError('Training loss requires aligned batches; use classify() for class prototypes')
        loss = None
        logits_eval = None
        # matrix loss
        if self.loss_fn == 'cosine_matrix_loss':
            loss = self.cosine_matrix_loss(text_features, image_features, lidar_features)
        elif self.loss_fn == 'cosine_matrix_loss_eval':
            logits_eval = self.cosine_matrix_loss_eval(text_features, image_features, lidar_features)
        # tensor loss
        elif self.loss_fn == 'l2_tensor_loss':
            loss, logits_eval = self.l2_tensor_loss(text_features, image_features, lidar_features)
        elif self.loss_fn == 'cosine_tensor_loss':
            loss, logits_eval = self.cosine_tensor_loss(text_features, image_features, lidar_features)
        else:
            raise Exception(f'Unknown loss function: {self.loss_fn}')
        return loss, logits_eval


    @property
    def param_count(self):
        n = sum(p.numel() for p in self.parameters())
        if n >= 1e9:
            return f"{n/1e9:.2f}B"
        elif n >= 1e6:
            return f"{n/1e6:.2f}M"
        elif n >= 1e3:
            return f"{n/1e3:.2f}K"
        else:
            return str(n)
