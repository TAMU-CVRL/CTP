"""Controlled object-level adaptations, not complete published pipelines."""
import torch
import torch.nn.functional as F


def clip2_loss(text, image, point, scale, text_ids):
    """Directional T->P semantic and I->P instance losses (equal weights).

    Same tokenized texts (class proxies or captions) are excluded as semantic negatives; diagonal
    positives remain. Temperature scales every candidate consistently.
    """
    n = len(point)
    if text.shape != image.shape or text.shape != point.shape or len(text_ids) != n:
        raise ValueError('CLIP2 requires aligned features and text proxies')
    same = (text_ids[:, None, :] == text_ids[None, :, :]).all(-1)
    diagonal = torch.eye(n, device=point.device, dtype=torch.bool)
    semantic = (scale * (text @ point.T)).masked_fill(same & ~diagonal, -torch.inf)
    target = torch.arange(n, device=point.device)
    lt = F.cross_entropy(semantic, target)
    li = F.cross_entropy(scale * (image @ point.T), target)
    return (lt + li) / 2, {'semantic_loss': lt.detach(), 'instance_loss': li.detach()}


def lidarclip_loss(point, image):
    """Regress raw frozen image features; do not normalize the teacher target."""
    return F.mse_loss(point.float(), image.detach().float())
