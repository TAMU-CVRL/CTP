"""Adapt the official LitePT-S encoder to CTP's object-level embeddings."""

import math

import torch
from torch import nn


def _build_backbone(drop_path, shuffle_orders):
    try:
        from .vendor.model import GridPooling, LitePT
    except (ImportError, OSError) as exc:
        raise ImportError(
            "LitePT-S requires compatible spconv, torch-scatter, flash-attn, "
            "timm and addict installations. See models/litept/README.md. "
            f"Original import error: {exc}"
        ) from exc
    # Retain official Small widths/depths/attention; XYZ input, no decoder.
    backbone = LitePT(
        in_channels=3, enc_mode=True,
        drop_path=drop_path, shuffle_orders=shuffle_orders,
    )
    # Upstream does not forward its top-level flag to GridPooling. Set it on
    # every pooling stage too, otherwise eval still randomizes serialization.
    for module in backbone.modules():
        if isinstance(module, GridPooling):
            module.shuffle_orders = shuffle_orders
    return backbone


def pack_points(xyz, valid_mask=None, grid_size=0.05):
    """Pack [B,3,N] XYZ and voxel-average duplicate cells within each object.

    Coordinates retain their original units and reference frame. Only integer
    grid coordinates are shifted to a per-object origin. An omitted mask means
    ALL points are real; a point at (0,0,0) is never implicitly removed.
    """
    if not math.isfinite(grid_size) or grid_size <= 0:
        raise ValueError("grid_size must be finite and positive")
    if xyz.ndim != 3 or xyz.shape[1] != 3 or min(xyz.shape) == 0:
        raise ValueError("LitePT-S expects non-empty XYZ with shape [B,3,N]")
    if not xyz.is_floating_point():
        raise ValueError("XYZ must be floating point")
    batch_size, _, npoints = xyz.shape
    if valid_mask is None:
        valid_mask = torch.ones((batch_size, npoints), dtype=torch.bool, device=xyz.device)
    if valid_mask.shape != (batch_size, npoints) or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean with shape [B,N]")
    if valid_mask.device != xyz.device:
        raise ValueError("valid_mask and XYZ must be on the same device")
    if not valid_mask.any(dim=1).all():
        raise ValueError("Every point cloud must contain at least one valid point")

    coords = xyz.transpose(1, 2)[valid_mask].float()
    if not torch.isfinite(coords).all():
        raise ValueError("Valid XYZ coordinates must be finite")
    batch = torch.arange(batch_size, device=xyz.device)[:, None].expand(-1, npoints)[valid_mask]
    # Voxel membership is discrete; retain gradients through voxel averaging.
    with torch.no_grad():
        origins = coords.new_full((batch_size, 3), float("inf"))
        origins.scatter_reduce_(0, batch[:, None].expand(-1, 3), coords, reduce="amin")
        grid = torch.floor((coords - origins[batch]) / grid_size)
        # Official serialization supports at most 16 bits per coordinate.
        if grid.max() >= 65535:
            raise ValueError("Point cloud extent exceeds LitePT serialization range; increase grid_size")
        cells = torch.cat([batch[:, None], grid.long()], dim=1)
        cells, inverse, counts = torch.unique(
            cells, dim=0, sorted=True, return_inverse=True, return_counts=True,
        )
    coord = coords.new_zeros((cells.shape[0], 3)).index_add(0, inverse, coords)
    coord = coord / counts[:, None]
    return {
        "coord": coord.contiguous(),
        "feat": coord.contiguous(),
        "grid_coord": cells[:, 1:].contiguous(),
        "batch": cells[:, 0].contiguous(),
        "grid_size": grid_size,
    }


def pool_objects(features, batch, batch_size, pooling="mean"):
    """Pool encoded voxels to exactly one embedding per input object."""
    if features.ndim != 2 or batch.shape != (features.shape[0],):
        raise ValueError("Expected features [V,C] and batch [V]")
    if batch.dtype != torch.long or batch.device != features.device:
        raise ValueError("Encoded batch must be int64 on the feature device")
    if batch.numel() == 0 or batch.min() < 0 or batch.max() >= batch_size:
        raise ValueError("Invalid encoded object indices")
    counts = torch.bincount(batch, minlength=batch_size)
    if (counts == 0).any():
        raise ValueError("LitePT dropped an object during encoding")
    if pooling == "mean":
        pooled = features.new_zeros((batch_size, features.shape[1]))
        return pooled.index_add(0, batch, features) / counts[:, None]
    if pooling == "max":
        pooled = features.new_full((batch_size, features.shape[1]), -float("inf"))
        return pooled.scatter_reduce(
            0, batch[:, None].expand_as(features), features, reduce="amax",
        )
    raise ValueError("pooling must be 'mean' or 'max'")


class LitePTEncoder(nn.Module):
    output_dim = 504
    accepts_point_mask = True

    def __init__(self, grid_size=0.05, pooling="mean", drop_path=0.3, shuffle_orders=False):
        super().__init__()
        if not math.isfinite(grid_size) or grid_size <= 0:
            raise ValueError("grid_size must be finite and positive")
        if pooling not in ("mean", "max"):
            raise ValueError("pooling must be 'mean' or 'max'")
        if not 0 <= drop_path < 1:
            raise ValueError("drop_path must be in [0,1)")
        self.grid_size = grid_size
        self.pooling = pooling
        self.backbone = _build_backbone(drop_path, shuffle_orders)

    def forward(self, xyz, valid_mask=None):
        packed = pack_points(xyz, valid_mask, self.grid_size)
        self.last_voxel_counts = torch.bincount(packed["batch"], minlength=xyz.shape[0]).detach()
        point = self.backbone(packed)
        result = pool_objects(point.feat, point.batch, xyz.shape[0], self.pooling)
        if result.shape != (xyz.shape[0], self.output_dim):
            raise ValueError(f"Unexpected LitePT-S output shape: {tuple(result.shape)}")
        return result
