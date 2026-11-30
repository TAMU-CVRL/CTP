"""Point validity bookkeeping independent of dataset SDKs and CUDA extensions."""

from functools import partial

import torch


def transform_lidar_with_mask(points, transform):
    """Apply the existing sampler and identify padding by length, not coordinates."""
    lidar = transform(points)
    base_transform = transform
    while isinstance(base_transform, partial):
        base_transform = base_transform.func
    valid_count = lidar.shape[0]
    if getattr(base_transform, "pads_with_zeros", False):
        valid_count = min(points.shape[0], valid_count)
    mask = torch.arange(lidar.shape[0], device=lidar.device) < valid_count
    return lidar, mask
