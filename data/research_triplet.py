"""SDK-free, deterministic research reader for prepared disk assets and ShapeNet."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, default_collate
from data.shapenet_triplet import ShapeNetTriplet


def stable_seed(seed, object_id, epoch=0):
    return int(hashlib.sha256(f'{seed}:{object_id}:{epoch}'.encode()).hexdigest()[:15], 16)


def sample_points(points, budget, seed, short_cloud_policy="zero_pad", sampling_method="random"):
    if sampling_method not in ("random", "fps"):
        raise ValueError("Unknown sampling_method")
    if short_cloud_policy not in ("zero_pad", "repeat"):
        raise ValueError("Unknown short_cloud_policy")
    if (budget != 'all' and (not isinstance(budget, int) or budget < 1)) or points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not torch.isfinite(points).all():
        raise ValueError('Need a positive budget and finite nonempty XYZ')
    if budget == 'all':
        return points, torch.ones(len(points), dtype=torch.bool, device=points.device)
    # A single permutation for every budget gives nested subsets, including N>=size.
    generator = torch.Generator().manual_seed(seed)
    count = min(len(points), budget)
    if sampling_method == "fps" and len(points) > budget:
        from utils.pc_utils import farthest_point_sampling
        sampled = farthest_point_sampling(points, npoint=count, random_start=False)
    else:
        sampled = points[torch.randperm(len(points), generator=generator)[:count]]
    if short_cloud_policy == "repeat" and count < budget:
        extra = torch.randint(count, (budget-count,), generator=generator)
        sampled = torch.cat([sampled, sampled[extra]])
        return sampled, torch.ones(budget, dtype=torch.bool, device=points.device)
    sampled = torch.cat([sampled, sampled.new_zeros(budget-count, 3)])
    return sampled, torch.arange(budget) < count


def collate_triplets(samples):
    """Pad to the batch maximum without dropping points; masks exclude padding."""
    if not samples:
        raise ValueError('Cannot collate an empty batch')
    size = max(len(s['lidar']) for s in samples)
    padded = []
    for sample in samples:
        row = dict(sample)
        points, mask = row['lidar'], row['lidar_mask']
        if not len(points) or mask.shape != (len(points),) or not mask.any():
            raise ValueError('Each cloud needs valid points and a matching mask')
        row['lidar'] = torch.cat([points, points.new_zeros(size-len(points), 3)])
        row['lidar_mask'] = torch.cat([mask, mask.new_zeros(size-len(mask))])
        padded.append(row)
    return default_collate(padded)


class ResearchTriplet(Dataset):
    def __init__(self, manifest, kind, image_transform, num_points=2048, seed=831,
                 training=False, asset_root=None, coordinate_mode='center', minimum_points=0, short_cloud_policy='zero_pad', sampling_method='random'):
        self.root = Path(asset_root or Path(manifest).resolve().parent)
        self.kind, self.transform = kind, image_transform
        self.num_points, self.seed, self.training, self.epoch = num_points, seed, training, 0
        if short_cloud_policy not in ("zero_pad", "repeat"):
            raise ValueError("Unknown short_cloud_policy")
        if sampling_method not in ("random", "fps"):
            raise ValueError("Unknown sampling_method")
        self.sampling_method = sampling_method
        self.short_cloud_policy = short_cloud_policy
        self.coordinate_mode = coordinate_mode
        with open(manifest) as f: self.rows = [json.loads(l) for l in f if l.strip()]
        if minimum_points:
            # Use saved counts when present; otherwise inspect NPY headers, no point synthesis.
            self.rows = [r for r in self.rows if self._count(r) >= minimum_points]
        if not self.rows: raise ValueError('Empty dataset after filtering')
        if kind == 'shapenet':
            if coordinate_mode != 'source': raise ValueError('ShapeNet shards are already normalized; use source')
            self.assets = ShapeNetTriplet(manifest, training=False, asset_root=asset_root)
        elif coordinate_mode not in ('source','center','unit_sphere'):
            raise ValueError('Invalid coordinate_mode')

    def _count(self, row):
        if 'point' in row: return row['point']['count']
        if 'lidar_point_count' in row: return row['lidar_point_count']
        return len(np.load(self.root/row['lidar_path'], mmap_mode='r', allow_pickle=False))

    def set_epoch(self, epoch): self.epoch = epoch
    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        oid = row.get('object_id')
        if oid is None:
            if 'laser_object_id' in row:
                oid = f'{row["segment_id"]}:{row["timestamp"]}:{row["laser_object_id"]}'
            else: oid = row['lidar_path']
        seed = stable_seed(self.seed, oid, self.epoch if self.training else 0)
        if self.kind == 'shapenet':
            import io
            # Same stored image-caption pair in training and evaluation.
            view = row['views'][0]
            caption = view['captions'][0]
            xyz = np.load(io.BytesIO(self.assets._read(row['point'])), allow_pickle=False)
            image = Image.open(io.BytesIO(self.assets._read(view))).convert('RGB')
        else:
            xyz = np.load(self.root/row['lidar_path'], allow_pickle=False)
            image = Image.open(self.root/row['image_path']).convert('RGB')
            caption = row.get('caption','')
        points = torch.as_tensor(np.asarray(xyz[:, :3]).copy(), dtype=torch.float32)
        raw_count = len(points)
        unique_count = len(torch.unique(points, dim=0))
        if self.coordinate_mode in ('center','unit_sphere'):
            points = points-points.mean(0)
        if self.coordinate_mode == 'unit_sphere':
            points = points/points.norm(dim=1).max().clamp_min(1e-8)
        points, mask = sample_points(points, self.num_points, seed, self.short_cloud_policy, self.sampling_method)
        return {'object_id':str(oid), 'label':row['label'], 'caption':caption,
                'image':self.transform(image), 'lidar':points, 'lidar_mask':mask,
                'raw_point_count':raw_count, 'unique_point_count':unique_count,
                'group_id':row.get('scene_token',row.get('segment_id',row.get('sequence_id',str(oid))))}
