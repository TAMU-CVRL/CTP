"""Random-access CTP dataset backed by indexed uncompressed TAR assets."""
from collections import OrderedDict
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class ShapeNetTriplet(Dataset):
    def __init__(self, jsonl_file, image_transform=None, prompt='This is a ',
                 num_points=4096, training=True, seed=831, max_open_shards=8, asset_root=None):
        self.root = Path(asset_root).resolve() if asset_root is not None else Path(jsonl_file).resolve().parent
        if not (self.root / 'report.json').is_file():
            raise ValueError('Preparation is incomplete: report.json is missing')
        with open(jsonl_file) as stream:
            self.data = [json.loads(line) for line in stream if line.strip()]
        ids = [r['object_id'] for r in self.data]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Manifest must have one unique row per object and be non-empty')
        if num_points < 1 or max_open_shards < 1:
            raise ValueError('num_points and max_open_shards must be positive')
        self.image_transform, self.prompt = image_transform, prompt
        self.num_points, self.training, self.seed = num_points, training, seed
        self.max_open_shards = max_open_shards
        self._files = OrderedDict()
        self._pid = os.getpid()

    def __len__(self):
        return len(self.data)

    def _read(self, asset):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        name = asset['shard']
        if name in self._files:
            fd = self._files.pop(name)
        else:
            path = (self.root / name).resolve()
            if self.root not in path.parents:
                raise ValueError('Asset path escapes dataset directory')
            fd = os.open(path, os.O_RDONLY)
        self._files[name] = fd
        while len(self._files) > self.max_open_shards:
            _, old = self._files.popitem(last=False)
            os.close(old)
        size, offset = asset['size'], asset['offset']
        if size <= 0 or offset < 0:
            raise ValueError('Invalid asset offset/size')
        chunks = []
        remaining = size
        while remaining:
            block = os.pread(fd, remaining, offset)
            if not block:
                raise IOError(f'Truncated asset: {name}')
            chunks.append(block)
            remaining -= len(block)
            offset += len(block)
        return b''.join(chunks)

    def __getitem__(self, index):
        row = self.data[index]
        if self.training:
            generator = None  # DataLoader seeds each worker's torch RNG.
        else:
            stable = int(hashlib.sha256(f'{self.seed}:{row["object_id"]}'.encode()).hexdigest()[:15], 16)
            generator = torch.Generator().manual_seed(stable)
        # Same stored image-caption pair in training and evaluation.
        view = row['views'][0]
        xyz = np.load(io.BytesIO(self._read(row['point'])), allow_pickle=False)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 1 or not np.isfinite(xyz).all():
            raise ValueError(f'Invalid point cloud: {row["object_id"]}')
        points = torch.from_numpy(xyz.astype(np.float32, copy=False))
        count = min(len(points), self.num_points)
        if len(points) > self.num_points:
            points = points[torch.randperm(len(points), generator=generator)[:self.num_points]]
        elif len(points) < self.num_points:
            points = torch.cat([points, points.new_zeros(self.num_points-len(points), 3)])
        with Image.open(io.BytesIO(self._read(view))) as im:
            image = im.convert('RGB')
        if self.image_transform is not None:
            image = self.image_transform(image)
        return {'object_id': row['object_id'], 'label': self.prompt + row['label'],
                'caption': view['captions'][0], 'image': image,
                'lidar': points, 'lidar_mask': torch.arange(self.num_points) < count}

    def close(self):
        for fd in getattr(self, '_files', {}).values():
            os.close(fd)
        self._files = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_files'] = OrderedDict()
        return state

    def __del__(self):
        self.close()
