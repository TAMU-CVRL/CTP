"""Stream ULIP archives into indexed, uncompressed TARs for object-level CTP.

Run on storage containing the source assets. Requires numpy, Pillow, ijson; no GPU or torch.
Each archive is a restartable unit. Raw inputs are never modified.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tarfile

import numpy as np
from PIL import Image

VERSION = 1
RGB_NAME = re.compile(r"^(\d{8}-[A-Za-z0-9]+)_r_(\d+)\.png$")


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def rank(value, seed):
    return hashlib.sha256(f'{seed}:{value}'.encode()).hexdigest()


def caption_views(path):
    import ijson
    with path.open('rb') as stream:
        yield from ijson.kvitems(stream, '')


def add_asset(archive, name, payload):
    # USTAR, short ASCII names: exactly one 512-byte header per member.
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    offset = archive.offset + 512
    archive.addfile(info, io.BytesIO(payload))
    return {'offset': offset, 'size': len(payload)}


def prepare_catalog(source, output, views, seed, items=None):
    """Select deterministic views; retain all captions for each selected view."""
    db_path = output / 'catalog.sqlite'
    if db_path.exists():
        return
    selected = defaultdict(dict)
    ids = {Path(x).stem for x in (source / 'train.txt').read_text().split()}
    ids |= {Path(x).stem for x in (source / 'test.txt').read_text().split()}
    for key, captions in items if items is not None else caption_views(source / 'ULIP-shapenet_triplets_captions.json'):
        name = PurePosixPath(key).name
        match = RGB_NAME.fullmatch(name)
        if not match or match[1] not in ids:
            continue
        if not isinstance(captions, list):
            raise ValueError(f'Expected caption list: {key}')
        captions = list(dict.fromkeys(c.strip() for c in captions if isinstance(c, str) and c.strip()))
        if not captions:
            continue
        choices = selected[match[1]]
        if name in choices and choices[name] != captions:
            raise ValueError(f'Conflicting captions for {name}')
        choices[name] = captions
        if len(choices) > views:
            del choices[max(choices, key=lambda x: rank(x, seed))]
    tmp = output / 'catalog.sqlite.tmp'
    if tmp.exists():
        tmp.unlink()
    with sqlite3.connect(tmp) as db:
        db.execute('CREATE TABLE views (name TEXT PRIMARY KEY, object_id TEXT, captions TEXT)')
        db.execute('CREATE INDEX objects ON views(object_id)')
        for oid, records in sorted(selected.items()):
            db.executemany('INSERT INTO views VALUES (?, ?, ?)',
                           [(name, oid, json.dumps(caps)) for name, caps in sorted(records.items())])
    tmp.replace(db_path)
    print(f'Caption catalog: {len(selected)} objects, {sum(map(len, selected.values()))} views', flush=True)


def process_archive(task):
    source_path, output, kind, image_size = task
    source_path, output = Path(source_path), Path(output)
    name = 'points' if kind == 'points' else source_path.name.removesuffix('.tar.gz')
    target = output / 'shards' / f'{name}.tar'
    index = target.with_suffix('.index.json')
    if target.exists() and index.exists():
        data = json.loads(index.read_text())
        if data['archive_bytes'] != target.stat().st_size:
            raise ValueError(f'Completed shard size changed: {target}')
        print(f'Reuse {target.name}', flush=True)
        return str(index)
    records = {}
    with sqlite3.connect(f'file:{output / "catalog.sqlite"}?mode=ro', uri=True) as db:
        wanted = {row[0] for row in db.execute('SELECT DISTINCT object_id FROM views')} if kind == 'points' else None
        tmp = target.with_suffix('.tar.tmp')
        with tarfile.open(source_path, 'r|gz') as src, tarfile.open(tmp, 'w', format=tarfile.USTAR_FORMAT) as dest:
            # Streaming TAR avoids a giant member index and never extracts paths.
            for member in src:
                if not member.isfile():
                    continue
                filename = PurePosixPath(member.name).name
                if kind == 'points':
                    oid = Path(filename).stem
                    if not filename.endswith('.npy') or oid not in wanted:
                        continue
                    xyz = np.load(io.BytesIO(src.extractfile(member).read()), allow_pickle=False)
                    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 1 or not np.isfinite(xyz).all():
                        raise ValueError(f'Invalid XYZ: {member.name}')
                    xyz = xyz.astype(np.float32)
                    center = xyz.mean(axis=0)
                    centered = xyz - center
                    radius = float(np.linalg.norm(centered, axis=1).max())
                    if not np.isfinite(radius) or radius <= 0:
                        raise ValueError(f'Degenerate point cloud: {member.name}')
                    payload = io.BytesIO()
                    np.save(payload, centered / radius, allow_pickle=False)
                    key = oid
                    meta = {'count': len(xyz), 'center': center.tolist(), 'radius': radius}
                    asset_name = oid + '.npy'
                else:
                    if not RGB_NAME.fullmatch(filename):
                        continue  # Excludes depth maps, thumbnails, etc.
                    row = db.execute('SELECT object_id FROM views WHERE name=?', (filename,)).fetchone()
                    if row is None:
                        continue
                    with Image.open(io.BytesIO(src.extractfile(member).read())) as im:
                        rgba = im.convert('RGBA')
                        rgb = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
                        rgb.alpha_composite(rgba)
                        rgb = rgb.convert('RGB')
                        # Original release images are square; preserve aspect otherwise.
                        rgb.thumbnail((image_size, image_size), getattr(Image, 'Resampling', Image).LANCZOS)
                        canvas = Image.new('RGB', (image_size, image_size), 'white')
                        canvas.paste(rgb, ((image_size-rgb.width)//2, (image_size-rgb.height)//2))
                        payload = io.BytesIO()
                        canvas.save(payload, format='JPEG', quality=95, subsampling=0)
                    key, meta, asset_name = filename, {'object_id': row[0]}, filename[:-4] + '.jpg'
                if key in records:
                    raise ValueError(f'Duplicate asset in {source_path}: {key}')
                records[key] = {**meta, **add_asset(dest, asset_name, payload.getvalue()),
                                'shard': f'shards/{target.name}'}
        tmp.replace(target)
    write_json(index, {'archive_bytes': target.stat().st_size, 'records': records})
    print(f'Prepared {target.name}: {len(records)} assets', flush=True)
    return str(index)


def finalize(source, output, seed):
    points = json.loads((output / 'shards/points.index.json').read_text())['records']
    images = {}
    for path in sorted((output / 'shards').glob('shapenet_rgb_chunk_*.index.json')):
        rows = json.loads(path.read_text())['records']
        if images.keys() & rows.keys():
            raise ValueError('Duplicate RGB views across shards')
        images.update(rows)
    taxonomy = {r['synsetId']: r['name'].split(',')[0] for r in json.loads((source / 'taxonomy.json').read_text())}
    objects = defaultdict(list)
    missing_views = []
    with sqlite3.connect(output / 'catalog.sqlite') as db:
        for name, oid, captions in db.execute('SELECT name, object_id, captions FROM views ORDER BY object_id, name'):
            if name in images:
                objects[oid].append({**images[name], 'name': name, 'captions': json.loads(captions)})
            else:
                missing_views.append(name)
        expected = {row[0] for row in db.execute('SELECT DISTINCT object_id FROM views')}
    usable = sorted(points.keys() & objects.keys())
    if not usable:
        raise ValueError('No complete triplets were found')
    groups = defaultdict(list)
    for oid in usable:
        groups[oid.split('-')[0]].append(oid)
    splits = {}
    # Stratified custom 90/5/5 object split. Tiny categories stay in training.
    for ids in groups.values():
        ids.sort(key=lambda x: rank(x, seed))
        holdout = max(1, round(len(ids) * .05)) if len(ids) >= 3 else 0
        for i, oid in enumerate(ids):
            splits[oid] = 'val' if i < holdout else 'test' if i < 2*holdout else 'train'
    handles = {s: (output / f'{s}.jsonl.tmp').open('w') for s in ('train', 'val', 'test')}
    counts = dict.fromkeys(handles, 0)
    try:
        for oid in usable:
            category = oid.split('-')[0]
            record = {'object_id': oid, 'synset_id': category, 'label': taxonomy[category],
                      'point': points[oid], 'views': objects[oid]}
            handles[splits[oid]].write(json.dumps(record, ensure_ascii=False) + '\n')
            counts[splits[oid]] += 1
    finally:
        for stream in handles.values():
            stream.close()
    for split in handles:
        (output / f'{split}.jsonl.tmp').replace(output / f'{split}.jsonl')
    train_ids = set((source / 'train.txt').read_text().split())
    test_ids = set((source / 'test.txt').read_text().split())
    write_json(output / 'classes.json', sorted({taxonomy[c] for c in groups}))
    report = {'format_version': VERSION, 'objects': len(usable), 'splits': counts,
              'views': sum(len(objects[k]) for k in usable), 'seed': seed,
              'split_protocol': 'custom category-stratified 90/5/5 by object; NOT official benchmark split',
              'source_split_overlap': len(train_ids & test_ids),
              'source_listed_objects_without_selected_captions': len(train_ids | test_ids) - len(expected),
              'missing_points': sorted(expected - points.keys()),
              'objects_without_selected_images': sorted(expected - objects.keys()),
              'missing_selected_views': missing_views,
              'point_normalization': 'XYZ float32, subtract centroid, divide max Euclidean radius',
              'image_encoding': 'JPEG quality95 subsampling0; white alpha composite; square letterbox'}
    write_json(output / 'report.json', report)
    print(f'Complete: {len(usable)} objects, splits={counts}, missing views={len(missing_views)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--views', type=int, default=4)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=831)
    args = parser.parse_args()
    if min(args.workers, args.views, args.image_size) < 1:
        parser.error('workers, views and image-size must be positive')
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents:
        parser.error('output must be separate from the raw input directory')
    images = sorted((source / 'rgb_depth_rendered_images').glob('shapenet_rgb_chunk_*.tar.gz'))
    inputs = [source / p for p in ('train.txt', 'test.txt', 'taxonomy.json',
              'ULIP-shapenet_triplets_captions.json', 'shapenet_pc/shapenet_pc.tar.gz')] + images
    if not images or not all(p.is_file() for p in inputs):
        parser.error('Required source files are missing')
    output.mkdir(parents=True, exist_ok=True)
    # Prevent simultaneous writers in one preparation directory (Linux).
    import fcntl
    with (output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = {'version': VERSION, 'source': str(source), 'views': args.views,
                     'image_size': args.image_size, 'seed': args.seed,
                     'inputs': {str(p.relative_to(source)): [p.stat().st_size, p.stat().st_mtime_ns] for p in inputs}}
        settings = output / 'preparation.json'
        if settings.exists() and json.loads(settings.read_text()) != signature:
            raise ValueError('Source/settings changed; choose a new output directory')
        write_json(settings, signature)
        (output / 'shards').mkdir(exist_ok=True)
        prepare_catalog(source, output, args.views, args.seed)
        process_archive((source / 'shapenet_pc/shapenet_pc.tar.gz', output, 'points', args.image_size))
        tasks = [(p, output, 'images', args.image_size) for p in images]
        if args.workers == 1:
            for task in tasks:
                process_archive(task)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(process_archive, tasks))
        finalize(source, output, args.seed)


if __name__ == '__main__':
    main()
