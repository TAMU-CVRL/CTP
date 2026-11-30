"""Create the eight-class nuScenes evaluation overlay without changing training."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from main.eval_protocol import NUSCENES_CLASSES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--vehicle-text',choices=['vehicle','car'],default='vehicle')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    classes=['vehicle','pedestrian','bicycle','trailer','construction','motorcycle','barrier','trafficcone']
    rows=[]
    for line in a.source.open():
        row=json.loads(line)
        if row['label'] not in NUSCENES_CLASSES:continue
        if row['label'] in ['car','truck','bus']:row['label']='vehicle'
        for k in ['image_path','lidar_path']:
            path=Path(row[k]);row[k]=str(path if path.is_absolute() else (a.source.parent/path).resolve())
        rows.append(row)
    counts=collections.Counter(r['label'] for r in rows)
    assert len(rows)==10400 and counts['vehicle']==5979 and set(counts)==set(classes)
    a.output.mkdir(parents=True)
    manifest=a.output/'eval.jsonl'
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    overlay={'Dataset':{'val_data_path':str(manifest.resolve())},'Eval':{
        'name':'nuscenes_vehicle' if a.vehicle_text=='vehicle' else 'nuscenes_vehicle_car','nuscenes_legacy10':False,'classes':classes,
        'filter_gt_to_classes':False,'class_prompt':'This is a {}',
        'class_text':{} if a.vehicle_text=='vehicle' else {'vehicle':'car'},'seed':42,'batch_size':32}}
    (a.output/'eval_config.yaml').write_text(yaml.safe_dump(overlay,sort_keys=False))
    (a.output/'protocol.json').write_text(json.dumps({'counts':dict(counts),
        'source_sha256':hashlib.sha256(a.source.read_bytes()).hexdigest(),
        'mapping':{'car':'vehicle','truck':'vehicle','bus':'vehicle'},'vehicle_text':a.vehicle_text},indent=2))
    print(a.output/'eval_config.yaml')


if __name__=='__main__':main()
