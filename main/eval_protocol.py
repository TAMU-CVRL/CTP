"""Explicit classification vocabulary and GT filtering; no changes to training."""
import copy
from collections import Counter
NUSCENES_CLASSES = ['car','truck','bus','pedestrian','bicycle','trailer','construction','motorcycle','barrier','trafficcone']

def apply_classification_protocol(cfg):
    cfg=copy.deepcopy(cfg)
    if cfg['Dataset']['type']=='nuscenes' and cfg['Eval'].get('nuscenes_legacy10',True):
        cfg['Eval'].update(classes=sorted(NUSCENES_CLASSES),filter_gt_to_classes=True,
                           class_prompt='This is a {}',class_text={})
        name=cfg['Eval'].get('name','nuscenes')
        if not name.endswith('_legacy10'):name += '_legacy10'
        cfg['Eval']['name']=name
    return cfg

def filter_classification_rows(rows,classes,enabled):
    outside=Counter(r['label'] for r in rows if r['label'] not in classes)
    if outside and not enabled:raise ValueError(f'GT classes outside candidate vocabulary: {dict(outside)}')
    kept=[r for r in rows if r['label'] in classes] if enabled else rows
    if not kept:raise ValueError('No evaluation samples after GT class filtering')
    return kept,dict(outside)
