"""Explicit compatibility rules; old formulas and data protocols are not reinterpreted."""
import copy

LEGACY_LOSSES = {'cosine_matrix_loss', 'cosine_tensor_loss', 'l2_tensor_loss', 'cosine_matrix_loss_eval'}
RESEARCH_LOSSES = {'pairwise', 'joint', 'lidarclip_mse', 'clip2'}


def is_legacy_config(cfg):
    return 'global_batch_size' not in cfg.get('Train', {})


def normalize_objective_options(options):
    """Normalize aliases for comparisons and execution, preserving old defaults."""
    out = copy.deepcopy(options or {})
    mode = out.get('mask_mode', 'all_partial')
    weight = out.get('partial_weight', 1.)
    random = out.get('random_removal', False)
    if mode not in ('full', 'mask', 'all_partial', 'anchor_rowcol'):
        raise ValueError(f'Unknown mask_mode: {mode}')
    if not 0 <= weight <= 1:
        raise ValueError('partial_weight must be in [0,1]')
    if mode == 'anchor_rowcol':
        mode = 'mask'
    if mode == 'all_partial' and weight == 1 and not random:
        mode = 'full'
    if mode == 'mask' and (weight != 0 or random):
        raise ValueError('mask/anchor_rowcol requires partial_weight=0 and no random removal')
    if mode == 'full' and (weight != 1 or random):
        raise ValueError('full requires partial_weight=1 and no random removal')
    if random and weight != 1:
        raise ValueError('Random removal requires partial_weight=1')
    if 'rowcol_chunk_size' in out:
        value = out.pop('rowcol_chunk_size')
        if value is not None:
            if out.get('mask_chunk_size') not in (None, value):
                raise ValueError('Conflicting mask_chunk_size and rowcol_chunk_size')
            out['mask_chunk_size'] = value
    for key in ('mask_chunk_size', 'sampled_candidates'):
        if out.get(key) is not None:
            if mode != 'mask' or out.get('scorer', 'cosine_sum') != 'cosine_sum':
                raise ValueError(f'{key} requires cosine_sum with row/column mask')
            if not isinstance(out[key], int) or out[key] < (2 if key == 'sampled_candidates' else 1):
                raise ValueError(f'Invalid {key}')
    if out.get('mask_chunk_size') is not None and out.get('sampled_candidates') is not None:
        raise ValueError('Choose chunking or sampling, not both')
    out.update(mask_mode=mode, partial_weight=weight)
    if not random:
        out.pop('random_removal', None)
    return out


def canonical_model_config(model):
    out = copy.deepcopy(model)
    if out.get('loss_fn') == 'joint':
        out['objective_options'] = normalize_objective_options(out.get('objective_options'))
    return out


def canonical_config(cfg):
    out = copy.deepcopy(cfg)
    out['Model'] = canonical_model_config(out['Model'])
    return out


def validate_config(cfg):
    for key in ('Model', 'Dataset', 'Train', 'Eval'):
        if not isinstance(cfg.get(key), dict):
            raise ValueError(f'Missing {key} mapping')
    if is_legacy_config(cfg):
        if cfg['Model'].get('loss_fn') not in LEGACY_LOSSES | {'pairwise', 'joint'}:
            raise ValueError('Legacy schema supports legacy losses and pairwise/joint; use research schema for transfer baselines')
        for key in ('batch_size', 'epochs', 'accumulation_steps'):
            if not isinstance(cfg['Train'].get(key), int) or cfg['Train'][key] < 1:
                raise ValueError(f'Legacy Train.{key} must be a positive integer')
        for key in ('alpha', 'beta', 'gamma', 'masked', 'pc_only', 'clip_model', 'point_model'):
            if key not in cfg['Model']:
                raise ValueError(f'Legacy Model.{key} must be explicit')
        if cfg['Model']['loss_fn'] == 'joint':
            normalize_objective_options(cfg['Model'].get('objective_options'))
        return cfg
    model, tc, dc = cfg['Model'], cfg['Train'], cfg['Dataset']
    if model.get('loss_fn') not in RESEARCH_LOSSES:
        raise ValueError('Use a legacy schema for historical cosine/L2 loss protocols')
    if not isinstance(model.get('pretrained_clip'), bool):
        raise ValueError('Set pretrained_clip explicitly')
    if model.get('pc_only') and not model['pretrained_clip']:
        raise ValueError('Frozen CLIP requires pretrained_clip=true')
    if model['loss_fn'] in ('lidarclip_mse', 'clip2') and not model.get('pc_only'):
        raise ValueError('Transfer adaptations require frozen CLIP (pc_only=true)')
    if model['loss_fn'] == 'clip2' and tc.get('text_source') not in ('class', 'caption'):
        raise ValueError('CLIP2 requires explicit class or caption text_source')
    if tc.get('text_source', 'caption') not in ('class', 'caption'):
        raise ValueError('text_source must be class or caption')
    if tc['global_batch_size'] < 3:
        raise ValueError('Global batch must be >=3')
    if dc.get('short_cloud_policy', 'zero_pad') not in ('zero_pad', 'repeat'):
        raise ValueError('Unknown short_cloud_policy')
    if dc.get('sampling_method', 'random') not in ('random', 'fps'):
        raise ValueError('Unknown sampling_method')
    budget = dc['num_points']
    if budget != 'all' and (not isinstance(budget, int) or budget < 1):
        raise ValueError('Point budget must be positive or all')
    if budget == 'all' and model['point_model'] != 'litept_s':
        raise ValueError('All-point batches require the mask-aware LitePT encoder')
    if dc['type'] == 'shapenet' and dc['coordinate_mode'] != 'source':
        raise ValueError('ShapeNet shards use source coordinates')
    if model['loss_fn'] == 'joint':
        normalize_objective_options(model.get('objective_options'))
    return cfg
