"""Route legacy configs without substituting the research data/optimizer protocol."""
import copy
import importlib.util
import json
import os
from pathlib import Path


def legacy_checkpoint_dir(config):
    results_root = Path(os.environ.get('CTP_RESULTS_ROOT', 'results/checkpoints'))
    return Path(config['Train'].get('output_dir', results_root / config['Name']))


def run_legacy(config, args):
    cfg = copy.deepcopy(config)
    if args.eval_config or args.num_points is not None or args.minimum_points:
        raise ValueError('Legacy protocol uses its saved preprocessing; use --eval-path/--tau/--loss-fn overrides')
    if args.split != 'val':
        raise ValueError('For legacy evaluation, select the manifest with --eval-path')
    if args.eval_path:
        cfg['Eval']['eval_data_path'] = args.eval_path
    if args.loss_fn:
        cfg['Model']['loss_fn'] = args.loss_fn
    if args.tau is not None:
        cfg['Eval']['fusion_weight'] = args.tau
    if args.checkpoint:
        cfg['Eval']['checkpoint_path'] = args.checkpoint
    from utils.config_compat import validate_config
    validate_config(cfg)
    if args.action == 'check':
        print('Configuration valid (legacy protocol):', cfg['Name'])
        return
    if args.action == 'preflight':
        for module in ['torch', 'clip', 'open3d', 'nuscenes', 'umap']:
            if importlib.util.find_spec(module) is None:
                raise ImportError(f'Missing legacy dependency: {module}')
        path = cfg['Dataset']['train_data_path']
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        print('Legacy dependencies, training manifest and CUDA present; no model execution.')
        return
    if args.action == 'train':
        if cfg['Model']['loss_fn'] == 'cosine_matrix_loss_eval':
            raise ValueError('cosine_matrix_loss_eval is an evaluation-only selector')
        if args.checkpoint:
            raise ValueError('Use --resume for legacy training; --checkpoint selects evaluation weights')
        if args.resume:
            cfg['Train']['checkpoint_path'] = args.resume
        if args.output:
            cfg['Train']['output_dir'] = args.output
        out = legacy_checkpoint_dir(cfg)
        if any(out.glob('*.pt')) and not cfg['Train'].get('checkpoint_path'):
            raise FileExistsError(f'{out} contains checkpoints; choose --output or pass --resume')
        from main.legacy.trainer import CTPTrainer
        return CTPTrainer(cfg).train()
    if args.resume:
        raise ValueError('Use --checkpoint for evaluation; --resume is for training')
    if not cfg['Eval'].get('eval_data_path'):
        raise ValueError('Legacy evaluation requires Eval.eval_data_path or --eval-path')
    from main.legacy.evaluator import CTPEvaluator
    evaluator = CTPEvaluator(config=cfg)
    result, accuracy = evaluator.run_evaluation()
    if args.output:
        from main.run import save_json
        save_json(args.output, {'protocol': 'legacy', 'accuracy': accuracy,
                                'per_class': result, 'config': cfg})
    else:
        evaluator.log_results(result, accuracy)
