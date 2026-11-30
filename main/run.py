"""Train/evaluate CTP and its baselines. Default action only validates YAML."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import yaml

from data.research_triplet import collate_triplets
from utils.config_compat import validate_config, is_legacy_config, canonical_config, canonical_model_config

ROOT=Path(__file__).resolve().parents[1]


def initialize_environment():
    """Shared defaults for direct CLI, Bash launchers and config readers."""
    defaults = {
        'CTP_PROJECT_ROOT': str(ROOT),
        'CTP_DATA_ROOT': str(ROOT / 'dataset'),
        'CTP_RESULTS_ROOT': str(ROOT / 'results/checkpoints'),
        'CTP_SHAPENET_ROOT': '/home/ximeng/hprc_ximeng/dataset/ctp_shapenet',
        'MPLCONFIGDIR': '/tmp/ctp-mpl',
        'NUMBA_CACHE_DIR': '/tmp/ctp-numba',
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault('CTP_PROTOCOL_ROOT', str(Path(os.environ['CTP_DATA_ROOT']) / 'protocols'))
    os.environ.setdefault('CTP_PAIRS_ROOT', str(Path(os.environ['CTP_PROTOCOL_ROOT']) / 'nuscenes_pairs'))


def project_path(value):
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else ROOT / path)


def relocated_output_dir(output_dir):
    if not output_dir:
        return None
    path = Path(project_path(output_dir))
    for previous, current in (
        ('results/paper_reproduction', 'results/checkpoints'),
        ('results/revision', 'results/checkpoints/revision'),
    ):
        previous_root = ROOT / previous
        if path.is_relative_to(previous_root):
            return ROOT / current / path.relative_to(previous_root)
    return None


def config_after_output_move(saved, current):
    relocated = relocated_output_dir(saved.get('output_dir'))
    current_dir = current.get('output_dir')
    if relocated is not None and current_dir and relocated == Path(project_path(current_dir)):
        return {**saved, 'output_dir': current_dir}
    return saved


def validate_overlay(path):
    text = os.path.expandvars(Path(path).read_text())
    if '${' in text:
        raise ValueError('Unresolved variable in evaluation overlay')
    overlay = yaml.safe_load(text)
    if not isinstance(overlay, dict) or not isinstance(overlay.get('Dataset'), dict) or not isinstance(overlay.get('Eval'), dict):
        raise ValueError('Evaluation overlay requires Dataset and Eval mappings')
    classes = overlay['Eval'].get('classes', [])
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) for c in classes) or len(classes) != len(set(classes)):
        raise ValueError('Evaluation overlay requires unique class names')
    return overlay


def load_config(path):
    initialize_environment()
    path = project_path(path)
    text=os.path.expandvars(Path(path).read_text())
    if '${' in text: raise ValueError('Unresolved environment variable in config')
    cfg=yaml.safe_load(text)
    validate_config(cfg)
    relocated = relocated_output_dir(cfg.get('output_dir'))
    if relocated == Path(path).parent:
        cfg['output_dir'] = str(relocated)
    return cfg


def build_model(cfg,device):
    from models.ctp import ctp
    from utils.model_utils import get_clip_encoders
    from models.point_encoders import pc_backbone
    pretrained=cfg['Model']['pretrained_clip']
    clip_source=(os.getenv('CTP_CLIP_WEIGHTS') or cfg['Model']['clip_model']) if pretrained else cfg['Model']['clip_model']
    text,image=get_clip_encoders(clip_source,pretrained=pretrained)
    if cfg['Model'].get('pc_only'):
        for encoder in (text, image):
            encoder.requires_grad_(False); encoder.eval()
    point=pc_backbone(cfg['Model']['point_model'],device,cfg['Model'].get('point_model_options'))
    model=ctp(text,image,point,cfg['Model']['loss_fn'],objective_options=cfg['Model'].get('objective_options'),max_logit_scale=cfg['Model'].get('max_logit_scale',1000.)).to(device)
    with torch.no_grad(): model.logit_scale.fill_(math.log(cfg['Model'].get('initial_scale',1/0.07)))
    if cfg['Model']['loss_fn'] == 'lidarclip_mse': model.logit_scale.requires_grad_(False)
    return model


def training_texts(cfg, sample):
    """Keep caption/class supervision explicit; LidarCLIP has no text loss."""
    if cfg['Model']['loss_fn'] == 'lidarclip_mse':
        return [''] * len(sample['label'])
    if cfg['Train'].get('text_source', 'caption') == 'class':
        return [cfg['Train'].get('text_prompt', 'This is a {}').format(v.replace('_', ' ')) for v in sample['label']]
    captions = sample['caption']
    if not all(c.strip() for c in captions):
        raise ValueError('Training caption missing; complete preparation first')
    return captions


def dataset(cfg,split,budget=None,minimum_points=0):
    from data.research_triplet import ResearchTriplet
    from utils.img_utils import image_transform
    dc=cfg['Dataset']
    return ResearchTriplet(dc[f'{split}_data_path'],dc['type'],image_transform,
                           num_points=budget or dc['num_points'],seed=cfg['seed'],training=split=='train',
                           coordinate_mode=dc['coordinate_mode'],asset_root=dc.get('asset_root'),minimum_points=minimum_points,
                           short_cloud_policy=dc.get('short_cloud_policy', 'zero_pad'),
                           sampling_method=dc.get('sampling_method', 'random'))


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def train(cfg,args):
    import clip
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from tqdm import tqdm
    # Validate resume metadata before creating output files or GPU resources.
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        saved_config = config_after_output_move(ckpt['config'], cfg)
        if canonical_config(saved_config) != canonical_config(cfg):
            raise ValueError('Resume config differs; do not silently change objective/data/batch')
    if not torch.cuda.is_available(): raise RuntimeError('Training requires CUDA; use --action check on CPU')
    world=int(os.getenv('WORLD_SIZE','1'));rank=int(os.getenv('RANK','0'));local=int(os.getenv('LOCAL_RANK','0'))
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1 and cfg['Model']['loss_fn'] in ('lidarclip_mse','clip2'):
        raise ValueError('Transfer adaptations currently support one GPU only')
    if world>1:dist.init_process_group('nccl')
    batch=cfg['Train']['global_batch_size']
    if batch%world: raise ValueError('Global batch must divide world size; accumulation does not enlarge negatives')
    out=Path(cfg['output_dir'])
    if (out/'last.pt').exists() and not args.resume: raise FileExistsError(f'{out}/last.pt exists; pass --resume')
    ds=dataset(cfg,'train')
    sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=True,seed=cfg['seed'],drop_last=True) if world>1 else None
    loader=DataLoader(ds,batch_size=batch//world,sampler=sampler,shuffle=sampler is None,
                      num_workers=cfg['Train']['num_workers'],pin_memory=True,drop_last=True,collate_fn=collate_triplets,
                      generator=torch.Generator().manual_seed(cfg['seed']))
    if len(loader)==0:raise ValueError('Dataset too small for global batch')
    model=build_model(cfg,device)
    if world>1:model=DistributedDataParallel(model,device_ids=[local],find_unused_parameters=False)
    core=model.module if world>1 else model
    tc=cfg['Train'];clip_params=list(core.text_encoder.parameters())+list(core.image_encoder.parameters())
    eval_every=tc.get('eval_every_epochs',0)
    if eval_every and (not isinstance(eval_every,int) or eval_every<1 or world!=1):
        raise ValueError('Periodic full evaluation requires a positive integer interval and one GPU')
    clip_ids={id(p) for p in clip_params}
    optimizer=torch.optim.AdamW([
        {'params':[p for p in clip_params if p.requires_grad],'lr':tc['clip_learning_rate']},
        {'params':[p for p in core.parameters() if p.requires_grad and id(p) not in clip_ids],'lr':tc['learning_rate']}],weight_decay=tc['weight_decay'])
    total=len(loader)*tc['epochs'];warmup=max(1,int(total*tc['warmup_ratio']))
    def multiplier(step):
        if step<warmup:return (step+1)/warmup
        return .5*(1+math.cos(math.pi*min(1,(step-warmup)/max(1,total-warmup))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)
    step=0;start_epoch=0
    if args.resume:
        core.load_state_dict(ckpt['model_state_dict']);optimizer.load_state_dict(ckpt['optimizer']);scheduler.load_state_dict(ckpt['scheduler'])
        step=ckpt['step'];start_epoch=ckpt['epoch']+1
        torch.set_rng_state(ckpt['rng_states'][rank]['cpu'].cpu());torch.cuda.set_rng_state(ckpt['rng_states'][rank]['cuda'].cpu())
        loader.generator.set_state(ckpt['rng_states'][rank]['loader'].cpu())
        del ckpt
    # Only publish metadata after model/optimizer/RNG restoration succeeds.
    # Existing resume metadata is an experiment record: preserve it verbatim.
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        if not args.resume or not (out/'config.yaml').exists():
            (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    if world>1:dist.barrier()
    start_time=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    def evaluate_epoch(completed_epoch, target, overlay=None):
        classification_only = overlay is not None
        if target.exists():
            existing=json.loads(target.read_text())
            saved_config = existing.get('config') or {}
            expected_config = evaluation_config(cfg, overlay) if classification_only else None
            if (existing.get('checkpoint_epoch')!=completed_epoch or
                canonical_model_config(saved_config.get('Model',{}))!=canonical_model_config(cfg['Model']) or
                'fusion' not in existing.get('classification',{}) or
                ('retrieval' in existing) == classification_only or
                (classification_only and config_after_output_move(saved_config, expected_config) != expected_config)):
                raise ValueError(f'Existing periodic evaluation has mismatched provenance: {target}')
            return
        eval_args = argparse.Namespace(eval_config=overlay, split='val', num_points=None,
            minimum_points=0, checkpoint=str(out/'last.pt'),
            no_retrieval=classification_only, output=str(target))
        evaluate(cfg, eval_args, preloaded_model=core, checkpoint_epoch=completed_epoch)

    def periodic_eval(completed_epoch):
        if not eval_every or completed_epoch%eval_every or rank!=0:return
        # Evaluation seeds its own data path; restore training RNG afterward.
        py_state=random.getstate();np_state=np.random.get_state()
        cpu_state=torch.get_rng_state();cuda_state=torch.cuda.get_rng_state()
        try:
            name = f'eval_epoch_{completed_epoch:03}.json'
            evaluate_epoch(completed_epoch, out / name)
            if args.eval_config:
                evaluate_epoch(completed_epoch, out / 'periodic_classification' / name, args.eval_config)
        finally:
            random.setstate(py_state);np.random.set_state(np_state)
            torch.set_rng_state(cpu_state);torch.cuda.set_rng_state(cuda_state)
            core.train()
            if cfg['Model'].get('pc_only'): core.text_encoder.eval(); core.image_encoder.eval()
    if tc.get('eval_at_start',False) and not start_epoch:
        if not eval_every: raise ValueError('eval_at_start requires eval_every_epochs')
        periodic_eval(0)
    if start_epoch:periodic_eval(start_epoch)
    for epoch in range(start_epoch,tc['epochs']):
        ds.set_epoch(epoch)
        if sampler is not None:sampler.set_epoch(epoch)
        model.train()
        if cfg['Model'].get('pc_only'): core.text_encoder.eval(); core.image_encoder.eval()
        pbar=tqdm(loader,desc=f'{cfg["Name"]} epoch {epoch}',disable=rank!=0)
        for sample in pbar:
            captions=training_texts(cfg, sample)
            tokens=clip.tokenize(captions,truncate=True).to(device)
            image=sample['image'].to(device);points=sample['lidar'].transpose(1,2).to(device);mask=sample['lidar_mask'].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=tc.get('amp_bf16',True)):
                loss,stats=model(tokens,image,points,lidar_mask=mask,return_loss=True,candidate_seed=cfg['seed']+step)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),tc.get('grad_clip',1.),error_if_nonfinite=True)
            optimizer.step();scheduler.step()
            with torch.no_grad():core.logit_scale.clamp_(math.log(.01),math.log(cfg['Model'].get('max_logit_scale',1000.)))
            step+=1
            if rank==0 and step%tc.get('log_every',20)==0:
                torch.cuda.synchronize()
                line={'step':step,'epoch':epoch,'loss':float(loss.detach()),'grad_norm':float(norm),
                      'global_batch':batch,'elapsed_seconds':time.perf_counter()-start_time,
                      'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
                      'raw_points_mean_rank0':float(sample['raw_point_count'].float().mean()),
                      'valid_points_mean_rank0':float(mask.sum(1).float().mean()),
                      **{k:float(v) for k,v in stats.items()}}
                if hasattr(core.lidar_encoder,'last_voxel_counts'):
                    line['input_voxels_mean_rank0']=float(core.lidar_encoder.last_voxel_counts.float().mean())
                with (out/'train_metrics.jsonl').open('a') as f:f.write(json.dumps(line)+'\n')
                pbar.set_postfix(loss=line['loss'])
        rng={'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(),'loader':loader.generator.get_state()}
        states=[None]*world
        if world>1:dist.all_gather_object(states,rng)
        else:states=[rng]
        if rank==0:
            checkpoint={'epoch':epoch,'step':step,'model_state_dict':core.state_dict(),'optimizer':optimizer.state_dict(),
                        'scheduler':scheduler.state_dict(),'config':cfg,'rng_states':states}
            temp=out/'last.pt.tmp';torch.save(checkpoint,temp);temp.replace(out/'last.pt')
            if tc.get('save_each_epoch',False) or (tc.get('save_every_epochs',0)>0 and (epoch+1)%tc['save_every_epochs']==0):
                epoch_path=out/f'epoch_{epoch:03}.pt'
                torch.save(checkpoint,epoch_path.with_suffix('.pt.tmp'))
                epoch_path.with_suffix('.pt.tmp').replace(epoch_path)
        if world>1:dist.barrier()
        periodic_eval(epoch+1)
    if rank==0:
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start_time
        save_json(out/'training_summary.json',{'steps':step,'wall_seconds':elapsed,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
                                             'examples_per_second':(step-(len(loader)*start_epoch))*batch/max(elapsed,1e-9),
                                             'world_size':world,'global_batch':batch})
    if world>1:dist.destroy_process_group()


def evaluation_config(cfg, overlay_path):
    from main.eval_protocol import apply_classification_protocol
    if overlay_path:
        overlay = validate_overlay(overlay_path)
        cfg = copy.deepcopy(cfg)
        cfg['Dataset'].update(overlay['Dataset'])
        cfg['Eval'].update(overlay['Eval'])
    cfg=apply_classification_protocol(cfg)
    cfg['seed']=cfg['Eval'].get('seed',42)
    return cfg


def evaluate(cfg,args,preloaded_model=None,checkpoint_epoch=None):
    import clip
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from main.eval_protocol import filter_classification_rows
    from main.metrics import classification_report,embedding_report
    model_cfg = cfg
    cfg = evaluation_config(cfg, args.eval_config)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    budget=args.num_points or cfg['Dataset']['num_points']
    ds=dataset(cfg,args.split,budget,args.minimum_points)
    classes=cfg['Eval'].get('classes')
    if classes is None:classes=json.loads((Path(cfg['Dataset'][f'{args.split}_data_path']).parent/'classes.json').read_text())
    source_n=len(ds)
    ds.rows, excluded=filter_classification_rows(ds.rows,classes,cfg['Eval'].get('filter_gt_to_classes',False))
    loader=DataLoader(ds,batch_size=cfg['Eval']['batch_size'],shuffle=False,num_workers=cfg['Train']['num_workers'],collate_fn=collate_triplets)
    prompts=[cfg['Eval'].get('class_prompt','a point cloud of a {}').format(cfg['Eval'].get('class_text',{}).get(c,c.replace('_',' '))) for c in classes]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=preloaded_model if preloaded_model is not None else build_model(model_cfg,device)
    checkpoint=Path(args.checkpoint or Path(model_cfg['output_dir'])/'last.pt')
    if preloaded_model is None:
        # Keep optimizer/RNG state off the GPU during evaluation.
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
        if canonical_model_config(ckpt.get('config',{}).get('Model',{})) != canonical_model_config(model_cfg['Model']):raise ValueError('Checkpoint Model config differs')
        model.load_state_dict(ckpt['model_state_dict'])
        del ckpt
    model.eval()
    features={k:[] for k in ['t','i','p']};ids=[];targets=[];counts=[];preds={k:[] for k in ['point','image','fusion']}
    is_mip = model_cfg['Model']['loss_fn']=='joint' and model_cfg['Model'].get('objective_options',{}).get('scorer')=='mip'
    native_scorer=model_cfg['Model'].get('objective_options',{}).get('scorer')
    is_geometric=model_cfg['Model']['loss_fn']=='joint' and native_scorer in ('gram_volume','triangle_area')
    if is_mip or is_geometric: preds['cosine_fusion_diagnostic']=[]
    import torch.nn.functional as F
    with torch.no_grad():
        prototypes=F.normalize(model.text_encoder(clip.tokenize(prompts).to(device)).float(),dim=-1)
        for batch in tqdm(loader,desc=f'Eval {cfg["Dataset"]["type"]} K={budget}'):
            # Classifier receives only global candidate prototypes, never sample captions.
            _,image,point=model(clip.tokenize(prompts).to(device),batch['image'].to(device),
                                batch['lidar'].transpose(1,2).to(device),lidar_mask=batch['lidar_mask'].to(device))
            for mode in preds:
                if is_geometric and mode=='fusion':
                    from models.objectives import geometric_classification_logits
                    logits=geometric_classification_logits(prototypes,image,point,native_scorer,model.logit_scale.exp().clamp(max=model.max_logit_scale))
                elif is_mip and mode=='fusion':
                    from models.objectives import mip_classification_logits
                    logits=mip_classification_logits(prototypes,image,point,model.logit_scale.exp().clamp(max=model.max_logit_scale))
                else:
                    cosine_mode='fusion' if mode=='cosine_fusion_diagnostic' else mode
                    logits=model.classify(prototypes,image,point,cosine_mode,cfg['Eval'].get('fusion_weight',.5))
                assert logits.shape==(len(batch['label']),len(classes))
                preds[mode].append(logits.argmax(1).cpu())
            targets.extend(classes.index(v) for v in batch['label'])
            counts.extend(batch['unique_point_count'].tolist());ids.extend(batch['object_id'])
            if not args.no_retrieval:
                if not all(c.strip() for c in batch['caption']):raise ValueError('Missing retrieval captions; use --no-retrieval for classification only')
                text=F.normalize(model.text_encoder(clip.tokenize(batch['caption'],truncate=True).to(device)).float(),dim=-1)
                for key,value in [('t',text),('i',image),('p',point)]:features[key].append(value.cpu())
    assert len(targets)==len(ds)
    targets=torch.tensor(targets);counts=torch.tensor(counts)
    result={'n':len(ds),'source_n':source_n,'excluded_gt_counts':excluded,'evaluation_seed':cfg['seed'],'dataset':cfg['Dataset']['type'],'split':args.split,'point_budget':budget,
            'minimum_source_points':args.minimum_points,'checkpoint':str(checkpoint),'evaluation_protocol':cfg['Eval'].get('name',cfg['Dataset']['type']),'classes':classes,
            'config':cfg,'classification':{}}
    if checkpoint_epoch is not None:
        result['checkpoint_epoch']=checkpoint_epoch
        result['checkpoint_note']='Evaluated in memory at this epoch; last.pt is overwritten by later epochs.'
    result['classification_scorers']={'point':'cosine_text_point','image':'cosine_text_image',
        'fusion':native_scorer if is_geometric else ('signed_mip' if is_mip else 'weighted_cosine_sum')}
    result['primary_joint_classification']='fusion'
    if is_mip:
        result['classification_scorers']['cosine_fusion_diagnostic']='weighted_cosine_sum'
        result['classification_note']='Symile fusion uses signed MIP. Point/image/cosine_fusion_diagnostic are cosine transfer diagnostics, not native MIP classification.'
    if is_geometric:
        result['classification_scorers']['cosine_fusion_diagnostic']='weighted_cosine_sum'
        result['classification_note']='Fusion uses native negative volume/area; point/image/cosine fusion are shared-space diagnostics. Scorer adaptation, not full published method reproduction.'
    for mode,values in preds.items():
        pred=torch.cat(values);report=classification_report(pred,targets,classes);buckets={}
        for lo,hi in [(1,4),(5,15),(16,30),(31,60),(61,120),(121,256),(257,512),(513,1024),(1025,10**12)]:
            select=(counts>=lo)&(counts<=hi)
            buckets[f'{lo}-{hi}' if hi<10**12 else '>1024']=classification_report(pred[select],targets[select],classes)
        report['unique_point_buckets']=buckets;result['classification'][mode]=report
    if not args.no_retrieval:
        all_features=[torch.cat(features[k]) for k in ['t','i','p']]
        result['retrieval']=embedding_report(*all_features,ids,native_scorer=native_scorer)
        if model_cfg['Model']['loss_fn']=='joint':
            from models.objectives import gradient_probe
            # Fixed probe selection, independent of metric values and candidate scorer.
            selected=torch.randperm(len(ids),generator=torch.Generator().manual_seed(cfg['seed']))[:min(64,len(ids))]
            result['gradient_probe']=gradient_probe(*(v[selected] for v in all_features),
                model.logit_scale.exp().clamp(max=model.max_logit_scale).item(),
                scorer=model_cfg['Model']['objective_options']['scorer'])
        result['retrieval_note']='Fixed full candidate pool; same object_id is multi-positive; generated captions may contain label cues.'
    output=Path(args.output or Path(model_cfg['output_dir'])/f'eval_{cfg["Eval"].get("name",cfg["Dataset"]["type"])}_{args.split}_k{budget}_min{args.minimum_points}.json')
    save_json(output,result)
    print(json.dumps({m:r['accuracy'] for m,r in result['classification'].items()},indent=2));print(output)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/default.yaml');p.add_argument('--action',choices=['check','preflight','train','eval'],default='check')
    p.add_argument('--resume');p.add_argument('--checkpoint');p.add_argument('--eval-config');p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--num-points',type=int);p.add_argument('--minimum-points',type=int,default=0);p.add_argument('--no-retrieval',action='store_true');p.add_argument('--output')
    p.add_argument('--eval-path', '--eval_path', dest='eval_path')
    p.add_argument('--loss-fn', '--loss_fn', dest='loss_fn')
    p.add_argument('--tau', type=float)
    args=p.parse_args(argv)
    initialize_environment()
    for name in ('config', 'eval_config', 'checkpoint', 'resume', 'output', 'eval_path'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, project_path(value))
    os.chdir(ROOT)
    if args.eval_config and args.action in ('check', 'preflight', 'train'):
        try:
            validate_overlay(args.eval_config)
        except ValueError as error:
            p.error(str(error))
    cfg=load_config(args.config)
    if is_legacy_config(cfg):
        from main.legacy.dispatch import run_legacy
        return run_legacy(cfg, args)
    if args.eval_path or args.loss_fn or args.tau is not None:
        p.error('--eval-path, --loss-fn and --tau are legacy options; use --eval-config for research evaluation')
    if args.action == 'train' and args.eval_config and not cfg['Train'].get('eval_every_epochs'):
        p.error('--eval-config with train requires Train.eval_every_epochs')
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if args.action=='check':print('Configuration valid:',cfg['Name']);return
    if args.action=='preflight':
        import importlib.util
        dependencies = ['clip']
        if cfg['Model']['point_model'] == 'litept_s':
            dependencies += ['spconv','torch_scatter','flash_attn','timm','addict']
        for name in dependencies:
            if importlib.util.find_spec(name) is None:raise ImportError(f'Missing {name}; see README.md (LitePT-S implementation)')
        for name in ['train_data_path','val_data_path']:
            if not Path(cfg['Dataset'][name]).is_file():raise FileNotFoundError(cfg['Dataset'][name])
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        print('Dependencies and paths present; CUDA is available. Encoder forward/backward has not been tested.');return
    if args.action=='train':train(cfg,args)
    else:evaluate(cfg,args)


if __name__=='__main__':main()
