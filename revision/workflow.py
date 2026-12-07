"""Single canonical public experiment workflow. One controller, one GPU node."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from .core import read,write,sha,controls,audit_control
from .data_io import files,audit

ROOT=Path(__file__).resolve().parents[1]
MAIN_VARIANTS=('g0p0a0','g0p1a1','g1p1a1','opsd_sid','luffy_sid','prefix_rft_sid','bread_sid','g2rpo_a_sid')
PHASE1_VARIANTS=('g0p0a0','g0p1a0','g0p0a1','g0p1a1','g1p1a1','opsd_sid','luffy_sid','prefix_rft_sid','bread_sid','g2rpo_a_sid','grpo_g25','raw_stats','sft_continue')
V2_CHECK_VARIANTS=('v2_g0p0a1','v2_g0p1a1','v2_g1p1a1','v2_g0p0a1_beam','v2_g1p1a1_beam','v2_opsd_sid','v2_luffy_sid','v2_prefix_rft_sid')
V2_PHASE1_VARIANTS=('v2_g0p0a0','v2_g0p0a1','v2_g0p1a0','v2_g0p1a1','v2_g1p0a1','v2_g1p1a0','v2_g1p1a1','v2_g0p0a0_beam','v2_g0p0a1_beam','v2_g1p1a1_beam','v2_opsd_sid','v2_luffy_sid','v2_prefix_rft_sid','v2_bread_sid','v2_g2rpo_a_sid','v2_sft_continue')
LEGACY153_VARIANTS=('g0p0a0','g0p0a1','g0p1a0','g0p1a1','g1p0a0','g1p0a1','g1p1a0','g1p1a1','uniform_depth','first_depth','fixed_budget','drop_terminal','reallocate_terminal','active_only','opsd_sid')
BUDGET_VARIANTS=MAIN_VARIANTS
DIAG_VARIANTS=('g0p0a0','g0p1a1','g1p1a1')
ACCEPTANCE_VARIANTS=('g0p0a0','g1p1a1','active_only','raw_stats','opsd_sid','luffy_sid','prefix_rft_sid','bread_sid','g2rpo_a_sid','sft_continue','v2_g1p1a1','v2_g1p1a1_beam','v2_opsd_sid','v2_luffy_sid')


def environment(gpus):
    import torch
    from importlib.metadata import version
    return {'python':platform.python_version(),'packages':{k:version(k) for k in ['torch','transformers','accelerate','datasets','huggingface-hub','pandas','numpy','scipy','fire']},
        'cuda':torch.version.cuda,'gpu_names':[torch.cuda.get_device_name(i) for i in range(gpus)],
        'gpu_memory_bytes':[torch.cuda.get_device_properties(i).total_memory for i in range(gpus)]}


def source_hashes():
    paths=list((ROOT/'revision').rglob('*.py'))+[ROOT/'sft.py',ROOT/'data.py',ROOT/'revision'/'protocol.json',ROOT/'revision'/'requirements.txt']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def _csv(value,cast=str):
    return [cast(x.strip()) for x in value.split(',') if x.strip()] if value else None


def inventory(suite='acl_core',categories=None,sizes=None,variants=None,seeds=None):
    """Build deterministic task inventory for staged ACL or legacy suites, with optional node sharding."""
    items=[]
    if suite=='legacy153':
        cats=categories or ['Office_Products','Industrial_and_Scientific']
        szs=sizes or ['1.5B','3B']; sds=seeds or [11,22,33]
        for cat in cats:
            for size in szs:
                names=list(LEGACY153_VARIANTS)
                if not (cat=='Office_Products' and size=='1.5B'):
                    names=[n for n in names if n not in ('drop_terminal','reallocate_terminal','active_only')]
                for name in names:
                    if variants and name not in variants: continue
                    for seed in sds: items.append({'category':cat,'size':size,'variant':name,'seed':seed})
        return items
    if suite=='acl_phase1':
        cats=categories or ['Office_Products','Industrial_and_Scientific']
        szs=sizes or ['1.5B']; sds=seeds or [11]
        for cat in cats:
            for size in szs:
                for name in PHASE1_VARIANTS:
                    if variants and name not in variants: continue
                    for seed in sds: items.append({'category':cat,'size':size,'variant':name,'seed':seed})
        return items
    if suite in ('acl_v2_check','acl_v2_phase1'):
        cats=categories or ['Office_Products','Industrial_and_Scientific']
        szs=sizes or ['1.5B']; sds=seeds or [11]
        vlist=V2_CHECK_VARIANTS if suite=='acl_v2_check' else V2_PHASE1_VARIANTS
        for cat in cats:
            for size in szs:
                for name in vlist:
                    if variants and name not in variants: continue
                    for seed in sds: items.append({'category':cat,'size':size,'variant':name,'seed':seed})
        return items
    if suite=='acl_core':
        cats=categories or ['Office_Products','Industrial_and_Scientific']
        szs=sizes or ['1.5B','3B']; sds=seeds or [11,22,33]
        v1_all=tuple(k for k in controls() if not k.startswith('v2_'))
        ind_15b=('g0p0a0','g0p1a0','g0p0a1','g0p1a1','g1p1a1','opsd_sid','luffy_sid','prefix_rft_sid','bread_sid','g2rpo_a_sid','uniform_depth','first_depth','fixed_budget','grpo_g25','raw_stats','sft_continue')
        for cat in cats:
            for size in szs:
                if cat=='Office_Products' and size=='1.5B': names=list(v1_all)
                elif size=='1.5B': names=list(ind_15b)
                else: names=list(MAIN_VARIANTS)
                for name in names:
                    if variants and name not in variants: continue
                    for seed in sds: items.append({'category':cat,'size':size,'variant':name,'seed':seed})
        return items
    if suite=='e8':
        if not categories: raise ValueError('e8 suite requires --categories (e.g. Beauty or Office_Products_L4)')
        szs=sizes or ['1.5B','3B']; sds=seeds or [11,22,33]
        for cat in categories:
            for size in szs:
                names=list(MAIN_VARIANTS)+(['uniform_depth','first_depth','fixed_budget'] if size=='1.5B' else [])
                for name in names:
                    if variants and name not in variants: continue
                    for seed in sds: items.append({'category':cat,'size':size,'variant':name,'seed':seed})
        return items
    raise ValueError('Unknown suite: '+str(suite))


def call(cmd):
    print('RUN', ' '.join(map(str,cmd)),flush=True)
    env=os.environ.copy();env.update(WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1')
    subprocess.run(list(map(str,cmd)),cwd=ROOT,env=env,check=True)


def py(module,*args):return [sys.executable,'-m',module,*map(str,args)]


def launch(gpus,module,*args):
    if gpus==1:return py(module,*args)
    return py('torch.distributed.run','--standalone','--nnodes=1',f'--nproc-per-node={gpus}','--module',module,*args)


def seal(directory):
    directory=Path(directory)
    evidence={str(p.relative_to(directory)):sha(p) for p in directory.rglob('*') if p.is_file() and p.name not in ('retained-files.json','.controller.lock')}
    write(directory/'retained-files.json',evidence)


def verify(directory):
    directory=Path(directory);e=read(directory/'retained-files.json')
    for n,h in e.items():
        if not (directory/n).is_file() or sha(directory/n)!=h:raise ValueError('Retained artifact missing or changed: '+str(directory/n))


def freeze(path,obj):
    if path.exists() and read(path)!=obj:raise ValueError('Frozen configuration changed: '+str(path))
    write(path,obj)


def configuration(work,item,sft,protocol,pilot=None,engineering=False,storage_mode='compact',steps=None):
    c=controls()[item['variant']]
    if item['variant']=='fixed_budget':
        if not pilot:raise ValueError('Pilot required')
        c['fixed_budget']=pilot['fixed_budget']
    audit_control(item['variant'],c)
    total=2 if engineering else (steps if steps is not None else protocol['steps'])
    if engineering or total<protocol['save_steps']: retain=[]
    elif storage_mode=='full': retain=list(range(protocol['save_steps'],total+1,protocol['save_steps']))
    elif item['variant'] in BUDGET_VARIANTS: retain=list(range(protocol['save_steps'],total,protocol['save_steps']))
    elif item['variant'] in DIAG_VARIANTS: retain=[s for s in (100,300) if s<total]
    else: retain=[]
    name=f"{item['category']}-{item['size']}-{item['variant']}-{item['seed']}"
    return name,{'repo':str(ROOT),'category':item['category'],'variant':item['variant'],'seed':item['seed'],
        'sft':str(sft),'output':str(work/'runs'/name),'steps':total,'storage_mode':storage_mode,
        'retain_steps':retain,'protocol':protocol,'control':c,'engineering':engineering}


def train(work,cfg,gpus,engineering=False,seal_now=False):
    cfgpath=work/'configs'/(Path(cfg['output']).name+'.json');freeze(cfgpath,cfg)
    out=Path(cfg['output'])
    if (out/'retained-files.json').exists():verify(out);return cfgpath
    if not (out/'complete.json').exists():
        call(launch(gpus,'revision.train','--config',cfgpath,*(['--engineering'] if engineering else [])))
    evidence=read(out/'complete.json')
    if evidence['config_sha256']!=sha(cfgpath) or evidence['steps']!=cfg['steps']:raise ValueError('Incomplete training evidence')
    for n,h in evidence['checkpoint_files'].items():
        if sha(out/n)!=h:raise ValueError('Checkpoint changed')
    if not (out/'pruned-checkpoints.json').exists():
        for n,h in evidence.get('intermediate_files',{}).items():
            if sha(out/n)!=h:raise ValueError('Intermediate checkpoint changed')
    if seal_now: finalize_run(out,cfg.get('storage_mode','compact'),engineering=engineering)
    return cfgpath


def finalize_run(out,storage_mode='compact',engineering=False):
    out=Path(out)
    if (out/'retained-files.json').exists():verify(out);return
    if storage_mode=='compact':
        evidence=read(out/'complete.json')
        ckpts=sorted(p for p in out.glob('checkpoint-*') if p.is_dir())
        if ckpts or evidence.get('intermediate_files'):
            write(out/'pruned-checkpoints.json',{'reason':'compact storage post-eval cleanup',
                'engineering':engineering,'pruned_files':evidence.get('intermediate_files',{})})
            for p in ckpts: shutil.rmtree(p)
    seal(out)


def evaluate(work,category,checkpoint,name,engineering=False,split='test'):
    output=work/'predictions'/(name+'.jsonl')
    call(py('revision.evaluate','--repo',ROOT,'--category',category,'--checkpoint',checkpoint,'--output',output,
            '--split',split,*(['--engineering','--limit','2'] if engineering else [])))


def sft(work,cat,size,gpus,supplied,storage_mode='compact'):
    key=cat+'-'+size
    if key in supplied:
        path=Path(supplied[key]).resolve()
        if not (path/'config.json').exists() or not list(path.glob('*.safetensors')):raise ValueError('Invalid supplied SFT checkpoint')
        hashes={p.name:sha(p) for p in path.glob('*') if p.is_file()}
        freeze(work/'sft'/key/'external.json',{'path':str(path),'files':hashes})
        return path
    out=work/'sft'/key
    if (out/'retained-files.json').exists():verify(out);return out/'final_checkpoint'
    from huggingface_hub import HfApi,snapshot_download
    pin=out/'base-model.json'
    if pin.exists():revision=read(pin)['revision']
    else:
        revision=HfApi().model_info('Qwen/Qwen2.5-'+size+'-Instruct').sha
        write(pin,{'model':'Qwen/Qwen2.5-'+size+'-Instruct','revision':revision})
    base=snapshot_download(read(pin)['model'],revision=revision)
    f=files(ROOT,cat)
    cmd=py('torch.distributed.run','--standalone','--nnodes=1',f'--nproc-per-node={gpus}',str(ROOT/'sft.py'),
        '--base_model',base,'--train_file',f['train'],'--eval_file',f['valid'],'--output_dir',out,
        '--category',cat,'--sid_index_path',f['index'],'--item_meta_path',f['items'],
        '--batch_size','128','--micro_batch_size','1','--cutoff_len','512','--num_epochs','10',
        '--learning_rate','0.0003','--seed','42','--lr_scheduler_type','cosine','--gradient_checkpointing','True')
    cps=sorted(out.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    if cps:cmd+=['--resume_from_checkpoint',str(cps[-1])]
    call(cmd)
    final_cp=out/'final_checkpoint'
    if storage_mode=='compact' and (final_cp/'config.json').exists() and list(final_cp.glob('*.safetensors')):
        for p in out.glob('checkpoint-*'):
            if p.is_dir(): shutil.rmtree(p)
        for p in list(out.glob('*.safetensors'))+list(out.glob('*.bin')): p.unlink()
    seal(out);return final_cp


def main(a):
    cats=_csv(a.categories); szs=_csv(a.sizes); vs=_csv(a.variants); sds=_csv(a.seeds,int)
    if a.command=='inspect':
        import torch
        print(json.dumps({'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,
            'cuda':torch.version.cuda,'gpu_count':torch.cuda.device_count(),
            'gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},indent=2));return
    if a.command=='audit':
        for cat in (cats or read(ROOT/'revision/protocol.json')['datasets']):print(json.dumps(audit(ROOT,cat),indent=2))
        return
    work=Path(a.work_dir).resolve();work.mkdir(parents=True,exist_ok=True)
    protocol=read(ROOT/'revision/protocol.json')
    items=inventory(suite=a.suite,categories=cats,sizes=szs,variants=vs,seeds=sds)
    pairs=[]
    for x in items:
        pair=(x['category'],x['size'])
        if pair not in pairs: pairs.append(pair)
    active_cats=[]
    for c,_ in pairs:
        if c not in active_cats: active_cats.append(c)
    if a.command=='plan':
        write(work/'plan.json',{'suite':a.suite,'storage_mode':a.storage_mode,'runs':items,
            'training_runs':len(items),'shared_sft':len(pairs),'training_only_pilots':len(pairs),
            'declared_sid_adaptations':['opsd_sid','luffy_sid','prefix_rft_sid','bread_sid','g2rpo_a_sid'],
            'remaining_external_gaps':['full V-STAR (value model + search)','proprietary internal data/checkpoints',
                                       'external E8 raw catalog download & 4-level RQ-VAE preparation (supported via --suite e8 once built)']})
        print(f'suite={a.suite} storage={a.storage_mode}: {len(items)} training runs, {len(pairs)} SFT initializations, {len(pairs)} training-only pilots');return
    if a.command=='export':
        from .report import export
        export(work,ROOT);return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('No CUDA GPU: run tests here, run acceptance on collaborator GPU node')
    if a.gpus>torch.cuda.device_count() or 32%a.gpus or 128%a.gpus:raise ValueError('GPU count must be available and divide 32 and 128')
    supplied=read(a.sft_map) if a.sft_map else {}
    identity={'sources':source_hashes(),'protocol':protocol,'gpus':a.gpus,'environment':environment(a.gpus),
              'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'engineering':a.command=='acceptance',
              'sft_map':supplied,'storage_mode':a.storage_mode,'data':{cat:audit(ROOT,cat) for cat in active_cats}}
    freeze(work/'identity.json',identity)
    if a.command=='acceptance':
        call(py('revision.smoke'))
        sft_paths={}
        for cat,size in pairs:
            cp=sft(work,cat,size,a.gpus,supplied,storage_mode=a.storage_mode);sft_paths[cat+'-'+size]=str(cp)
            for v in ACCEPTANCE_VARIANTS:
                item=dict(category=cat,size=size,variant=v,seed=11)
                name,cfg=configuration(work,item,cp,protocol,engineering=True,storage_mode=a.storage_mode)
                train(work,cfg,a.gpus,True,seal_now=True);evaluate(work,item['category'],Path(cfg['output'])/'final',name,True)
        write(work/'sft-map.json',sft_paths)
        write(work/'acceptance.json',{'status':'passed','sources':source_hashes(),'gpus':a.gpus,'environment':environment(a.gpus),
            'pairs':[list(p) for p in pairs],'variants':list(ACCEPTANCE_VARIANTS),
            'limits':'Two-step engineering execution on longest-history training rows for accepted pairs. No accuracy claim.'});return
    if not a.acceptance:raise ValueError('Use --acceptance <acceptance work-dir> after target-GPU acceptance')
    accepted=read(Path(a.acceptance)/'acceptance.json')
    if accepted['status']!='passed' or accepted['sources']!=source_hashes() or accepted['gpus']!=a.gpus or accepted['environment']!=environment(a.gpus):raise ValueError('Acceptance evidence does not match current code/GPU count')
    if 'pairs' in accepted and not set(pairs).issubset({tuple(p) for p in accepted['pairs']}):
        raise ValueError('Requested (category, size) pairs exceed accepted pairs')
    supplied={**read(Path(a.acceptance)/'sft-map.json'),**supplied}
    for cat,size in pairs:
        sub=[x for x in items if x['category']==cat and x['size']==size]
        cp=sft(work,cat,size,a.gpus,supplied,storage_mode=a.storage_mode)
        evaluate(work,cat,cp,cat+'-'+size+'-sft')
        pilot=None
        if any(x['variant']=='fixed_budget' or x['variant'] in BUDGET_VARIANTS for x in sub):
            pitem=dict(category=cat,size=size,variant='g1p1a1',seed=101)
            pname,pcfg=configuration(work,pitem,cp,protocol,storage_mode=a.storage_mode,steps=120)
            pcfg['retain_steps']=[];pcfg['output']=str(work/'pilots'/pname)
            train(work,pcfg,a.gpus,seal_now=True)
            pilotpath=work/'pilots'/(cat+'-'+size+'.json')
            if not pilotpath.exists():
                values=[]
                for f in Path(pcfg['output']).glob('groups-rank*.jsonl'):
                    for line in f.open():
                        event=json.loads(line)
                        if event['planned_guidance']:values.append(len(event['planned_guidance']))
                if not values:raise ValueError('No target-missing groups in pilot')
                budget=max(1,min(9,int(sum(values)/len(values)+.5)))
                # Freeze an actual training-only elapsed budget, without any validation/test score.
                cost=read(Path(pcfg['output'])/'cost.json')
                write(pilotpath,{'fixed_budget':budget,'pilot_seed':101,'gpu_hour_budget':2*cost['gpu_hours'],'cost_sha256':sha(Path(pcfg['output'])/'cost.json')})
            pilot=read(pilotpath)
        for item in sub:
            name,cfg=configuration(work,item,cp,protocol,pilot,storage_mode=a.storage_mode)
            path=train(work,cfg,a.gpus,seal_now=False)
            run=Path(cfg['output']);evaluate(work,cat,run/'final',name)
            # Validation and fixed600 tests are distinct; no checkpoint chosen on test scores.
            evaluate(work,cat,run/'final',name+'-valid',split='valid')
            if item['variant'] in BUDGET_VARIANTS and pilot is not None:
                cost=read(run/'cost.json');by_step={x['step']:x for x in cost['steps']}
                eligible=[step for step in range(protocol['save_steps'],cfg['steps']+1,protocol['save_steps'])
                          if step in by_step and by_step[step]['cumulative_seconds']*a.gpus/3600<=pilot['gpu_hour_budget']]
                if eligible:
                    step=max(eligible)
                    ckpt=run/'final' if step==cfg['steps'] else run/f'checkpoint-{step}'
                    if ckpt.exists(): evaluate(work,cat,ckpt,name+'-equal-compute')
                    elif not (work/'predictions'/(name+'-equal-compute.score.json')).exists():
                        raise ValueError('Missing equal-compute checkpoint: '+str(ckpt))
                    write(work/'budget-selection'/(name+'.json'),{'step':step,'budget':pilot['gpu_hour_budget'],
                        'realized_gpu_hours':by_step[step]['cumulative_seconds']*a.gpus/3600,'policy':'last saved checkpoint within frozen training-only budget','cap_reached':step==cfg['steps']})
                else:write(work/'budget-selection'/(name+'.json'),{'status':'no_saved_checkpoint_within_budget','budget':pilot['gpu_hour_budget']})
            if item['variant'] in DIAG_VARIANTS:
                for step in (0,100,300,cfg['steps']):
                    diag_out=work/'diagnostics'/f'{name}-step{step}.json'
                    if diag_out.exists() and (run/'retained-files.json').exists(): continue
                    checkpoint=cp if step==0 else (run/'final' if step==cfg['steps'] else run/f'checkpoint-{step}')
                    call(py('revision.diagnostics','--config',path,'--checkpoint',checkpoint,'--output',diag_out))
                if item['variant']=='g0p0a0' and item['seed']==11:
                    call(py('revision.diagnostics','--config',path,'--checkpoint',cp,'--heldout',
                        '--output',work/'diagnostics'/f'{cat}-{size}-frozen-sampler.json'))
            finalize_run(run,storage_mode=a.storage_mode)
    full_unfiltered=a.suite in ('acl_core','legacy153') and not any((cats,szs,vs,sds))
    write(work/'completion.json',{'status':'implemented_public_suite_complete' if full_unfiltered else 'staged_suite_complete',
        'suite':a.suite,'storage_mode':a.storage_mode,'categories':active_cats,'sizes':sorted({s for _,s in pairs}),
        'scientific_coverage':'declared_sid_adaptations_excluding_vstar_and_internal',
        'training_runs':len(items),'items':items,'checkpoint_storage':str(work),'hf_uploaded':False})
    seal(work)
    from .report import export
    export(work,ROOT)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['inspect','audit','plan','acceptance','run','export'])
    p.add_argument('--work-dir',default='work/daso');p.add_argument('--gpus',type=int,default=1)
    p.add_argument('--suite',choices=['acl_phase1','acl_v2_check','acl_v2_phase1','acl_core','legacy153','e8'],default='acl_core')
    p.add_argument('--categories',help='Comma-separated categories (e.g. Office_Products)')
    p.add_argument('--sizes',help='Comma-separated model sizes (e.g. 1.5B,3B or 7B)')
    p.add_argument('--variants',help='Comma-separated variant names')
    p.add_argument('--seeds',help='Comma-separated integer seeds (e.g. 11,22,33)')
    p.add_argument('--storage-mode',choices=['compact','full'],default='compact')
    p.add_argument('--sft-map');p.add_argument('--acceptance');a=p.parse_args()
    if a.command in ('acceptance','run','export'):
        from .locking import WorkLock
        with WorkLock(a.work_dir):main(a)
    else:main(a)
