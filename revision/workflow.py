"""Single canonical public experiment workflow. One controller, one GPU node."""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from .core import read,write,sha,controls,audit_control
from .data_io import files,audit

ROOT=Path(__file__).resolve().parents[1]


def environment(gpus):
    import torch
    from importlib.metadata import version
    return {'python':platform.python_version(),'packages':{k:version(k) for k in ['torch','transformers','accelerate','datasets','huggingface-hub','pandas','numpy','scipy','fire']},
        'cuda':torch.version.cuda,'gpu_names':[torch.cuda.get_device_name(i) for i in range(gpus)],
        'gpu_memory_bytes':[torch.cuda.get_device_properties(i).total_memory for i in range(gpus)]}


def source_hashes():
    paths=list((ROOT/'revision').rglob('*.py'))+[ROOT/'sft.py',ROOT/'data.py',ROOT/'revision'/'protocol.json',ROOT/'revision'/'requirements.txt']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def inventory():
    """12 full-public controls plus Office terminal controls: 153 runs, no duplicate table runs."""
    items=[]
    for cat in ('Office_Products','Industrial_and_Scientific'):
        for size in ('1.5B','3B'):
            names=list(controls())
            if not (cat=='Office_Products' and size=='1.5B'):
                names=[n for n in names if n not in ('drop_terminal','reallocate_terminal','active_only')]
            for name in names:
                for seed in (11,22,33):items.append({'category':cat,'size':size,'variant':name,'seed':seed})
    return items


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


def configuration(work,item,sft,protocol,pilot=None,engineering=False):
    c=controls()[item['variant']]
    if item['variant']=='fixed_budget':
        if not pilot:raise ValueError('Pilot required')
        c['fixed_budget']=pilot['fixed_budget']
    audit_control(item['variant'],c)
    name=f"{item['category']}-{item['size']}-{item['variant']}-{item['seed']}"
    return name,{'repo':str(ROOT),'category':item['category'],'variant':item['variant'],'seed':item['seed'],
        'sft':str(sft),'output':str(work/'runs'/name),'steps':2 if engineering else protocol['steps'],
        'protocol':protocol,'control':c,'engineering':engineering}


def train(work,cfg,gpus,engineering=False):
    cfgpath=work/'configs'/(Path(cfg['output']).name+'.json');freeze(cfgpath,cfg)
    out=Path(cfg['output'])
    if (out/'retained-files.json').exists():verify(out);return cfgpath
    if not (out/'complete.json').exists():
        call(launch(gpus,'revision.train','--config',cfgpath,*(['--engineering'] if engineering else [])))
    evidence=read(out/'complete.json')
    if evidence['config_sha256']!=sha(cfgpath) or evidence['steps']!=cfg['steps']:raise ValueError('Incomplete training evidence')
    for n,h in evidence['checkpoint_files'].items():
        if sha(out/n)!=h:raise ValueError('Checkpoint changed')
    seal(out);return cfgpath


def evaluate(work,category,checkpoint,name,engineering=False,split='test'):
    output=work/'predictions'/(name+'.jsonl')
    call(py('revision.evaluate','--repo',ROOT,'--category',category,'--checkpoint',checkpoint,'--output',output,
            '--split',split,*(['--engineering','--limit','2'] if engineering else [])))


def sft(work,cat,size,gpus,supplied):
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
    call(cmd);seal(out);return out/'final_checkpoint'


def main(a):
    if a.command=='inspect':
        import torch
        print(json.dumps({'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,
            'cuda':torch.version.cuda,'gpu_count':torch.cuda.device_count(),
            'gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},indent=2));return
    if a.command=='audit':
        for cat in read(ROOT/'revision/protocol.json')['datasets']:print(json.dumps(audit(ROOT,cat),indent=2))
        return
    work=Path(a.work_dir).resolve();work.mkdir(parents=True,exist_ok=True)
    protocol=read(ROOT/'revision/protocol.json');items=inventory()
    if a.command=='plan':
        write(work/'plan.json',{'runs':items,'training_runs':len(items),'shared_sft':4,'training_only_pilots':4,
            'missing':['E1 LUFFY/BREAD/Prefix-RFT/full V-STAR faithful SID adapters','internal data/checkpoints','E8 new catalogs/7B/four-level SIDs']})
        print(f'{len(items)} public training runs, 4 SFT initializations, 4 training-only pilots');return
    if a.command=='export':
        from .report import export
        export(work,ROOT);return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('No CUDA GPU: run tests here, run acceptance on collaborator GPU node')
    if a.gpus>torch.cuda.device_count() or 32%a.gpus or 128%a.gpus:raise ValueError('GPU count must be available and divide 32 and 128')
    supplied=read(a.sft_map) if a.sft_map else {}
    identity={'sources':source_hashes(),'protocol':protocol,'gpus':a.gpus,'environment':environment(a.gpus),
              'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'engineering':a.command=='acceptance',
              'sft_map':supplied,'data':{cat:audit(ROOT,cat) for cat in protocol['datasets']}}
    freeze(work/'identity.json',identity)
    if a.command=='acceptance':
        call(py('revision.smoke'))
        sft_paths={}
        for cat in protocol['datasets']:
            for size in ('1.5B','3B'):
                cp=sft(work,cat,size,a.gpus,supplied);sft_paths[cat+'-'+size]=str(cp)
                for v in ('g0p0a0','g1p1a1','active_only','opsd_sid'):
                    item=dict(category=cat,size=size,variant=v,seed=11)
                    name,cfg=configuration(work,item,cp,protocol,engineering=True)
                    train(work,cfg,a.gpus,True);evaluate(work,item['category'],Path(cfg['output'])/'final',name,True)
        write(work/'sft-map.json',sft_paths)
        write(work/'acceptance.json',{'status':'passed','sources':source_hashes(),'gpus':a.gpus,'environment':environment(a.gpus),
            'limits':'Two-step engineering execution on longest-history training rows, all four settings. No accuracy claim.'});return
    if not a.acceptance:raise ValueError('Use --acceptance <acceptance work-dir> after target-GPU acceptance')
    accepted=read(Path(a.acceptance)/'acceptance.json')
    if accepted['status']!='passed' or accepted['sources']!=source_hashes() or accepted['gpus']!=a.gpus or accepted['environment']!=environment(a.gpus):raise ValueError('Acceptance evidence does not match current code/GPU count')
    supplied={**read(Path(a.acceptance)/'sft-map.json'),**supplied}
    for cat in protocol['datasets']:
        for size in ('1.5B','3B'):
            cp=sft(work,cat,size,a.gpus,supplied)
            evaluate(work,cat,cp,cat+'-'+size+'-sft')
            item=dict(category=cat,size=size,variant='g1p1a1',seed=101)
            name,cfg=configuration(work,item,cp,protocol);cfg['steps']=120
            cfg['output']=str(work/'pilots'/name)
            train(work,cfg,a.gpus)
            pilotpath=work/'pilots'/(cat+'-'+size+'.json')
            if not pilotpath.exists():
                values=[]
                for f in Path(cfg['output']).glob('groups-rank*.jsonl'):
                    for line in f.open():
                        event=json.loads(line)
                        if event['planned_guidance']:values.append(len(event['planned_guidance']))
                if not values:raise ValueError('No target-missing groups in pilot')
                budget=max(1,min(9,int(sum(values)/len(values)+.5)))
                # Freeze an actual training-only elapsed budget, without any validation/test score.
                cost=read(Path(cfg['output'])/'cost.json')
                write(pilotpath,{'fixed_budget':budget,'pilot_seed':101,'gpu_hour_budget':2*cost['gpu_hours'],'cost_sha256':sha(Path(cfg['output'])/'cost.json')})
            pilot=read(pilotpath)
            for item in [x for x in items if x['category']==cat and x['size']==size]:
                name,cfg=configuration(work,item,cp,protocol,pilot)
                path=train(work,cfg,a.gpus)
                run=Path(cfg['output']);evaluate(work,cat,run/'final',name)
                # Validation and fixed600 tests are distinct; no checkpoint chosen on test scores.
                evaluate(work,cat,run/'final',name+'-valid',split='valid')
                if item['variant'] in ('g0p0a0','g0p1a1','g1p1a1','opsd_sid'):
                    cost=read(run/'cost.json');by_step={x['step']:x for x in cost['steps']}
                    eligible=[step for step in range(100,601,100) if by_step[step]['cumulative_seconds']*a.gpus/3600<=pilot['gpu_hour_budget']]
                    if eligible:
                        step=max(eligible);evaluate(work,cat,run/f'checkpoint-{step}',name+'-equal-compute')
                        write(work/'budget-selection'/(name+'.json'),{'step':step,'budget':pilot['gpu_hour_budget'],
                            'realized_gpu_hours':by_step[step]['cumulative_seconds']*a.gpus/3600,'policy':'last saved checkpoint within frozen training-only budget','cap_reached':step==600})
                    else:write(work/'budget-selection'/(name+'.json'),{'status':'no_saved_checkpoint_within_budget','budget':pilot['gpu_hour_budget']})
                if item['variant'] in ('g0p0a0','g0p1a1','g1p1a1'):
                    for step in (0,100,300,600):
                        checkpoint=cp if step==0 else run/f'checkpoint-{step}'
                        call(py('revision.diagnostics','--config',path,'--checkpoint',checkpoint,
                            '--output',work/'diagnostics'/f'{name}-step{step}.json'))
                    if item['variant']=='g0p0a0' and item['seed']==11:
                        call(py('revision.diagnostics','--config',path,'--checkpoint',cp,'--heldout',
                            '--output',work/'diagnostics'/f'{cat}-{size}-frozen-sampler.json'))
    write(work/'completion.json',{'status':'implemented_public_suite_complete','scientific_coverage':'partial_review_program',
        'training_runs':len(items),'checkpoint_storage':str(work),'hf_uploaded':False})
    seal(work)
    from .report import export
    export(work,ROOT)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['inspect','audit','plan','acceptance','run','export'])
    p.add_argument('--work-dir',default='work/daso');p.add_argument('--gpus',type=int,default=1)
    p.add_argument('--sft-map');p.add_argument('--acceptance');a=p.parse_args()
    if a.command in ('acceptance','run','export'):
        from .locking import WorkLock
        with WorkLock(a.work_dir):main(a)
    else:main(a)
