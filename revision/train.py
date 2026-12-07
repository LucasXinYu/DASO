"""Paper controls with standard HF checkpoint/optimizer/RNG recovery, single-node DDP."""
import argparse
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, TrainerCallback, set_seed
from .core import read,write,sha,audit_control,prune_checkpoints,update_g2rpo_ell
from .data_io import catalog,files,rows,prompt
from .modeling import SIDEngine,surrogate,luffy_surrogate,logps_from_dist,exact_token_kl


class RecordDataset(torch.utils.data.Dataset):
    def __init__(self,path):self.records=list(rows(path))
    def __len__(self):return len(self.records)
    def __getitem__(self,i):return self.records[i]


class Timing(TrainerCallback):
    def __init__(self,out):self.out=Path(out);self.started=None;self.total=0.;self.steps=[]
    def on_train_begin(self,args,state,control,**kw):
        p=self.out/'cost.json'
        if p.exists():
            old=read(p);self.steps=[x for x in old['steps'] if x['step']<=state.global_step]
            self.total=self.steps[-1]['cumulative_seconds'] if self.steps else 0.
    def on_step_begin(self,args,state,control,**kw):
        if torch.cuda.is_available():torch.cuda.synchronize()
        self.started=time.perf_counter()
    def on_step_end(self,args,state,control,**kw):
        if torch.cuda.is_available():torch.cuda.synchronize()
        elapsed=time.perf_counter()-self.started
        if torch.distributed.is_initialized():
            t=torch.tensor(elapsed,device=args.device);torch.distributed.all_reduce(t,op=torch.distributed.ReduceOp.MAX);elapsed=t.item()
        peak=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        if torch.distributed.is_initialized():
            t=torch.tensor(peak,device=args.device);torch.distributed.all_reduce(t,op=torch.distributed.ReduceOp.MAX);peak=int(t.item())
        self.total+=elapsed;self.steps.append({'step':state.global_step,'seconds':elapsed,'cumulative_seconds':self.total})
        if state.is_world_process_zero:
            write(self.out/'cost.json',{'training_seconds':self.total,'gpu_hours':self.total*args.world_size/3600,
                'world_size':args.world_size,'steps':self.steps,'peak_allocated_bytes':peak if peak else None,
                'scope':'training steps incl raw/guided/retry/reference/teacher/anchor passes; excludes checkpoint IO and evaluation; wall time recorded separately'})


class JournalRecovery(TrainerCallback):
    def __init__(self,out,rank):self.path=Path(out)/f'groups-rank{rank}.jsonl'
    def on_train_begin(self,args,state,control,**kw):
        if not self.path.exists():return
        tmp=self.path.with_suffix('.recovering')
        with self.path.open() as src,tmp.open('w') as dst:
            for line in src:
                if not line.endswith('\n'):break
                e=json.loads(line)
                if e['step']<state.global_step:dst.write(line)
        tmp.replace(self.path)


class CompactCheckpoints(TrainerCallback):
    """Keep full optimizer/RNG state only on the newest checkpoint; retain weights-only at retain_steps."""
    def __init__(self,out,retain_steps):self.out=Path(out);self.retain_steps=list(retain_steps)
    def on_save(self,args,state,control,**kw):
        if state.is_world_process_zero:
            prune_checkpoints(self.out,retain_steps=self.retain_steps,keep_latest_state=True)


class G2RPOACallback(TrainerCallback):
    """Synchronize batch-mean reward across ranks and adapt global guidance length ell (G2RPO-A)."""
    def __init__(self,out,controller,max_depth,window):
        self.path=Path(out)/'g2rpo_state.json';self.controller=controller
        self.max_depth=max_depth;self.window=window;self.records=[]
    def on_train_begin(self,args,state,control,**kw):
        if self.path.exists():
            old=read(self.path)
            self.records=[x for x in old['steps'] if x['step']<=state.global_step]
            self.controller['history']=[x['reward'] for x in self.records]
            self.controller['ell']=self.records[-1]['ell'] if self.records else float(self.max_depth)
        else:
            self.records=[];self.controller['history']=[];self.controller['ell']=float(self.max_depth)
        self.controller['step_hits']=[]
    def on_step_end(self,args,state,control,**kw):
        hits=self.controller['step_hits'];total=float(sum(hits));count=float(len(hits))
        self.controller['step_hits']=[]
        if torch.distributed.is_initialized():
            t=torch.tensor([total,count],device=args.device,dtype=torch.float64)
            torch.distributed.all_reduce(t,op=torch.distributed.ReduceOp.SUM)
            total,count=float(t[0].item()),float(t[1].item())
        rk=total/count if count>0 else 0.0
        ell=update_g2rpo_ell(self.controller['ell'],rk,self.controller['history'],self.max_depth,self.window)
        self.controller['history'].append(rk);self.controller['ell']=ell
        self.records.append({'step':state.global_step,'reward':rk,'ell':ell})
        if state.is_world_process_zero:
            write(self.path,{'max_depth':self.max_depth,'window':self.window,'steps':self.records})


class DASOTrainer(Trainer):
    def __init__(self,*args,engine,reference,control,recipe,g2rpo_state=None,**kw):
        super().__init__(*args,**kw);self.engine=engine;self.reference=reference;self.experiment_control=control;self.recipe=recipe
        self.g2rpo_state=g2rpo_state
        if self.reference is not None:
            self.reference.to(self.args.device).eval()
            for p in self.reference.parameters():p.requires_grad_(False)
        self.model_accepts_loss_kwargs=False
        self.events=Path(self.args.output_dir)/f'groups-rank{self.args.process_index}.jsonl'
        self.events.parent.mkdir(parents=True,exist_ok=True)

    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        r=inputs[0];c=self.experiment_control;text=prompt(r,prompt_mode=c.get('prompt_mode','upstream'));target=tuple(r['target'])
        bare=self.accelerator.unwrap_model(model)
        # No dropout drift between rollout, old/reference scores and differentiable scores.
        model.eval()
        before=dict(self.engine.cost)
        device=self.args.device
        if c['objective']=='sft':
            loss=-self.engine.logps(model,text,[target]).mean()
            event={'step':self.state.global_step,'row_id':r['id'],'user':r['user'],
                   'planned_guidance':[],'forced':[0],'off_policy':[True],'rewards':[],'advantages':[],
                   'raw':[],'final':[''.join(target)],'target':''.join(target),
                   'kl':0.0,'clipped_fraction':0.0,'active_tokens':float(self.engine.m),
                   'cost':{k:v-before[k] for k,v in self.engine.cost.items()}}
            with self.events.open('a') as f:f.write(json.dumps(event)+'\n')
            return loss
        st={'step':self.state.global_step,'max_steps':self.args.max_steps,
            'g2rpo_ell':self.g2rpo_state['ell'] if self.g2rpo_state is not None else float(self.engine.m-1)}
        raw,group,forced,rs,advs,planned=self.engine.group(bare,text,target,c,random,state=st)
        off_policy=list(self.engine.last_off_policy)
        if self.g2rpo_state is not None:
            self.g2rpo_state['step_hits'].append(sum(x==target for x in raw)/len(raw))
        mask=torch.tensor([[float(j>=n) for j in range(self.engine.m)] for n in forced],device=device)
        if c['objective']=='opsd':
            if c.get('opsd_teacher','current')=='frozen_sft':
                marker='\n\n### Response:\n'
                hint=f'\nReference target next item SID: {"".join(target)}'
                teacher_text=text.replace(marker,hint+marker,1) if marker in text else text+hint+'\n'
                teacher_model=self.reference
            else:
                teacher_text=text+'Training target SID: '+''.join(target)+'\nPredict the next item SID:\n'
                teacher_model=bare
            with torch.no_grad():teach=self.engine.distribution(teacher_model,teacher_text,group)
            student=self.engine.distribution(model,text,group)
            losses=[(t.exp()*(t-s)).sum().clamp_min(0.0) for tr,sr in zip(teach,student) for (t,_),(s,_) in zip(tr,sr)]
            loss=torch.stack(losses).mean();kl=loss.detach();clipped=loss.detach()*0
        elif c['objective']=='luffy':
            if c.get('kl_mode','k3')=='exact':
                with torch.no_grad():ref_dist=self.engine.distribution(self.reference,text,group)
                cur_dist=self.engine.distribution(model,text,group)
                current=logps_from_dist(cur_dist);old=current.detach();ref=logps_from_dist(ref_dist)
                ekl=exact_token_kl(cur_dist,ref_dist)
            else:
                with torch.no_grad():
                    old=self.engine.logps(bare,text,group)
                    ref=self.engine.logps(self.reference,text,group)
                current=self.engine.logps(model,text,group);ekl=None
            off_t=torch.tensor(off_policy,device=device,dtype=torch.bool)
            loss,kl,clipped=luffy_surrogate(current,old,ref,torch.tensor(advs,device=device),off_t,
                                            beta=self.recipe['beta'],clip=self.recipe['prospective']['clip'],
                                            gamma=c['off_policy_gamma'],exact_kl=ekl)
        else:
            if c.get('kl_mode','k3')=='exact':
                with torch.no_grad():ref_dist=self.engine.distribution(self.reference,text,group)
                cur_dist=self.engine.distribution(model,text,group)
                current=logps_from_dist(cur_dist);old=current.detach();ref=logps_from_dist(ref_dist)
                ekl=exact_token_kl(cur_dist,ref_dist)
            else:
                with torch.no_grad():
                    old=self.engine.logps(bare,text,group)
                    ref=self.engine.logps(self.reference,text,group)
                current=self.engine.logps(model,text,group);ekl=None
            loss,kl,clipped=surrogate(current,old,ref,torch.tensor(advs,device=device),mask,
                                     beta=self.recipe['beta'],clip=self.recipe['prospective']['clip'],exact_kl=ekl)
        if c['anchor']:
            # Ground-truth complete SID, including tokens forced in guided trajectories.
            tgt_lp=self.engine.logps(model,text,[target])
            anchor=-tgt_lp.sum() if c.get('anchor_reduction','mean')=='sum' else -tgt_lp.mean()
            loss=loss+c['anchor']*anchor
        event={'step':self.state.global_step,'row_id':r['id'],'user':r['user'],
               'planned_guidance':planned,'forced':forced,'off_policy':off_policy,'rewards':rs,'advantages':advs,
               'raw':[''.join(x) for x in raw],'final':[''.join(x) for x in group],
               'target':''.join(target),'kl':float(kl.detach()),'clipped_fraction':float(clipped.detach()),
               'active_tokens':float(mask.sum()),'cost':{k:v-before[k] for k,v in self.engine.cost.items()}}
        if self.g2rpo_state is not None: event['g2rpo_ell']=st['g2rpo_ell']
        with self.events.open('a') as f:f.write(json.dumps(event)+'\n')
        return loss


def run(a):
    cfg=read(a.config);protocol=cfg['protocol'];c=cfg['control'];audit_control(cfg['variant'],c)
    if not a.engineering and not torch.cuda.is_available():raise RuntimeError('Scientific training requires CUDA')
    if a.engineering and cfg['steps']>2:raise ValueError('Engineering run must have at most two updates')
    world=int(os.environ.get('WORLD_SIZE','1'));batch=protocol['prospective']['prompt_batch']
    if batch%world:raise ValueError('GPU count must divide effective prompt batch 32')
    storage_mode=cfg.get('storage_mode','compact');retain_steps=cfg.get('retain_steps',[])
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        done=read(out/'complete.json')
        if done['config_sha256']!=sha(a.config) or done['steps']!=cfg['steps']:raise ValueError('Completed run identity mismatch')
        for name,h in done['checkpoint_files'].items():
            if sha(out/name)!=h:raise ValueError('Completed checkpoint integrity failure')
        if not (out/'pruned-checkpoints.json').exists():
            for name,h in done.get('intermediate_files',{}).items():
                if sha(out/name)!=h:raise ValueError('Intermediate checkpoint integrity failure')
        return
    set_seed(cfg['seed']);dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tokenizer=AutoTokenizer.from_pretrained(cfg['sft'])
    tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(cfg['sft'],torch_dtype=dtype,attn_implementation='sdpa')
    need_ref=c['objective'] in ('grpo','luffy') or (c['objective']=='opsd' and c.get('opsd_teacher','current')=='frozen_sft')
    ref=AutoModelForCausalLM.from_pretrained(cfg['sft'],torch_dtype=dtype,attn_implementation='sdpa') if need_ref else None
    fs=files(cfg['repo'],cfg['category']);engine=SIDEngine(tokenizer,catalog(fs['info']),protocol['prospective']['max_prompt_tokens'])
    dataset=RecordDataset(fs['train'])
    if a.engineering:dataset.records=sorted(dataset.records,key=lambda r:len(r["history"]),reverse=True)[:max(batch,2)]
    args=TrainingArguments(output_dir=str(out),max_steps=cfg['steps'],per_device_train_batch_size=1,
        gradient_accumulation_steps=batch//world,learning_rate=protocol['learning_rate'],
        lr_scheduler_type='cosine',warmup_ratio=.03,weight_decay=0.,max_grad_norm=.3,
        bf16=torch.cuda.is_available(),use_cpu=a.engineering and not torch.cuda.is_available(),
        save_steps=1 if a.engineering else protocol['save_steps'],save_total_limit=None,
        logging_steps=1,report_to='none',remove_unused_columns=False,seed=cfg['seed'],data_seed=cfg['seed'],
        gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        ddp_find_unused_parameters=False,dataloader_num_workers=0,optim='adamw_torch',save_safetensors=True)
    cbs=[Timing(out),JournalRecovery(out,args.process_index)]
    if storage_mode=='compact' and not a.engineering:
        cbs.append(CompactCheckpoints(out,retain_steps))
    g2rpo_state=None
    if c['allocation']=='g2rpo_a':
        g2rpo_state={'ell':float(engine.m-1),'history':[],'step_hits':[]}
        cbs.append(G2RPOACallback(out,g2rpo_state,engine.m-1,c['history_window']))
    trainer=DASOTrainer(model=model,args=args,train_dataset=dataset,data_collator=lambda rows:rows,
        processing_class=tokenizer,engine=engine,reference=ref,control=c,recipe=protocol,
        g2rpo_state=g2rpo_state,callbacks=cbs)
    checkpoints=sorted(out.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    resumed=str(checkpoints[-1]) if checkpoints else None
    start=time.time();trainer.train(resume_from_checkpoint=resumed)
    trainer.save_model(str(out/'final'));tokenizer.save_pretrained(str(out/'final')) if trainer.is_world_process_zero() else None
    if torch.distributed.is_initialized():torch.distributed.barrier()
    if trainer.is_world_process_zero():
        if storage_mode=='compact' and not a.engineering:
            prune_checkpoints(out,retain_steps=retain_steps,keep_latest_state=False)
        retained={};intermediate={}
        for p in out.rglob('*'):
            if not p.is_file() or p.name in ('complete.json','pruned-checkpoints.json') or p.suffix in ('.jsonl',):continue
            rel=str(p.relative_to(out))
            (intermediate if rel.startswith('checkpoint-') else retained)[rel]=sha(p)
        write(out/'complete.json',{'config_sha256':sha(a.config),'steps':trainer.state.global_step,
            'engineering':a.engineering,'storage_mode':storage_mode,'retain_steps':retain_steps,
            'invocation_wall_seconds':time.time()-start,
            'checkpoint_files':retained,'intermediate_files':intermediate})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--engineering',action='store_true');run(ap.parse_args())
