"""E5 frozen training panel, and paired beam versus stochastic held-out diagnostics."""
import argparse,json,random
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from .core import read,write,sha,depth,rewards,advantages,sid
from .data_io import files,catalog,rows,prompt
from .modeling import SIDEngine


def summary(raw,final,forced,target,c,rs,adv):
    m=len(target)
    def flat(xs):return max(xs)-min(xs)<=1e-8
    active=sum(m-j for j in forced)
    if adv and isinstance(adv[0],list):
        act_adv=sum(abs(adv[i][l])>1e-8 for i,j in enumerate(forced) for l in range(j,m))/active
    else:
        act_adv=sum((m-j)*(abs(a)>1e-8) for j,a in zip(forced,adv))/active
    return {'raw_no_prefix':max(depth(x,target) for x in raw)==0,
            'raw_no_target':target not in raw,'final_no_target':target not in final,
            'raw_flat_base':flat(rewards(raw,target,False)), 'final_flat_base':flat(rewards(final,target,False)),
            'raw_flat_actual':flat(rewards(raw,target,c['prefix'])),'final_flat_actual':flat(rs),
            'active_advantage':act_adv,
            'active_tokens':active,'terminal_entries':forced.count(m),'guided_entries':sum(j>0 for j in forced)}


def run(a):
    cfg=read(a.config);fs=files(cfg['repo'],cfg['category']);out=Path(a.output)
    identity={'config_sha256':sha(a.config),'checkpoint':str(Path(a.checkpoint).resolve()),
              'weights':{p.name:sha(p) for p in Path(a.checkpoint).glob('*.safetensors')},'panel_seed':2027,'panel_size':a.panel,'heldout':a.heldout}
    if out.exists():
        if read(out)['identity']!=identity:raise ValueError('Diagnostic identity mismatch')
        return
    if not torch.cuda.is_available() and not a.engineering:raise RuntimeError('Diagnostics require CUDA')
    tok=AutoTokenizer.from_pretrained(a.checkpoint);tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(a.checkpoint,torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    model.to('cuda' if torch.cuda.is_available() else 'cpu').eval();e=SIDEngine(tok,catalog(fs['info']))
    records=list(rows(fs['test' if a.heldout else 'train']));random.Random(2027).shuffle(records);records=records[:a.panel]
    events=[]
    for r in records:
        set_seed(2027+r['id']);text=prompt(r,evaluation=a.heldout)
        raw,final,forced,rs,adv,planned=e.group(model,text,r['target'],cfg['control'],random.Random(2027+r['id']))
        ev={'id':r['id'],**summary(raw,final,forced,r['target'],cfg['control'],rs,adv)}
        if a.heldout:
            beam=e.beam(model,text)[:16]
            ev['beam_no_prefix']=max(depth(x,r['target']) for x in beam)==0
            ev['beam_no_target']=r['target'] not in beam
        events.append(ev)
    means={k:sum(float(x[k]) for x in events)/len(events) for k in events[0] if k!='id'}
    guided=sum(x['guided_entries'] for x in events)
    means['terminal_fraction']=sum(x['terminal_entries'] for x in events)/guided if guided else None
    write(out,{'identity':identity,'n':len(events),'means':means,'events':events,'cost':e.cost,'engineering':a.engineering})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True);p.add_argument('--panel',type=int,default=128)
    p.add_argument('--heldout',action='store_true');p.add_argument('--engineering',action='store_true');run(p.parse_args())
