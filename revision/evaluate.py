"""Unguided 50-beam evaluation with append-only per-example journals and identity checks."""
import argparse,json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from .core import read,write,sha,metrics,sid
from .data_io import files,catalog,rows,prompt
from .modeling import SIDEngine


def run(a):
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    fs=files(a.repo,a.category);cp=Path(a.checkpoint)
    identity={'checkpoint':str(cp.resolve()),'weights':{p.name:sha(p) for p in cp.glob('*.safetensors')},
              'data_sha256':sha(fs[a.split]),'info_sha256':sha(fs['info']),'split':a.split,'beams':50,'limit':a.limit}
    if not identity['weights']:raise ValueError('Checkpoint weights missing')
    meta=out.with_suffix('.identity.json')
    if meta.exists() and read(meta)!=identity:raise ValueError('Prediction identity changed; use a new output')
    write(meta,identity)
    done={}
    if out.exists():
        # Only an incomplete final line may be discarded after a killed writer.
        with out.open('rb+') as f:
            offset=0
            for line in f:
                if not line.endswith(b'\n'):f.truncate(offset);break
                rec=json.loads(line)
                if rec['id'] in done:raise ValueError('Duplicate prediction ID')
                done[rec['id']]=rec;offset+=len(line)
    cat=catalog(fs['info']);data=list(rows(fs[a.split]));data=data[:a.limit] if a.limit else data
    if set(done)-{r['id'] for r in data}:raise ValueError('Unexpected prediction IDs')
    if len(done)<len(data):
        if not torch.cuda.is_available() and not a.engineering:raise RuntimeError('Evaluation requires CUDA')
        set_seed(42);tok=AutoTokenizer.from_pretrained(cp);tok.pad_token=tok.eos_token
        model=AutoModelForCausalLM.from_pretrained(cp,torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        model.to('cuda' if torch.cuda.is_available() else 'cpu').eval();engine=SIDEngine(tok,catalog(fs['info']))
        with out.open('a') as f:
            for r in data:
                if r['id'] in done:continue
                ranked=engine.beam(model,prompt(r,evaluation=True))
                m=metrics(ranked,r['target']);record={'id':r['id'],'user':r['user'],'target':''.join(r['target']),
                    'predictions':[''.join(x) for x in ranked],'unambiguous_target':len(cat[r['target']])==1,**m}
                f.write(json.dumps(record)+'\n');f.flush();done[r['id']]=record
    if not data:raise ValueError('Empty evaluation set')
    score={k:sum(x[k] for x in done.values())/len(data) for k in ('hr5','ndcg5','hr10')}
    if not 0<=score['ndcg5']<=score['hr5']<=score['hr10']<=1:raise ValueError('Metric invariant failed')
    unambiguous=[x for x in done.values() if x['unambiguous_target']]
    subset={k:sum(x[k] for x in unambiguous)/len(unambiguous) if unambiguous else None for k in ('hr5','ndcg5','hr10')}
    write(out.with_suffix('.score.json'),{'n':len(data),**score,'metric_semantics':'SID hit, not strict item hit on colliding SIDs','unambiguous_target_subset':{'n':len(unambiguous),**subset},'identity':identity,'predictions_sha256':sha(out),'engineering':a.engineering})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',default='.');p.add_argument('--category',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--split',choices=['valid','test'],default='test');p.add_argument('--limit',type=int,default=0)
    p.add_argument('--engineering',action='store_true');run(p.parse_args())
