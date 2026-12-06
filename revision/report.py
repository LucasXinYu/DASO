"""Export lightweight reviewed evidence. Never upload weights, raw histories or credentials."""
import csv,json,math,statistics,subprocess
from pathlib import Path
from .core import read,write,sha,sid


def paired_interval(a,b):
    if set(a)!=set(b) or len(a)<3:raise ValueError('Paired interval needs >=3 matching training seeds')
    ds=[a[s]-b[s] for s in sorted(a)]
    from scipy.stats import t
    mean=statistics.mean(ds);half=float(t.ppf(.975,len(ds)-1))*statistics.stdev(ds)/math.sqrt(len(ds))
    return {'seeds':sorted(a),'differences':ds,'mean':mean,'ci95':[mean-half,mean+half],
            'note':'Paired t interval over training seeds, conditional on fixed SFT; n=3 is small.'}


def export(work,repo):
    from .workflow import verify,inventory
    work=Path(work);repo=Path(repo);verify(work)
    completion=read(work/'completion.json')
    if completion['status'] not in ('implemented_public_suite_complete','staged_suite_complete'):
        raise ValueError('Suite not complete')
    identity=read(work/'identity.json')
    for f in (work/'sft').glob('*/external.json'):
        external=read(f)
        for name,h in external['files'].items():
            if sha(Path(external['path'])/name)!=h:raise ValueError('Shared SFT changed: '+str(f))
    items=completion.get('items') or inventory()
    rows=[];file_index={};paired={};fieldnames=[]
    for item in items:
        name=f"{item['category']}-{item['size']}-{item['variant']}-{item['seed']}"
        run=work/'runs'/name;verify(run)
        score=read(work/'predictions'/(name+'.score.json'))
        pred=work/'predictions'/(name+'.jsonl')
        if score['engineering'] or sha(pred)!=score['predictions_sha256']:raise ValueError('Invalid scientific prediction evidence')
        row={**item,**{k:score[k] for k in ('n','hr5','ndcg5','hr10')},**(score.get('level_recall') or {}),'metric_semantics':score['metric_semantics']}
        for k in row:
            if k not in fieldnames: fieldnames.append(k)
        rows.append(row)
        for metric in ('hr5','ndcg5','hr10'):
            paired.setdefault((item['category'],item['size'],metric,item['variant']),{})[item['seed']]=score[metric]
        file_index[str(run.relative_to(work))]=read(run/'retained-files.json')
        file_index[str(pred.relative_to(work))]=sha(pred)
    summary=[]
    for (cat,size,metric,variant),values in paired.items():
        summary.append({'category':cat,'size':size,'metric':metric,'variant':variant,
                        'mean':statistics.mean(values.values()),
                        'sample_std':statistics.stdev(values.values()) if len(values)>=2 else None,
                        'seeds':sorted(values)})
    contrasts=[]
    seen_pairs=sorted({(x['category'],x['size']) for x in items})
    competitors=(('g0p0a0','GRPO'),('g0p1a1','GRPO + both'),('opsd_sid','OPSD-SID'),
                 ('luffy_sid','LUFFY-SID'),('prefix_rft_sid','Prefix-RFT-SID'),
                 ('bread_sid','BREAD-SID'),('g2rpo_a_sid','G2RPO-A-SID'),
                 ('grpo_g25','GRPO (G=25)'),('raw_stats','DASO raw-only stats'),('sft_continue','SFT continue'))
    for cat,size in seen_pairs:
        for metric in ('hr5','ndcg5','hr10'):
            daso=paired.get((cat,size,metric,'g1p1a1'),{})
            for comp,label in competitors:
                other=paired.get((cat,size,metric,comp),{})
                common=sorted(set(daso)&set(other))
                if len(common)>=3:
                    contrasts.append({'category':cat,'size':size,'metric':metric,
                        'contrast':f'Full DASO minus {label}',
                        **paired_interval({s:daso[s] for s in common},{s:other[s] for s in common})})
    base_id=sha(work/'identity.json')[:16]
    session=f"{base_id}-{completion['suite']}" if completion.get('suite') else base_id
    dest=repo/'reports'/session
    if dest.exists():raise ValueError('Report exists; do not overwrite reviewed results: '+str(dest))
    dest.mkdir(parents=True)
    with (dest/'scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)
    write(dest/'seed-summary.json',summary);write(dest/'paired-contrasts.json',contrasts)
    write(dest/'protocol-and-provenance.json',identity);write(dest/'completion.json',completion)
    write(dest/'server-artifacts.json',{'root':str(work),'files':file_index,'shared_sft':[read(f) for f in (work/'sft').glob('*/external.json')],'remote_uploaded':False})
    for f in (work/'configs').glob('*.json'):write(dest/'configs'/f.name,read(f))
    for f in (work/'pilots').glob('*.json'):write(dest/'pilots'/f.name,read(f))
    for folder in ('diagnostics','budget-selection'):
        for f in (work/folder).glob('*.json'):
            payload=read(f)
            if folder=='diagnostics':payload.pop('events',None)
            write(dest/folder/f.name,payload)
    for f in (work/'predictions').glob('*.score.json'):write(dest/'metrics'/f.name,read(f))
    for f in (work/'runs').glob('*/cost.json'):
        cost=read(f);totals={};groups=0;guided=0;terminal=0
        for journal in f.parent.glob('groups-rank*.jsonl'):
            with journal.open() as stream:
                for line in stream:
                    event=json.loads(line);groups+=1
                    m=len(sid(event['target']))
                    guided+=sum(j>0 for j in event['forced']);terminal+=sum(j==m for j in event['forced'])
                    for k,v in event['cost'].items():totals[k]=totals.get(k,0)+v
        steady=[x['seconds'] for x in cost['steps'] if x['step']>20]
        cost['steady_step_seconds_mean']=statistics.mean(steady) if steady else None
        cost['steady_step_seconds_std']=statistics.stdev(steady) if len(steady)>1 else None
        cost['sampled_work']={'groups':groups,'guided_per_prompt':guided/groups if groups else None,
            'terminal_fraction':terminal/guided if guided else None,**totals}
        write(dest/'cost'/f.parent.name/'cost.json',cost)
    for f in (work/'pilots').glob('*/cost.json'):write(dest/'pilots'/f.parent.name/'cost.json',read(f))
    (dest/'RESULTS.md').write_text('''# DASO public revision results

Status: '''+completion['status']+''' (suite: '''+str(completion.get('suite','unspecified'))+''').

Fill before submitting:
- Actual code commit and any fixes; environment lock and GPU type/count.
- Main findings, negative/null results, paired-seed uncertainty, per-level recall (`lv0..lv{M-1}`), and stratified breakdowns.
- Colliding SIDs: distinguish SID retrieval from exact-item metrics; inspect unambiguous-target subset.
- `opsd_sid`, `luffy_sid`, `prefix_rft_sid`, `bread_sid`, and `g2rpo_a_sid` are declared SID adaptations (see `revision/UNCONFIRMED.md`); full V-STAR (value model + search), proprietary internal replication, and external E8 datasets remain separate unless explicitly run and reported.
- Server/storage identifier, absolute work root, retention owner, retention deadline, existing backup (or explicitly none), authorized retrieval instructions.
- Pilot budget, realized cost, incomplete budget comparisons and whether the 600-step cap was reached.

Do not include tokens or private histories. Do not claim exact reproduction of original paper runs. Original SFT checkpoints were not included upstream; new SFT variability is not captured by post-training seed intervals.
''')
    write(dest/'report-hashes.json',{str(f.relative_to(dest)):sha(f) for f in dest.rglob('*') if f.is_file()})
    print(dest)


def seal_report(path):
    path=Path(path)
    if not (path/'RESULTS.md').is_file():raise ValueError('Not a report directory')
    write(path/'report-hashes.json',{str(f.relative_to(path)):sha(f) for f in path.rglob('*') if f.is_file() and f.name!='report-hashes.json'})

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seal',required=True);seal_report(p.parse_args().seal)
