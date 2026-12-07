"""Public data audit and prompts. Never use the legacy history-to-target dictionary."""
import ast
import csv
from pathlib import Path
from .core import sha, sid, write


def files(root, category):
    out = {}
    for split, ext in [('train','csv'),('valid','csv'),('test','csv'),('info','txt')]:
        matches = sorted((Path(root)/'data'/'Amazon'/split).glob(category+'*.'+ext))
        if len(matches) != 1: raise ValueError(f'Expected exactly one {category} {split} file: {matches}')
        out[split] = matches[0]
    out['index'] = Path(root)/'data'/'Amazon'/'index'/(category+'.index.json')
    out['items'] = Path(root)/'data'/'Amazon'/'index'/(category+'.item.json')
    return out


def catalog(path):
    mapping = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split('\t')
        if len(parts) != 3: raise ValueError('Malformed catalog row')
        key = sid(parts[0])
        mapping.setdefault(key, []).append(parts[2])
    if len(set(map(len,mapping))) != 1: raise ValueError('Mixed SID depth')
    return mapping


def rows(path):
    with open(path,newline='') as f:
        for i,row in enumerate(csv.DictReader(f)):
            history = ast.literal_eval(row['history_item_sid'])
            if not isinstance(history,list): raise ValueError('Invalid history')
            yield {'id':i,'user':row['user_id'],'history':[sid(x) for x in history],
                   'target':sid(row['item_sid']),'item':str(row['item_id'])}


def prompt(row, evaluation=False, prompt_mode='upstream'):
    history = ', '.join(''.join(x) for x in row['history'])
    header = ('Below is an instruction that describes a task, paired with an input that provides further context. '
              'Write a response that appropriately completes the request. \n\n### Instruction:\n'
              'Can you predict the next possible item that the user may expect?\n\n')
    if evaluation:
        instruction = header
        text = f'Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}'
    else:
        instruction = header if prompt_mode == 'unified' else ''
        text = f'The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?'
    return instruction + f'### User Input: \n{text}\n\n### Response:\n'


def audit(root, category):
    fs=files(root,category); cat=catalog(fs['info']); counts={}; hashes={k:sha(p) for k,p in fs.items()}
    splitkeys={}; duplicates={}
    for split in ('train','valid','test'):
        rs=list(rows(fs[split]));counts[split]=len(rs)
        keys=set(); duplicates[split]=0
        for r in rs:
            if r['item'] not in cat.get(r['target'], []): raise ValueError(f'{split}: SID/item mismatch')
            if any(x not in cat for x in r['history']): raise ValueError('History outside catalog')
            key=(r['user'],tuple(r['history']),r['target'])
            if key in keys: duplicates[split]+=1
            keys.add(key)
        splitkeys[split]=keys
    overlaps={a+'-'+b:len(splitkeys[a]&splitkeys[b]) for a,b in [('train','valid'),('train','test'),('valid','test')]}
    # Preserve released splits; disclose repeated interactions rather than silently resplit.
    return {'category':category,'counts':counts,'catalog_items':len(cat),'depth':len(next(iter(cat))),
            'hashes':hashes,'exact_example_overlap':overlaps,'within_split_duplicates':duplicates,'collision_count':sum(len(v)-1 for v in cat.values()),
            'ambiguous_sid_count':sum(len(v)>1 for v in cat.values()),
            'metric_semantics':'SID retrieval; original mapping contains item collisions. Report unambiguous subset separately.',
            'limits':'Audit verifies released splits; timestamps/original experimental provenance are not recoverable from these CSVs.'}
