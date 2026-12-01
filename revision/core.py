"""Pure mathematical controls, metrics and file integrity helpers (no GPU imports)."""
import hashlib
import json
import math
import random
import re
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def read(path): return json.loads(Path(path).read_text())


def sid(text):
    tokens = re.findall(r'<[^<>]+>', text.strip())
    if ''.join(tokens) != text.strip(): raise ValueError('Malformed SID: ' + text[:100])
    return tuple(tokens)


def depth(a, b):
    d = 0
    for x, y in zip(a, b):
        if x != y: break
        d += 1
    return d


def largest_remainder(weights, count):
    if count == 0: return [0] * len(weights)
    total = sum(weights)
    if total <= 0: raise ValueError('Positive allocation weight required')
    x = [w * count / total for w in weights]
    out = [math.floor(v) for v in x]
    order = sorted(range(len(x)), key=lambda i: (-(x[i] - out[i]), i))
    for i in order[:count-sum(out)]: out[i] += 1
    return out


def allocation(raw, target, control, rng):
    m, g = len(target), len(raw)
    ds = [depth(x, target) for x in raw]
    if not control['guidance'] or m in ds: return []
    budget = min(9, (9 * (g*m - sum(ds)) + g*m - 1) // (g*m))
    if control['allocation'] == 'fixed_budget': budget = control['fixed_budget']
    drops = [sum(d == j for d in ds) / g for j in range(m)]
    if control['allocation'] == 'uniform': levels = [rng.randrange(1, m+1) for _ in range(budget)]
    elif control['allocation'] == 'first': levels = [1] * budget
    else: levels = [j+1 for j, n in enumerate(largest_remainder(drops, budget)) for _ in range(n)]
    if control['terminal'] == 'drop': levels = [j for j in levels if j < m]
    if control['terminal'] == 'reallocate':
        n = levels.count(m); levels = [j for j in levels if j < m]
        weights = drops[:-1]
        if not sum(weights): weights = [int(j == m-2) for j in range(m-1)]
        levels += [j+1 for j, k in enumerate(largest_remainder(weights, n)) for _ in range(k)]
    return levels


def rewards(group, target, prefix):
    g, m = len(group), len(target)
    hits = [x == target for x in group]
    den = sum(1/math.log2(i+2) for i in range(g))
    return [float(hit) - (0.3/(den*math.log2(i+2)) if any(hits) and not hit else 0)
            + (depth(x, target)/m if prefix else 0) for i,(x,hit) in enumerate(zip(group,hits))]


def advantages(rs, levels, m, active_only=False):
    selected = [r for r,j in zip(rs,levels) if not active_only or j < m]
    if not selected: raise ValueError('No active candidates')
    mean = sum(selected)/len(selected)
    # Prospective convention: population std, epsilon 1e-4; shared across all controls.
    std = math.sqrt(sum((r-mean)**2 for r in selected)/len(selected))
    return [(r-mean)/(std+1e-4) for r in rs]


def metrics(predictions, target):
    if len(predictions) != len(set(predictions)): raise ValueError('Duplicate evaluation items')
    rank = predictions.index(target)+1 if target in predictions else math.inf
    return {'hr5': float(rank <= 5), 'ndcg5': 1/math.log2(rank+1) if rank <= 5 else 0.,
            'hr10': float(rank <= 10)}


def controls():
    out = {}
    for g in (False,True):
        for p in (False,True):
            for a in (False,True):
                name = f'g{int(g)}p{int(p)}a{int(a)}'
                out[name] = dict(guidance=g,prefix=p,anchor=0.1 if a else 0.,allocation='adaptive',terminal='keep',active_only=False,objective='grpo')
    for name, changes in {
        'uniform_depth': {'allocation':'uniform'}, 'first_depth':{'allocation':'first'},
        'fixed_budget':{'allocation':'fixed_budget','fixed_budget':None},
        'drop_terminal':{'terminal':'drop'}, 'reallocate_terminal':{'terminal':'reallocate'},
        'active_only':{'active_only':True},
        'opsd_sid':{'guidance':False,'prefix':False,'anchor':0.,'objective':'opsd'},
    }.items(): out[name] = {**out['g1p1a1'], **changes}
    return out


def audit_control(name, c):
    expected = controls()[name]
    if name == 'fixed_budget':
        if not isinstance(c.get('fixed_budget'),int) or not 1 <= c['fixed_budget'] <= 9:
            raise ValueError('Fixed budget requires a frozen training-only pilot value in [1,9]')
        expected['fixed_budget'] = c['fixed_budget']
    if c != expected: raise ValueError('Undeclared intervention: '+name)
