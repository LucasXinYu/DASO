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


def prefix_rft_scale(step, total_steps):
    if total_steps <= 1: return 1.0
    progress = min(1.0, max(0.0, step / (total_steps - 1)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def update_g2rpo_ell(ell, current_reward, history, max_depth, window=2, eps=1e-3):
    """Adaptive guidance length update adapted from G2RPO-A (ACL 2026, arXiv:2508.13023).

    Decreases guidance length when step reward improves over the recent T-step moving average,
    and increases it when reward drops; clamped to [0, max_depth] with per-step ratio in [0.5, 2.0].
    """
    recent = list(history[-window:]) if window > 0 else []
    if not recent: return float(min(max_depth, max(0.0, ell)))
    avg = sum(recent) / len(recent)
    if current_reward <= eps and avg <= eps: return float(max_depth)
    ratio = max(0.5, min(2.0, (avg + eps) / (current_reward + eps)))
    return float(min(max_depth, max(0.0, ell * ratio)))


def allocation(raw, target, control, rng, state=None):
    m, g = len(target), len(raw)
    ds = [depth(x, target) for x in raw]
    if not control['guidance']: return []
    alloc = control['allocation']
    if alloc == 'prefix_rft':
        st = state or {}
        scale = prefix_rft_scale(st.get('step', 0), st.get('max_steps', 600))
        budget = g // 2
        levels = [min(m - 1, int(math.floor(rng.random() * scale * m))) for _ in range(budget)]
        return [j for j in levels if j > 0]
    if alloc == 'g2rpo_a':
        st = state or {}
        ell = st.get('g2rpo_ell', float(m - 1))
        j = max(0, min(m - 1, int(round(ell))))
        if j <= 0: return []
        budget = max(1, min(g - 1, int(round(control['guidance_ratio'] * g))))
        return [j] * budget
    if alloc == 'bread_eas':
        return []  # Handled via subtree Episode Anchor Search in SIDEngine.group.
    if m in ds: return []
    budget = min(9, (9 * (g*m - sum(ds)) + g*m - 1) // (g*m))
    if alloc == 'fixed_budget': budget = control['fixed_budget']
    drops = [sum(d == j for d in ds) / g for j in range(m)]
    if alloc == 'uniform': levels = [rng.randrange(1, m+1) for _ in range(budget)]
    elif alloc == 'first': levels = [1] * budget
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


def advantages(rs, levels, m, active_only=False, stats_mode='full'):
    if stats_mode == 'raw':
        selected = [r for r, j in zip(rs, levels) if j == 0]
    elif active_only or stats_mode == 'active':
        selected = [r for r, j in zip(rs, levels) if j < m]
    else:
        selected = list(rs)
    if not selected: raise ValueError('No active candidates')
    mean = sum(selected)/len(selected)
    # Prospective convention: population std, epsilon 1e-4; shared across all controls.
    std = math.sqrt(sum((r-mean)**2 for r in selected)/len(selected))
    if stats_mode == 'raw':
        # Guard active guided slots against zero or rank-penalty-only variance across tied raw misses.
        full_mean = sum(rs)/len(rs)
        full_std = math.sqrt(sum((r-full_mean)**2 for r in rs)/len(rs))
        std = max(std, full_std)
    return [(r-mean)/(std+1e-4) for r in rs]


def level_advantages(group, target, forced, prefix=True, rank_weight=0.3):
    """Per-level prefix-conditional zero-mean advantages of shape (G, M).

    Guarantees at every depth l:
      1) sum_{i: forced[i] <= l} A[i][l] == 0 (no single-sided negative bias from masked prefixes).
      2) A[i][l] <= 0 whenever group[i][:l+1] != target[:l+1] (zero positive credit on wrong leaves/suffixes).
      3) Forced tokens (l < forced[i]) receive 0.0.
    """
    g, m = len(group), len(target)
    if not prefix and all(j == 0 for j in forced):
        rs = rewards(group, target, False)
        a = advantages(rs, forced, m, False, 'full')
        return [[v] * m for v in a]
    out = [[0.0] * m for _ in range(g)]
    for l in range(m):
        sibs = [i for i in range(g) if forced[i] <= l and group[i][:l] == target[:l]]
        if len(sibs) < 2:
            continue
        hits = [group[i] == target for i in sibs]
        matches = [group[i][l] == target[l] for i in sibs] if prefix else hits
        any_pos = any(matches)
        if not any_pos:
            continue
        den = sum(1.0 / math.log2(k + 2) for k in range(len(sibs)))
        rs = []
        for k in range(len(sibs)):
            base = float(matches[k]) + (float(hits[k]) if (prefix and l < m - 1) else 0.0)
            pen = -(rank_weight / (den * math.log2(k + 2))) if not matches[k] else 0.0
            rs.append(base + pen)
        mean = sum(rs) / len(rs)
        std = math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs))
        if std <= 1e-12:
            continue
        for i, r in zip(sibs, rs):
            out[i][l] = (r - mean) / (std + 1e-4)
    return out


def metrics(predictions, target):
    if len(predictions) != len(set(predictions)): raise ValueError('Duplicate evaluation items')
    rank = predictions.index(target)+1 if target in predictions else math.inf
    return {'hr5': float(rank <= 5), 'ndcg5': 1/math.log2(rank+1) if rank <= 5 else 0.,
            'hr10': float(rank <= 10)}


def level_metrics(predictions, target, ks=(5, 10, 20)):
    """Exact prefix match recall through each SID level l=0..M-1 among top-k full predictions."""
    if len(predictions) != len(set(predictions)): raise ValueError('Duplicate evaluation items')
    m = len(target)
    out = {}
    for k in ks:
        top = predictions[:k]
        for l in range(m):
            prefix = target[:l+1]
            out[f'lv{l}_recall@{k}'] = float(any(p[:l+1] == prefix for p in top))
    return out


def _bucket_stats(records):
    if not records: return {'n': 0, 'hr5': None, 'ndcg5': None, 'hr10': None}
    n = len(records)
    return {'n': n, **{k: sum(r[k] for r in records) / n for k in ('hr5', 'ndcg5', 'hr10')}}


def stratified_summary(records):
    """Break down evaluation scores by history length, train popularity, collision, and root fanout."""
    groups = {
        'history_length': {},
        'train_popularity': {},
        'sid_collision': {},
        'root_branching': {},
    }
    for r in records:
        h = r['history_len']
        hk = 'short_le5' if h <= 5 else ('medium_6_10' if h <= 10 else 'long_gt10')
        groups['history_length'].setdefault(hk, []).append(r)
        pop = r['target_train_count']
        pk = 'unseen_0' if pop == 0 else ('tail_1_5' if pop <= 5 else 'head_gt5')
        groups['train_popularity'].setdefault(pk, []).append(r)
        ck = 'unambiguous' if r['unambiguous_target'] else 'colliding'
        groups['sid_collision'].setdefault(ck, []).append(r)
        bk = r['root_branch_bucket']
        groups['root_branching'].setdefault(bk, []).append(r)
    return {dim: {k: _bucket_stats(v) for k, v in sorted(buckets.items())} for dim, buckets in groups.items()}


def controls():
    out = {}
    for g in (False,True):
        for p in (False,True):
            for a in (False,True):
                name = f'g{int(g)}p{int(p)}a{int(a)}'
                out[name] = dict(guidance=g,prefix=p,anchor=0.1 if a else 0.,allocation='adaptive',
                                 terminal='keep',active_only=False,stats_mode='full',group_size=16,
                                 objective='grpo')
    for name, changes in {
        'uniform_depth': {'allocation':'uniform'},
        'first_depth': {'allocation':'first'},
        'fixed_budget': {'allocation':'fixed_budget','fixed_budget':None},
        'drop_terminal': {'terminal':'drop'},
        'reallocate_terminal': {'terminal':'reallocate'},
        'active_only': {'active_only':True,'stats_mode':'active'},
        'raw_stats': {'stats_mode':'raw'},
        'grpo_g25': {'guidance':False,'prefix':False,'anchor':0.,'group_size':25},
        'sft_continue': {'guidance':False,'prefix':False,'anchor':1.0,'objective':'sft'},
        'opsd_sid': {'guidance':False,'prefix':False,'anchor':0.,'objective':'opsd'},
        # Declared SID adaptations of prior guided/off-policy RL papers (see UNCONFIRMED.md):
        'luffy_sid': {'guidance':False,'prefix':False,'anchor':0.,'objective':'luffy','off_policy_gamma':0.1},
        'prefix_rft_sid': {'guidance':True,'prefix':False,'anchor':0.,'allocation':'prefix_rft'},
        'bread_sid': {'guidance':True,'prefix':False,'anchor':0.,'allocation':'bread_eas'},
        'g2rpo_a_sid': {'guidance':True,'prefix':False,'anchor':0.,'allocation':'g2rpo_a',
                        'guidance_ratio':0.5,'history_window':2},
    }.items(): out[name] = {**out['g1p1a1'], **changes}
    # Declared v2 stabilized controls: exact valid-support reverse KL, per-level prefix-conditional
    # credit assignment, SFT-aligned instruction prompt, paper sum-reduced SFT anchor, frozen-SFT OPSD teacher.
    v2_base = dict(guidance=True,prefix=True,anchor=0.1,allocation='adaptive',
                   terminal='reallocate',active_only=False,stats_mode='full',group_size=16,
                   objective='grpo',kl_mode='exact',credit_mode='level_sibling',
                   prompt_mode='unified',anchor_reduction='sum',rollout_mode='stochastic',
                   opsd_teacher='current')
    for name, changes in {
        'v2_g0p0a0': {'guidance':False,'prefix':False,'anchor':0.,'credit_mode':'sequence'},
        'v2_g0p0a1': {'guidance':False,'prefix':False,'anchor':0.1,'credit_mode':'sequence'},
        'v2_g0p1a0': {'guidance':False,'prefix':True,'anchor':0.},
        'v2_g0p1a1': {'guidance':False,'prefix':True,'anchor':0.1},
        'v2_g1p0a1': {'guidance':True,'prefix':False,'anchor':0.1},
        'v2_g1p1a0': {'guidance':True,'prefix':True,'anchor':0.},
        'v2_g1p1a1': {},
        'v2_g0p0a0_beam': {'guidance':False,'prefix':False,'anchor':0.,'credit_mode':'sequence','rollout_mode':'beam'},
        'v2_g0p0a1_beam': {'guidance':False,'prefix':False,'anchor':0.1,'credit_mode':'sequence','rollout_mode':'beam'},
        'v2_g1p1a1_beam': {'rollout_mode':'beam'},
        'v2_opsd_sid': {'guidance':False,'prefix':False,'anchor':0.,'objective':'opsd',
                        'credit_mode':'sequence','opsd_teacher':'frozen_sft'},
        'v2_luffy_sid': {'guidance':False,'prefix':False,'anchor':0.,'objective':'luffy',
                         'off_policy_gamma':0.1,'credit_mode':'sequence'},
        'v2_prefix_rft_sid': {'guidance':True,'prefix':False,'anchor':0.,'allocation':'prefix_rft'},
        'v2_bread_sid': {'guidance':True,'prefix':False,'anchor':0.,'allocation':'bread_eas'},
        'v2_g2rpo_a_sid': {'guidance':True,'prefix':False,'anchor':0.,'allocation':'g2rpo_a',
                           'guidance_ratio':0.5,'history_window':2},
        'v2_sft_continue': {'guidance':False,'prefix':False,'anchor':1.0,'objective':'sft',
                            'credit_mode':'sequence','anchor_reduction':'mean'},
    }.items(): out[name] = {**v2_base, **changes}
    return out


OPTIMIZER_STATE_NAMES = ('optimizer.pt', 'optimizer.bin', 'scheduler.pt', 'scaler.pt', 'rng_state.pth')


def strip_optimizer_state(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    removed = []
    for p in list(ckpt_dir.iterdir()):
        if p.is_file() and (
            p.name in OPTIMIZER_STATE_NAMES
            or (p.name.startswith('rng_state_') and p.name.endswith('.pth'))
            or (p.name.startswith('optimizer') and p.suffix in ('.pt', '.bin'))
        ):
            p.unlink(); removed.append(p.name)
    return removed


def prune_checkpoints(run_dir, retain_steps=(), keep_latest_state=True):
    """Bound disk usage while keeping full optimizer/RNG state on the newest checkpoint."""
    import shutil
    run_dir = Path(run_dir)
    retain = set(retain_steps)
    ckpts = sorted(
        [p for p in run_dir.glob('checkpoint-*') if p.is_dir() and p.name.split('-')[-1].isdigit()],
        key=lambda p: int(p.name.split('-')[-1]),
    )
    latest = ckpts[-1] if (ckpts and keep_latest_state) else None
    for p in ckpts:
        if p == latest: continue
        step = int(p.name.split('-')[-1])
        if step in retain: strip_optimizer_state(p)
        else: shutil.rmtree(p)


def audit_control(name, c):
    expected = controls()[name]
    if name == 'fixed_budget':
        if not isinstance(c.get('fixed_budget'),int) or not 1 <= c['fixed_budget'] <= 9:
            raise ValueError('Fixed budget requires a frozen training-only pilot value in [1,9]')
        expected['fixed_budget'] = c['fixed_budget']
    if c != expected: raise ValueError('Undeclared intervention: '+name)
