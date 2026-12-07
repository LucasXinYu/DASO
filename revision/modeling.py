"""Constrained short-SID sampling and scoring shared by every control."""
import random
import torch
from .core import allocation, depth, rewards, advantages, level_advantages


class SIDEngine:
    def __init__(self, tokenizer, catalog, max_prompt=512, temperature=1.):
        self.tokenizer=tokenizer; self.catalog=list(catalog); self.max_prompt=max_prompt;self.temperature=temperature
        self.ids={}
        self.next={}
        self.subtree_counts={}
        for path in self.catalog:
            ids=[]
            for token in path:
                encoded=tokenizer.encode(token,add_special_tokens=False)
                if len(encoded)!=1 or tokenizer.convert_ids_to_tokens(encoded[0])!=token:
                    raise ValueError('SFT tokenizer lacks atomic SID token: '+token)
                ids.extend(encoded)
            tids=tuple(ids)
            self.ids[path]=tids
            for i in range(len(ids)):
                pre=tids[:i]
                self.next.setdefault(pre,set()).add(ids[i])
                self.subtree_counts[pre]=self.subtree_counts.get(pre,0)+1
            self.subtree_counts[tids]=1
        self.next={k:sorted(v) for k,v in self.next.items()}
        self.reverse={v:k for k,v in self.ids.items()};self.m=len(next(iter(self.ids.values())))
        self.cost={'raw_tokens':0,'guided_tokens':0,'raw_attempts':0,'guided_attempts':0,'duplicate_retries':0,'masked_unique_draws':0,'guided_fallbacks':0}
        self.last_off_policy=[]

    def encode(self,prompt):
        return self.tokenizer.encode(prompt,add_special_tokens=False)[-self.max_prompt:]

    @torch.no_grad()
    def sample(self,model,prompt,prefix=(),kind='raw',count=1):
        p=self.encode(prompt);pre=tuple(self.ids_prefix(prefix)); remaining=self.m-len(pre)
        self.cost[kind+'_attempts']+=count
        if not remaining: return [tuple(prefix)]*count
        ids=torch.tensor([p+list(pre)]*count,device=next(model.parameters()).device)
        start=len(p)
        def allowed(batch,x): return self.next[tuple(x[start:].tolist())]
        was_training=model.training;model.eval()
        try:
            gen=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=remaining,
                do_sample=True,temperature=self.temperature,top_k=0,top_p=1.,num_beams=1,
                prefix_allowed_tokens_fn=allowed,pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=None,forced_eos_token_id=None,use_cache=True)
        finally: model.train(was_training)
        self.cost[kind+'_tokens']+=count*remaining
        return [self.reverse[tuple(x[start:].tolist())] for x in gen]

    def ids_prefix(self,prefix):
        return [self.tokenizer.encode(t,add_special_tokens=False)[0] for t in prefix]

    @torch.no_grad()
    def sample_unique(self,model,prompt,prefix=(),kind='raw',count=1,exclude=()):
        """Exact stochastic sampling without replacement via fast batch draw + trie-masked completion."""
        pre=tuple(self.ids_prefix(prefix)); pre_len=len(pre); remaining=self.m-pre_len
        used=set(); used_counts={}
        def mark(path):
            used.add(path); tids=self.ids[path]
            for i in range(pre_len,self.m+1):
                k=tids[:i]; used_counts[k]=used_counts.get(k,0)+1
        for x in exclude:
            tids=self.ids.get(x)
            if tids is not None and tids[:pre_len]==pre and x not in used: mark(x)
        total_under=self.subtree_counts.get(pre,0)
        avail=total_under-used_counts.get(pre,0)
        want=min(count,avail)
        if want<=0: return []
        if remaining==0:
            self.cost[kind+'_attempts']+=1
            return [tuple(prefix)]
        out=[]
        if not used and want>1:
            for x in self.sample(model,prompt,prefix,kind=kind,count=want):
                if x not in used:
                    out.append(x); mark(x)
                    if len(out)==want: return out
        if len(out)<want:
            p=self.encode(prompt); start=len(p)
            ids=torch.tensor([p+list(pre)],device=next(model.parameters()).device)
            attn=torch.ones_like(ids)
            def allowed(batch,x):
                cur=tuple(x[start:].tolist())
                return [t for t in self.next[cur] if self.subtree_counts[cur+(t,)]>used_counts.get(cur+(t,),0)]
            was_training=model.training; model.eval()
            try:
                while len(out)<want:
                    self.cost[kind+'_attempts']+=1
                    self.cost['masked_unique_draws']+=1
                    if not used or want>1: self.cost['duplicate_retries']+=1
                    gen=model.generate(input_ids=ids,attention_mask=attn,max_new_tokens=remaining,
                        do_sample=True,temperature=self.temperature,top_k=0,top_p=1.,num_beams=1,
                        prefix_allowed_tokens_fn=allowed,pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=None,forced_eos_token_id=None,use_cache=True)
                    self.cost[kind+'_tokens']+=remaining
                    cand=self.reverse[tuple(gen[0,start:].tolist())]
                    if cand in used: raise RuntimeError('Trie-masked sampler returned duplicate SID')
                    out.append(cand); mark(cand)
            finally: model.train(was_training)
        return out

    def _bread_group(self,model,prompt,raw,target):
        g,m=len(raw),self.m
        if target in raw or m<=1: return list(raw),[0]*g,[]
        lo,hi=1,m-1; best_mixed=None; best_hit=None; deepest=None
        while lo<=hi:
            j=(lo+hi)//2
            pre_ids=tuple(self.ids_prefix(target[:j]))
            cap=min(g,self.subtree_counts.get(pre_ids,0))
            branched=self.sample_unique(model,prompt,target[:j],kind='guided',count=cap) if cap>0 else []
            seen=set(branched)
            fill=[x for x in raw if x not in seen][:g-len(branched)]
            cand=branched+fill; cforced=[j]*len(branched)+[0]*len(fill); cplan=[j]*len(branched)
            entry=(j,cand,cforced,cplan)
            if deepest is None or j>deepest[0]: deepest=entry
            hits=sum(x==target for x in branched)
            if 0<hits<len(branched): best_mixed=entry; hi=j-1
            elif branched and hits==len(branched): best_hit=entry; hi=j-1
            else: lo=j+1
        chosen=best_mixed or best_hit or deepest
        return (chosen[1],chosen[2],chosen[3]) if chosen else (list(raw),[0]*g,[])

    def group(self,model,prompt,target,control,rng,state=None):
        g=control.get('group_size',16)
        if control.get('rollout_mode','stochastic')=='beam':
            raw=self.beam(model,prompt,count=g)
            self.cost['raw_attempts']+=len(raw); self.cost['raw_tokens']+=len(raw)*self.m
            if len(raw)<g:
                raw=raw+self.sample_unique(model,prompt,kind='raw',count=g-len(raw),exclude=raw)
        else:
            raw=self.sample_unique(model,prompt,kind='raw',count=g)
        if len(raw)!=g:raise RuntimeError(f'Catalog contains fewer than {g} unique valid SIDs ({len(raw)})')
        self.last_off_policy=[False]*g
        stats_mode=control.get('stats_mode','active' if control['active_only'] else 'full')
        credit_mode=control.get('credit_mode','sequence')
        def compute_adv(grp,frc,rs):
            if credit_mode=='level_sibling':
                return level_advantages(grp,target,frc,prefix=control['prefix'])
            return advantages(rs,frc,self.m,control['active_only'],stats_mode)
        if control['objective']=='luffy':
            group=list(raw); forced=[0]*g; levels=[]
            if target not in group:
                slot=min(range(g),key=lambda i:(depth(group[i],target),i))
                group[slot]=target; self.last_off_policy[slot]=True; levels=[self.m]
            rs=rewards(group,target,False); adv=advantages(rs,forced,self.m,False,'full')
            return raw,group,forced,rs,adv,levels
        if control['guidance'] and control['allocation']=='bread_eas':
            group,forced,levels=self._bread_group(model,prompt,raw,target)
            rs=rewards(group,target,control['prefix']); adv=compute_adv(group,forced,rs)
            return raw,group,forced,rs,adv,levels
        levels=allocation(raw,target,control,rng,state=state)
        weakest=sorted(range(g),key=lambda i:(depth(raw[i],target),i))[:len(levels)]
        group=list(raw); forced=[0]*g; accepted=[]
        for slot,j in zip(weakest,levels):
            forbidden=set(group);forbidden.remove(group[slot])
            drawn=self.sample_unique(model,prompt,target[:j],kind='guided',count=1,exclude=forbidden)
            if not drawn:self.cost['guided_fallbacks']+=1;continue
            group[slot]=drawn[0];forced[slot]=j;accepted.append(j)
        rs=rewards(group,target,control['prefix']); adv=compute_adv(group,forced,rs)
        return raw,group,forced,rs,adv,levels

    def distribution(self,model,prompt,paths):
        """Log-probabilities normalized over the identical valid next-token support."""
        p=self.encode(prompt); seq=[self.ids[x] for x in paths]
        ids=torch.tensor([p+list(x) for x in seq],device=next(model.parameters()).device)
        logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=self.m+1).logits[:,:-1].float()/self.temperature
        result=[]
        for b,path in enumerate(seq):
            row=[]
            for j in range(self.m):
                support=self.next[path[:j]]
                lp=logits[b,j,support].log_softmax(-1)
                row.append((lp,support.index(path[j])))
            result.append(row)
        return result

    def logps(self,model,prompt,paths):
        return torch.stack([torch.stack([lp[i] for lp,i in row]) for row in self.distribution(model,prompt,paths)])

    @torch.no_grad()
    def beam(self,model,prompt,count=50):
        p=self.encode(prompt);ids=torch.tensor([p],device=next(model.parameters()).device)
        def allowed(batch,x):
            prefix=tuple(x[len(p):].tolist())
            return self.next.get(prefix,[self.tokenizer.eos_token_id])
        was_training=model.training;model.eval()
        try:
            gen=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=self.m,
                num_beams=count,num_return_sequences=count,do_sample=False,length_penalty=0.,
                prefix_allowed_tokens_fn=allowed,pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=None,forced_eos_token_id=None,use_cache=True)
        finally:model.train(was_training)
        out=[]
        for x in gen:
            key=tuple(x[len(p):].tolist())
            if key not in self.reverse: raise ValueError('Invalid beam output')
            path=self.reverse[key]
            if path not in out:out.append(path)
        return out


def logps_from_dist(dist):
    return torch.stack([torch.stack([lp[i] for lp,i in row]) for row in dist])


def exact_token_kl(cur_dist, ref_dist):
    """Exact reverse KL D_KL(pi_cur || pi_ref) over valid next-token trie support (non-negative, zero-variance)."""
    return torch.stack([
        torch.stack([(clp.exp()*(clp-rlp.detach())).sum().clamp_min(0.0) for (clp,_),(rlp,_) in zip(cr,rr)])
        for cr,rr in zip(cur_dist,ref_dist)
    ])


def _safe_k3_kl(reference, current, max_log_ratio=10.0):
    diff=(reference-current).clamp(-max_log_ratio,max_log_ratio)
    return diff.exp()-diff-1


def surrogate(current, old, reference, advantage, mask, beta=.001, clip=.2, exact_kl=None):
    ratio=(current-old).exp(); a=advantage if advantage.ndim==2 else advantage[:,None]
    kl=exact_kl if exact_kl is not None else _safe_k3_kl(reference,current)
    token=-torch.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a)+beta*kl
    if advantage.ndim==2:
        # Uniform per-active-token weighting preserves exact zero-mean sibling balance across mixed depths.
        loss=(token*mask).sum()/mask.sum().clamp_min(1)
    else:
        denom=mask.sum(-1).clamp_min(1)
        loss=((token*mask).sum(-1)/denom).mean()
    return loss, ((kl*mask).sum()/mask.sum().clamp_min(1)), (((ratio-1).abs()>clip)*mask).sum()/mask.sum().clamp_min(1)


def luffy_surrogate(current, old, reference, advantage, off_policy, beta=.001, clip=.2, gamma=.1, exact_kl=None):
    """Mixed-policy GRPO with LUFFY policy shaping f(p)=p/(p+gamma) on off-policy traces (arXiv:2504.14945)."""
    on=(~off_policy).float()[:,None]; off=off_policy.float()[:,None]
    ratio=(current-old).exp(); a=advantage[:,None]
    kl=exact_kl if exact_kl is not None else _safe_k3_kl(reference,current)
    on_tok=-torch.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a)+beta*kl
    p=current.exp(); shaped=p/(p+gamma)
    off_tok=-shaped*a
    loss=(on*on_tok+off*off_tok).mean()
    on_count=on.expand_as(current).sum().clamp_min(1)
    return loss, (kl*on).sum()/on_count, (((ratio-1).abs()>clip)*on).sum()/on_count
