"""Constrained short-SID sampling and scoring shared by every control."""
import random
import torch
from .core import allocation, depth, rewards, advantages


class SIDEngine:
    def __init__(self, tokenizer, catalog, max_prompt=512, temperature=1.):
        self.tokenizer=tokenizer; self.catalog=list(catalog); self.max_prompt=max_prompt;self.temperature=temperature
        self.ids={}
        self.next={}
        for path in self.catalog:
            ids=[]
            for token in path:
                encoded=tokenizer.encode(token,add_special_tokens=False)
                if len(encoded)!=1 or tokenizer.convert_ids_to_tokens(encoded[0])!=token:
                    raise ValueError('SFT tokenizer lacks atomic SID token: '+token)
                ids.extend(encoded)
            self.ids[path]=tuple(ids)
            for i in range(len(ids)): self.next.setdefault(tuple(ids[:i]),set()).add(ids[i])
        self.next={k:sorted(v) for k,v in self.next.items()}
        self.reverse={v:k for k,v in self.ids.items()};self.m=len(next(iter(self.ids.values())))
        self.cost={'raw_tokens':0,'guided_tokens':0,'raw_attempts':0,'guided_attempts':0,'duplicate_retries':0,'guided_fallbacks':0}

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

    def group(self,model,prompt,target,control,rng):
        raw=[]; seen=set()
        for x in self.sample(model,prompt,count=16):
            if x not in seen:raw.append(x);seen.add(x)
        retries=0
        while len(raw)<16 and retries<128:
            x=self.sample(model,prompt)[0];retries+=1
            if x not in seen:raw.append(x);seen.add(x)
        self.cost['duplicate_retries']+=retries
        if len(raw)!=16:raise RuntimeError('Cannot draw 16 unique raw SIDs within retry limit; no silent beam fallback')
        levels=allocation(raw,target,control,rng)
        weakest=sorted(range(16),key=lambda i:(depth(raw[i],target),i))[:len(levels)]
        group=list(raw); forced=[0]*16; accepted=[]
        for slot,j in zip(weakest,levels):
            forbidden=set(group);forbidden.remove(group[slot]);candidate=None
            # Full guidance has one possible completion; do not issue 128 identical attempts.
            for attempt in range(1 if j==self.m else 128):
                x=self.sample(model,prompt,target[:j],kind='guided')[0]
                if x not in forbidden:candidate=x;break
                self.cost['duplicate_retries']+=1
            if candidate is None:self.cost['guided_fallbacks']+=1;continue
            group[slot]=candidate;forced[slot]=j;accepted.append(j)
        rs=rewards(group,target,control['prefix']); adv=advantages(rs,forced,self.m,control['active_only'])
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


def surrogate(current, old, reference, advantage, mask, beta=.001, clip=.2):
    ratio=(current-old).exp(); a=advantage[:,None]
    kl=(reference-current).exp()-(reference-current)-1
    token=-torch.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a)+beta*kl
    denom=mask.sum(-1).clamp_min(1)
    loss=((token*mask).sum(-1)/denom).mean()
    return loss, ((kl*mask).sum()/mask.sum().clamp_min(1)), (((ratio-1).abs()>clip)*mask).sum()/mask.sum().clamp_min(1)
