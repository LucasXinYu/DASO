import random,unittest
try:
 import torch
 from transformers import Qwen2Config,Qwen2ForCausalLM
 from revision.modeling import SIDEngine,surrogate,luffy_surrogate,exact_token_kl,logps_from_dist
 HAS_TORCH=True
except ImportError:HAS_TORCH=False

class Tokenizer:
    eos_token_id=0;pad_token_id=0
    def __init__(self):self.mapping={f'<{level}_{i}>':1+j*4+i for j,level in enumerate('abc') for i in range(4)}
    def encode(self,s,add_special_tokens=False):return [self.mapping[s]] if s in self.mapping else [14,15]
    def convert_ids_to_tokens(self,i):return next(k for k,v in self.mapping.items() if v==i)

@unittest.skipUnless(HAS_TORCH,'Install revision requirements for tensor checks')
class TorchTests(unittest.TestCase):
    def test_forced_and_terminal_gradients(self):
        x=torch.tensor([[.1,.2,.3],[.2,.3,.4]],requires_grad=True)
        mask=torch.tensor([[0.,0.,1.],[0.,0.,0.]])
        loss,_,_=surrogate(x,x.detach(),x.detach(),torch.tensor([1.,2.]),mask)
        loss.backward();self.assertEqual(x.grad[0,0],0);self.assertEqual(x.grad[0,1],0)
        self.assertNotEqual(x.grad[0,2],0);self.assertEqual(float(x.grad[1].abs().sum()),0.)
    def test_clipping(self):
        x=torch.tensor([[1.]],requires_grad=True);loss,_,_=surrogate(x,torch.zeros_like(x),x.detach(),torch.tensor([1.]),torch.ones_like(x),beta=0.)
        loss.backward();self.assertEqual(float(x.grad),0.)
    def test_tiny_model_full_group(self):
        from revision.core import controls
        import itertools
        torch.set_num_threads(1);torch.manual_seed(42)
        tok=Tokenizer();cat=list(itertools.product(*[[f'<{level}_{i}>' for i in range(4)] for level in 'abc']))
        e=SIDEngine(tok,cat)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=20,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64,eos_token_id=0,pad_token_id=0))
        raw,group,forced,rs,advs,planned=e.group(model,'prompt',cat[0],controls()['g1p1a1'],random.Random(42))
        self.assertEqual(len(set(group)),16)
        lp=e.logps(model,'prompt',group);self.assertEqual(tuple(lp.shape),(16,3));self.assertTrue(torch.isfinite(lp).all())
        mask=torch.tensor([[float(j>=n) for j in range(3)] for n in forced])
        loss,_,_=surrogate(lp,lp.detach(),lp.detach(),torch.tensor(advs),mask)
        loss.backward();self.assertTrue(any(p.grad is not None for p in model.parameters()))
        ranked=e.beam(model,'prompt',50);self.assertEqual(len(ranked),50)
        self.assertEqual(e.sample(model,'prompt',cat[0],kind='guided'),[cat[0]])
        for v in ('luffy_sid','prefix_rft_sid','bread_sid','g2rpo_a_sid','raw_stats','grpo_g25'):
            raw,grp,frc,rs,adv,pln=e.group(model,'prompt',cat[0],controls()[v],random.Random(42),
                                           state={'step':0,'max_steps':600,'g2rpo_ell':2.0})
            self.assertEqual(len(set(grp)),controls()[v]['group_size'])
            self.assertEqual(len(adv),controls()[v]['group_size'])
    def test_luffy_policy_shaping_gradient(self):
        # f(p)=p/(p+gamma) with gamma=0.1 upweights low-prob tokens relative to near-certain tokens.
        lp=torch.tensor([[-3.0,-0.05],[-1.0,-1.0]],requires_grad=True)
        loss,_,_=luffy_surrogate(lp,lp.detach(),lp.detach(),torch.tensor([1.0,-1.0]),
                                 torch.tensor([True,False]),beta=0.0,gamma=0.1)
        loss.backward()
        self.assertLess(float(lp.grad[0,0]),0.0)  # Increases log-prob on positive-advantage off-policy token.
        self.assertGreater(abs(float(lp.grad[0,0])),abs(float(lp.grad[0,1])))  # Stronger on low-prob token.
    def test_sample_unique_peaked_policy(self):
        from revision.core import controls
        import itertools
        torch.set_num_threads(1);torch.manual_seed(7)
        tok=Tokenizer();cat=list(itertools.product(*[[f'<{level}_{i}>' for i in range(4)] for level in 'abc']))
        e=SIDEngine(tok,cat)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=20,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64,eos_token_id=0,pad_token_id=0))
        # Collapse logits strongly onto a single SID at every step so naive rejection sampling fails.
        peak_ids=set(e.ids[cat[-1]])
        def peak(mod,inp,out):
            out=out.clone()
            for tid in peak_ids: out[...,tid]+=50.0
            return out
        hook=model.lm_head.register_forward_hook(peak)
        try:
            for v in ('g0p0a0','g1p1a1','bread_sid','grpo_g25'):
                raw,grp,frc,rs,adv,pln=e.group(model,'prompt',cat[0],controls()[v],random.Random(7))
                g=controls()[v]['group_size']
                self.assertEqual(len(set(raw)),g);self.assertEqual(len(set(grp)),g)
        finally: hook.remove()
        self.assertGreater(e.cost['masked_unique_draws'],0)
    def test_v2_exact_kl_and_2d_surrogate(self):
        # Extreme log-prob shift (50 nats) must remain finite with exact KL and clamped fallback k3.
        cur_logits=torch.tensor([50.0,0.0,0.0],requires_grad=True)
        ref_logits=torch.tensor([0.0,50.0,0.0])
        clp=cur_logits.log_softmax(-1); rlp=ref_logits.log_softmax(-1)
        ekl=exact_token_kl([[(clp,1)]],[[(rlp,1)]])
        self.assertTrue(torch.isfinite(ekl).all()); self.assertGreater(float(ekl),0.0)
        self.assertLess(float(ekl),60.0)
        ekl.backward(); self.assertTrue(torch.isfinite(cur_logits.grad).all())
        # Zero KL when distributions match.
        eq=exact_token_kl([[(rlp,0)]],[[(rlp,0)]])
        self.assertAlmostEqual(float(eq),0.0,places=6)
        # 2D surrogate weights active tokens uniformly across mixed depths (preserves zero-mean balance).
        x=torch.tensor([[-1.,-1.,-1.],[-1.,-1.,-1.]],requires_grad=True)
        mask=torch.tensor([[0.,0.,1.],[1.,1.,1.]])
        adv=torch.tensor([[0.,0.,1.],[0.,0.,-1.]])
        loss,_,_=surrogate(x,x.detach(),x.detach(),adv,mask,beta=0.)
        loss.backward()
        self.assertAlmostEqual(float(x.grad[0,2]),-float(x.grad[1,2]),places=6)
        self.assertEqual(float(x.grad[0,0]),0.0); self.assertEqual(float(x.grad[1,0]),0.0)
    def test_v2_tiny_model_variants(self):
        from revision.core import controls
        import itertools
        torch.set_num_threads(1); torch.manual_seed(11)
        tok=Tokenizer(); cat=list(itertools.product(*[[f'<{level}_{i}>' for i in range(4)] for level in 'abc']))
        e=SIDEngine(tok,cat)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=20,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64,eos_token_id=0,pad_token_id=0))
        for v in ('v2_g0p0a1','v2_g0p1a1','v2_g1p1a1','v2_g1p1a1_beam','v2_opsd_sid','v2_luffy_sid','v2_prefix_rft_sid','v2_bread_sid','v2_g2rpo_a_sid'):
            raw,grp,frc,rs,adv,pln=e.group(model,'prompt',cat[0],controls()[v],random.Random(11),
                                           state={'step':0,'max_steps':600,'g2rpo_ell':2.0})
            self.assertEqual(len(set(grp)),16)
            if controls()[v]['credit_mode']=='level_sibling':
                self.assertEqual(len(adv),16); self.assertEqual(len(adv[0]),3)
                for l in range(3):
                    self.assertAlmostEqual(sum(adv[i][l] for i in range(16) if frc[i]<=l),0.0,places=5)
            d=e.distribution(model,'prompt',grp)
            lp=logps_from_dist(d); self.assertEqual(tuple(lp.shape),(16,3))

if __name__=='__main__':unittest.main()
