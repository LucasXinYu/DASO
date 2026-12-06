import math,random,tempfile,unittest
from pathlib import Path
from revision.core import *
from revision.data_io import prompt
from revision.workflow import inventory,freeze

class CoreTests(unittest.TestCase):
    def setUp(self):self.target=('a','b','c');self.raw=[('x',str(i),'z') for i in range(16)];self.c=controls()['g1p1a1']
    def test_budget_root(self):self.assertEqual(allocation(self.raw,self.target,self.c,random.Random(1)),[1]*9)
    def test_exact_hit_no_intervention(self):self.assertEqual(allocation([self.target]+self.raw[1:],self.target,self.c,random.Random(1)),[])
    def test_terminal(self):
        raw=[('a','b',str(i)) for i in range(16)]
        self.assertEqual(allocation(raw,self.target,self.c,random.Random(1)),[3]*3)
        self.assertEqual(allocation(raw,self.target,{**self.c,'terminal':'drop'},random.Random(1)),[])
        self.assertEqual(allocation(raw,self.target,{**self.c,'terminal':'reallocate'},random.Random(1)),[2]*3)
    def test_largest_remainder(self):
        for n in range(10):self.assertEqual(sum(largest_remainder([.125,.25,.625],n)),n)
        self.assertEqual(largest_remainder([1,1,1],2),[1,1,0])
    def test_rank_gate(self):
        self.assertEqual(rewards(self.raw,self.target,False),[0.]*16)
        rs=rewards([self.target]+self.raw[1:],self.target,False)
        self.assertEqual(rs[0],1.);self.assertLess(rs[1],rs[-1]);self.assertLess(rs[-1],0)
    def test_active_stats_does_not_change_rewards(self):
        rs=[1.,0.,.5];old=list(rs)
        a=advantages(rs,[3,0,0],3,True);self.assertEqual(rs,old);self.assertAlmostEqual(a[1],-a[2])
    def test_metrics_invariant(self):
        for i in range(12):
            ps=list(range(20));m=metrics(ps,i);self.assertLessEqual(m['ndcg5'],m['hr5']);self.assertLessEqual(m['hr5'],m['hr10'])
        with self.assertRaises(ValueError):metrics([1,1],1)
    def test_interventions(self):
        for n,c in controls().items():
            if n=='fixed_budget':c['fixed_budget']=5
            audit_control(n,c)
            with self.assertRaises(ValueError):audit_control(n,{**c,'anchor':.9})
    def test_inventory(self):
        legacy=inventory(suite='legacy153');self.assertEqual(len(legacy),153)
        self.assertEqual(len({tuple(x.values()) for x in legacy}),len(legacy))
        for name in ('g0p0a0','g0p1a1','g1p1a1'):
            self.assertEqual(sum(x['variant']==name for x in legacy),12)
        p1=inventory(suite='acl_phase1');self.assertEqual(len(p1),26)
        core=inventory(suite='acl_core');self.assertEqual(len(core),162)
        self.assertEqual(len({tuple(x.values()) for x in core}),len(core))
        # Node-1 / Node-2 category sharding partitions acl_core cleanly with zero overlap.
        n1=inventory(suite='acl_core',categories=['Office_Products'])
        n2=inventory(suite='acl_core',categories=['Industrial_and_Scientific'])
        self.assertEqual(len(n1)+len(n2),len(core))
        self.assertEqual(set(map(lambda x:tuple(x.values()),n1))&set(map(lambda x:tuple(x.values()),n2)),set())
        # Every acl_phase1 task is reused unchanged by acl_core.
        self.assertTrue({tuple(x.values()) for x in p1}.issubset({tuple(x.values()) for x in core}))
        e8=inventory(suite='e8',categories=['Beauty'],sizes=['1.5B','7B'],seeds=[11])
        self.assertEqual(len(e8),11+8)
        with self.assertRaises(ValueError):inventory(suite='e8')
    def test_raw_stats_normalization(self):
        rs=[1.,0.,.5,10.];a=advantages(rs,[0,0,0,1],3,stats_mode='raw')
        # Guided slot (10.0) must not shift raw mean (0.5) or symmetry of slots 0 and 1.
        self.assertAlmostEqual(a[0],-a[1]);self.assertAlmostEqual(a[2],0.)
        # Flat raw misses + guided hit must stay bounded instead of exploding by 1/1e-4.
        flat=advantages([0.]*7+[2.0]+[0.]*8,[0]*7+[1]+[0]*8,3,stats_mode='raw')
        self.assertTrue(all(abs(v)<10. for v in flat));self.assertEqual(flat[0],0.);self.assertGreater(flat[7],0.)
        # Tiny rank-penalty variance across raw misses + guided hit must also stay bounded.
        rank_only=advantages([-0.04,-0.03,-0.02,2.0],[0,0,0,1],3,stats_mode='raw')
        self.assertTrue(all(abs(v)<10. for v in rank_only));self.assertGreater(rank_only[3],0.)
    def test_prefix_rft_and_g2rpo_a_allocators(self):
        self.assertAlmostEqual(prefix_rft_scale(0,600),1.0)
        self.assertAlmostEqual(prefix_rft_scale(599,600),0.0)
        pr=controls()['prefix_rft_sid']
        early=allocation(self.raw,self.target,pr,random.Random(7),{'step':0,'max_steps':600})
        late=allocation(self.raw,self.target,pr,random.Random(7),{'step':599,'max_steps':600})
        self.assertTrue(all(1<=j<=2 for j in early) and len(early)<=8)
        self.assertEqual(late,[])
        # G2RPO-A decreases guidance length when reward improves and increases when reward drops.
        self.assertLess(update_g2rpo_ell(2.0,0.4,[0.2,0.2],2),2.0)
        self.assertGreater(update_g2rpo_ell(1.0,0.1,[0.2,0.2],2),1.0)
        self.assertEqual(update_g2rpo_ell(2.0,0.0,[0.0,0.0],2),2.0)
        g2=controls()['g2rpo_a_sid']
        self.assertEqual(allocation(self.raw,self.target,g2,random.Random(1),{'g2rpo_ell':1.6}),[2]*8)
        self.assertEqual(allocation(self.raw,self.target,g2,random.Random(1),{'g2rpo_ell':0.2}),[])
    def test_level_metrics_and_stratified(self):
        target=('a0','b1','c2','d3')  # Also verifies 4-level SIDs (E8).
        preds=[('a0','b1','c9','d0'),('a0','b9','c0','d0'),('x0','y0','z0','w0')]
        lm=level_metrics(preds,target,ks=(5,10,20))
        self.assertEqual(lm['lv0_recall@5'],1.0);self.assertEqual(lm['lv1_recall@5'],1.0)
        self.assertEqual(lm['lv2_recall@5'],0.0);self.assertEqual(lm['lv3_recall@5'],0.0)
        st=stratified_summary([
            {'hr5':1.,'ndcg5':1.,'hr10':1.,'unambiguous_target':True,'history_len':3,'target_train_count':0,'root_branch_bucket':'le_median'},
            {'hr5':0.,'ndcg5':0.,'hr10':1.,'unambiguous_target':False,'history_len':12,'target_train_count':10,'root_branch_bucket':'gt_median'},
        ])
        self.assertEqual(st['history_length']['short_le5']['hr5'],1.0)
        self.assertEqual(st['train_popularity']['unseen_0']['n'],1)
        self.assertEqual(st['sid_collision']['colliding']['hr10'],1.0)
    def test_frozen_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cfg.json';freeze(p,{'x':1});freeze(p,{'x':1})
            with self.assertRaises(ValueError):freeze(p,{'x':2})
    def test_upstream_prompt(self):
        r={'history':[('<a_1>','<b_2>','<c_3>')],'target':('<a_3>','<b_2>','<c_1>')}
        self.assertEqual(prompt(r),'### User Input: \nThe user has interacted with items <a_1><b_2><c_3> in chronological order. Can you predict the next possible item that the user may expect?\n\n### Response:\n')
        self.assertNotIn(''.join(r['target']),prompt(r,evaluation=True))

if __name__=='__main__':unittest.main()
