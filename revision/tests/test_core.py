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
        plan=inventory();self.assertEqual(len(plan),153)
        self.assertEqual(len({tuple(x.values()) for x in plan}),len(plan))
        for name in ('g0p0a0','g0p1a1','g1p1a1'):
            self.assertEqual(sum(x['variant']==name for x in plan),12)
    def test_frozen_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cfg.json';freeze(p,{'x':1});freeze(p,{'x':1})
            with self.assertRaises(ValueError):freeze(p,{'x':2})
    def test_upstream_prompt(self):
        r={'history':[('<a_1>','<b_2>','<c_3>')],'target':('<a_3>','<b_2>','<c_1>')}
        self.assertEqual(prompt(r),'### User Input: \nThe user has interacted with items <a_1><b_2><c_3> in chronological order. Can you predict the next possible item that the user may expect?\n\n### Response:\n')
        self.assertNotIn(''.join(r['target']),prompt(r,evaluation=True))

if __name__=='__main__':unittest.main()
