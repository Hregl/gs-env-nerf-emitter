import unittest
from pathlib import Path
import numpy as np
from split511 import classify, route, select_N, BITS, LEDGER, yledger, sse_split
from audit511 import stats, index, check_eval, compare_hash
from score511 import effects,decide

def labels():
    i=np.arange(8)<2
    o=np.array([1,0,1,1,1,0,0,0],bool)
    g=np.array([[4605,4606],[2,3],[4605,9],[2,3],[-1,-1],[4607,4608],[2,3],[4609,3]])
    v=g>=0
    k=np.array([1,1,0,0,1,0,1,1],bool)
    return i,o,g,v,k
class Test511(unittest.TestCase):
    def test_partition(self):
        p=classify(*labels())
        for i,k in enumerate(LEDGER):self.assertEqual(np.flatnonzero(p[k]).tolist(),[i])
        self.assertTrue(p['B_with_shell'][2])
        self.assertTrue(p['outside_near_kept'][7])
        self.assertTrue(p['no_hit'][4])
        self.assertFalse(p['B'][5])
    def test_bad(self):
        a=labels();a[2][1,1]=a[2][1,0]
        with self.assertRaises(ValueError):classify(*a)
        a=labels();a[2][2,1]=4618
        with self.assertRaises(ValueError):classify(*a)
        a=labels()
        with self.assertRaises(ValueError):classify(*a[:-1],a[-1].astype(float))
    def test_empty(self):
        p=classify(*[v[:0] for v in labels()])
        for t in BITS:self.assertEqual(select_N(t,p).size,0)
    def test_route(self):
        p=classify(*labels());a=np.zeros((8,3));b=1+a
        for t,ii in {'JB':[2],'JBC':[2,5,6,7],'JR':[3,4],'JRC':[3,4,5,6,7],
                     'JE':[2,3,4],'JC':[5,6,7],'JEC':[2,3,4,5,6,7],'J':[]}.items():
            self.assertEqual(np.flatnonzero(route(t,p,a,b)[:,0]).tolist(),ii)
    def test_pre(self):
        p=classify(*labels());T=np.ones((8,3));a=np.zeros_like(T)
        T[5]=10
        q=yledger(p,T,T*0+2,a)
        self.assertAlmostEqual(q['B']['absY'],2)
        self.assertAlmostEqual(q['C_blocked']['absY'],20)
        self.assertAlmostEqual(q['E']['absY'],6)
    def test_sse(self):
        rng=np.random.default_rng(11)
        a,b,c,g=[rng.normal(size=(8,6,3)) for i in range(4)]
        m=rng.random((8,6))>.5
        for u in (0,.005):
            r=sse_split(a,b,c,b+c-a+u,g,m)
            self.assertAlmostEqual(r['delta'],r['phi_B']+r['phi_R']+r['correction'])
        self.assertIsNone(sse_split(a,b,c,a,g,m&False))
    def test_raw_cancellation(self):
        t=np.ones((2,3));m=np.array([True,True])
        r=sse_split(t,t+1,t-1,t,t,m)
        self.assertEqual(r['cross'],-12)
        self.assertEqual(r['delta'],0)
    def test_effects(self):
        def cube(b,r,c,br=0,bc=0,rc=0):
            return {k:np.ones((16,2,6))*(b*i+r*j+c*l+br*i*j+bc*i*l+rc*j*l) for k,(i,j,l) in BITS.items()}
        a=effects(cube(2,1,4,.4,.8,-.4))
        for k,v in dict(B=2.6,R=1.,IntBR=.4,E=3.6,C=4.2).items():np.testing.assert_allclose(a[k],v)
        d=decide({'H':a},index(511))
        self.assertTrue(d['report_conditionally'])
        self.assertEqual(d['statistical_leader'],'B')
        # Positive B and negative R are not an order reversal.
        d=decide({'H':effects(cube(2,-1,0))},index(511))
        self.assertFalse(d['report_conditionally'])
        self.assertEqual(d['statistical_leader'],'B')
        d=decide({'H':effects(cube(-.1,1,0,.2))},index(511))
        self.assertTrue(d['report_conditionally'])
    def test_stat(self):
        r=stats(np.repeat(np.arange(16)[:,None],2,axis=1),index(511))
        self.assertEqual(r['groups'],[1.5,5.5,9.5,13.5])
        self.assertEqual(r['seeds'],[7.5,7.5])
    def test_negative_inputs(self):
        with self.assertRaises(ValueError):compare_hash(b'tamper','0'*64)
        with self.assertRaises(ValueError):check_eval({},'gs','J')
if __name__=='__main__':unittest.main()
