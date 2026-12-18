import unittest,tempfile
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from audit512 import TRAIN,need
from response512 import NS,weights,routes,assemble,encode_sh,pick,save_block
from fit512 import solve,row_scale,read_channel
from score512 import measure,OLD,NEW
from regions512 import region_metrics,masks,closure

class Tests(unittest.TestCase):
    def test_hits(self):
        i=np.array([[4605,3],[1,4605],[4608,4612],[1,2],[2,-1],[-1,-1]])
        w=weights(i,i>=0,np.tile([.75,.5],(6,1)),.01)
        np.testing.assert_allclose(w,[[0,.125],[.75,0],[0,0],[.75,.125],[.75,0],[0,0]])
        self.assertEqual(weights(i,i>=0,np.tile([.75,.5],(6,1)),.25)[0,1],0)
        with self.assertRaises(ValueError):weights(i,np.ones_like(i,bool),np.zeros_like(i),.1)
    def test_order(self):
        for i in ([[0,0]],[[1,4618]],[[-1,1]]):
            x=np.array(i)
            with self.assertRaises(ValueError):weights(x,x>=0,np.ones_like(x),.1)
    def test_partition(self):
        i=np.array([[4605,3],[1,4605],[4608,4612],[1,2],[2,-1],[-1,-1]])
        w=weights(i,i>=0,np.tile([.75,.5],(6,1)),.01)
        t=np.ones((6,3));t[1]=0
        r=routes(np.arange(6)==3,np.arange(6)==4,i,w,t)
        np.testing.assert_array_equal(np.where(r['CT'])[0],[0])
        np.testing.assert_array_equal(np.where(r['CZ'])[0],[1,2,5])
        self.assertTrue((r['UC']^r['UO']).all())
    def test_film(self):
        i=np.array([[4605,0],[0,1],[1,-1]])
        w=weights(i,i>=0,np.tile([.5,.25],(3,1)),.1)
        pre=np.array([[1.,2,3],[-1,0,2],[1,1,1]])
        m=assemble(2,[0,0,1],i,w,pre,[63,63,65])
        x=np.zeros(NS);x[:2]=[2,4]
        got=np.stack([a@x for a in m],axis=1)
        np.testing.assert_allclose(got,[(.25*pre[0]+1.5*pre[1])/252,2*pre[2]/260])
        with self.assertRaises(ValueError):assemble(2,[0,0,1],i,w,pre,[63,0,65])
    def test_export(self):
        a=np.zeros((4618,4,3),np.float32);a[0,0]=-3.
        e=np.full((NS,3),.5);e[0]=0.;e[2,0]=1.2
        b=encode_sh(a,e)
        self.assertEqual(np.count_nonzero(a!=b),1)
        self.assertTrue(np.array_equal(a[NS:],b[NS:]))
        e[2]=-1
        with self.assertRaises(ValueError):encode_sh(a,e)
    def test_pick(self):
        fg=np.zeros((512,512),bool);fg[120:380,160:330]=1
        pix,g=pick('0002',fg)
        self.assertEqual(len(np.unique(pix)),len(pix))
        self.assertTrue(np.array_equal(pick('0002',fg)[0],pix))
        np.testing.assert_array_equal(fg.ravel()[pix],g>=2)
        with self.assertRaises(ValueError): pick('0004',fg)
    def test_linear(self):
        a=sp.csr_matrix(np.tile(np.array([[1.,0,0],[0,1.,0]]),(12,1)))
        e=np.array([.2,.2,.3]);j=a@e
        g=np.tile(np.arange(4),6);f=np.repeat(np.arange(3),8)
        y=a@np.array([.1,.3,.3])
        su,v=solve(a,j,y,e,g,f,'SU')
        sl,u=solve(a,j,y,e,g,f,'SL')
        self.assertLess(v['cost_after'],u['cost_after'])
        self.assertAlmostEqual(su[2],.3)
        np.testing.assert_allclose(su[:2],[.1,.3],atol=.001)
        np.testing.assert_allclose(sl/e,u['gain'])
    def test_strata(self):
        a=sp.csr_matrix(np.ones((8,1)))
        g=np.tile(np.arange(4),2);f=np.repeat([0,1],4)
        e=np.array([.1]);j=a@e;y=np.where(g<2,.01,.7)
        b=solve(a,j,y,e,g,f,'SB')[0]
        u=solve(a,j,y,e,g,f,'SU')[0]
        t=solve(a,j,y,e,g,f,'SF')[0]
        self.assertTrue(0<=b[0]<u[0]<t[0]<=.300000001)
        self.assertAlmostEqual(float(np.sum(row_scale(g,f,'SU')**2)),1)
    def test_blocks(self):
        fg=np.zeros((512,512),bool);fg[128:256,128:256]=1
        x=np.zeros((512,512,3),np.float32)
        with tempfile.TemporaryDirectory() as td:
            for f in TRAIN:
                n=len(pick(f,fg)[0]);a=sp.csr_matrix((n,NS),dtype=float)
                for s in (2001,3001):save_block(td,f,s,fg,x,x,[a]*3)
            A,j,_,g,k=read_channel(Path(td),0)
            self.assertTrue(A.shape==(len(j),NS) and len(np.unique(k))==32 and set(g)==set(range(4)))
    def test_reg(self):
        fg=np.ones((1,3),bool)
        m=masks(fg,np.array([[1,2,0]]),np.array([[0,1,2]]))
        x=np.ones((1,3,3))
        stats=region_metrics(x,x*.5,m)
        self.assertEqual(stats['mixed_fg']['pixels'],1)
        self.assertEqual(stats['pure_obj_fg']['linear_mse'],.25)
        self.assertEqual(closure(x,x*4,x*2,x*3,fg)['base_rel'],0.)
    def test_factors(self):
        rng=np.random.default_rng(513)
        z={k:rng.normal(size=(16,2,6)) for k in OLD+NEW}
        d=measure(z)
        np.testing.assert_allclose(d['reach_CT']+d['reach_CZ'],z['JC']-z['J'])
        np.testing.assert_allclose(d['shared_UC']+d['shared_UO'],z['SU']-z['J'])
if __name__=='__main__':unittest.main(verbosity=2)
