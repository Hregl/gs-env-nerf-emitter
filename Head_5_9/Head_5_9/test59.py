import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import unittest
import numpy as np
from paths59 import freeze,band_rays,check_rays,check_before,switch
from fit59 import angular,base,fit,predict,block,energy,loss,response,combine
from score59 import analyze
from audit59 import MET

class Round59(unittest.TestCase):
    def test_alias(self):
        # Saving a reference and reading it after *= destroys information at A=0.
        A=np.array([[0.,0.,0.],[2.,1.,2.],[3.,1.,2.]])
        N=np.array([[5.,4.,3.],[1.,1.,1.],[9.,8.,7.]])
        t=np.ones_like(A)
        ref=t
        pre=freeze(t)
        t*=A
        mask=np.array([1,1,0],bool)
        o=switch(A,N,mask)['O']
        res=check_before(pre,pre,A,N,mask,t,o)
        self.assertEqual(res['zeroA_Npositive_live'],1)
        self.assertGreater(res['zero_share'],.5)
        self.assertEqual(np.count_nonzero(ref[0]),0)
        with self.assertRaises(AssertionError):
            check_before(ref,pre,A,N,mask,t,o)

    def test_band(self):
        r=np.random.default_rng(59)
        o=r.normal(0,.05,(2048,3))
        p=r.normal(0,.02,(3,len(o),8,3))+[0,0,1]
        O,P,D,t,ids,b=band_rays(o,p)
        old=np.repeat(np.arange(len(o)),24)
        self.assertEqual((old==ids).sum(),32)
        with self.assertRaises(AssertionError):
            check_rays(o[old],P,D,t)
        np.testing.assert_array_equal(O,o[ids])

    def test_gate(self):
        a=np.array([[0.,0.,0.],[0.,1.,0.],[1.e-12,0.,0.],[0.,0.,0.]])
        n=np.ones_like(a)
        z=switch(a,n,np.array([True,True,True,False]))
        np.testing.assert_array_equal(z['Z'][1:],a[1:])
        np.testing.assert_array_equal(z['L'][1:3],n[1:3])
        with self.assertRaises(ValueError):
            switch(a,n,np.array([1,1,1,0]))

    def test_response(self):
        B=angular([[0,0,1],[1,0,0],[0,1,0]],[1,0,0],[0,1,0])
        np.testing.assert_allclose(B[0],.25)
        self.assertGreater(B[1,0],.4999)
        self.assertGreater(B[2,2],.4999)
        x=response([0,0,1],np.ones((3,3)),[[1,2],[1,-1],[-1,12]],
                   [[.6,.2],[.1,0],[.1,.4]],B,2)
        e=np.arange(1,40).reshape(13,3)
        np.testing.assert_allclose(np.einsum('pic,ic->pc',x,base(e).reshape(-1,3)),
                                   np.array([.7*e[1]+.2*e[2],.4*e[12]]))
        with self.assertRaises(ValueError):
            response([0],[[1]*3],[[13,0]],[[0,0]],B[:1],1)

    def test_joint(self):
        r=np.random.default_rng(259)
        e=r.uniform(.2,1,(13,3))
        q=r.uniform(.2,1,(13,4))
        a=base(e)
        c=a*r.uniform(.5,1.5,a.shape)
        c*=energy(q,a)/energy(q,c)
        x=r.uniform(.01,.08,(800,52,3))
        x[r.random((800,52))>.15]=0
        A=.1+np.einsum('pic,ic->pc',x,a.reshape(-1,3))
        obs=predict(A,x,c,e)
        M=combine([block(A,x,obs,e)],[None],[None])
        m,_=fit(M,e,q)
        self.assertAlmostEqual(loss(M,a,e),1.,places=8)
        self.assertLess(loss(M,m['J'],e),.001)
        self.assertLess(loss(M,m['J'],e),loss(M,m['S'],e))
        for k,v in m.items():
            np.testing.assert_allclose(energy(q,v),energy(q,a),rtol=1.e-7)
        np.testing.assert_allclose(m['D'],base(m['D'][:,0]))
        self.assertEqual(np.linalg.matrix_rank(m['S'][:,:,1]),1)

    def test_shared(self):
        r=np.random.default_rng(359)
        e=r.uniform(.3,1.,(13,3))
        e[::3]=0.
        a=base(e)
        q=r.uniform(.3,1.,(13,4))
        c=(a+.05)*np.array([.6,1.,.7,1.3])[None,:,None]
        c*=energy(q,a)/energy(q,c)
        x=r.random((500,52,3))*.02
        A=.1+np.einsum('pic,ic->pc',x,a.reshape(-1,3))
        obs=predict(A,x,c,e)
        M=block(A,x,obs,e)
        m,_=fit(M,e,q)
        self.assertLess(loss(M,m['S'],e),.003)
        self.assertLess(loss(M,m['S'],e),loss(M,m['D'],e))

    def test_folds(self):
        from train59 import run, CALIB, LIGHT
        from tempfile import TemporaryDirectory
        from pathlib import Path
        y=np.ones((13,3))
        Q=np.ones((32,13,4))
        m=np.zeros((2,32,3,3,53,53))
        a=np.eye(53)
        a[-1,-1]=52.
        a[-1,:52]=-1.
        a[:52,-1]=-1.
        m[:,:,0]=a
        meta=dict(light_sha256=LIGHT,host='gs',seeds=[2001,3001],
            groups=np.repeat([0,90,180,270],8),e0=y,q=Q,blocks=m,
            present=np.tile([True,False,False],(32,1)))
        with TemporaryDirectory() as d:
            p=Path(d)/"test.npz"
            np.savez(p,frames=CALIB,**meta)
            rep,z=run(p)
            self.assertEqual(len(rep['folds']),4)
            np.testing.assert_allclose(z['J'],z['A'],atol=1.e-7)
            np.savez(p,frames=CALIB[:-1]+['0004'],**meta)
            with self.assertRaises(ValueError):
                run(p)

    def test_pairs(self):
        r=np.random.default_rng(459)
        z={k+'256':r.uniform(1,2,(16,2,len(MET))) for k in 'AOZLDSJN'}
        out=analyze(z)
        q=lambda k:out[k]['mean']['psnr']
        self.assertAlmostEqual(q('zero_marginal')+q('lit_marginal'),q('O-A'))

if __name__=='__main__':
    unittest.main(verbosity=2)
