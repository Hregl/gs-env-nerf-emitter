"""Synthetic tests of §5.7 diagnostic calculations. No GPU renderer required."""
import unittest
import numpy as np
import cross57 as c


class Test57(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(57)
        self.T=self.rng.random((13,9,3))
        self.x=self.rng.random(13)
        self.y=self.rng.random(9)

    def test_marginal_weights_and_tiles(self):
        a=c.factors(self.T,self.x,self.y)
        chunks=[(slice(i,i+5),slice(j,j+4),self.T[i:i+5,j:j+4]) for i in range(0,13,5) for j in range(0,9,4)]
        b=c.reduce_table(chunks,self.x,self.y)
        for k in a:
            np.testing.assert_allclose(a[k],b[k])
        np.testing.assert_allclose(a['mean'],np.einsum('x,y,xyc->c',self.x/self.x.sum(),self.y/self.y.sum(),self.T))
        with self.assertRaises(ValueError):c.reduce_table(chunks[:-1],self.x,self.y)
        with self.assertRaises(ValueError):c.reduce_table(chunks+chunks[:1],self.x,self.y)

    def test_separable_and_interaction(self):
        t=self.T[:,0,None,:]*self.T[None,0,:,:]
        m=c.factors(t,self.x,self.y)
        np.testing.assert_allclose(m['pos'][:,None]*m['ang'][None]*m['mean'],t)
        z=np.ones((2,2,3))
        z[0,0]=z[1,1]=2
        z[1,0]=z[0,1]=0
        f=c.factors(z)
        np.testing.assert_allclose(f['pos'],1.)
        np.testing.assert_allclose(f['ang'],1.)
        self.assertGreater(np.std(z),0.)

    def test_calibration_and_masks(self):
        A,N=self.T[:,0],self.T[:,1]
        fields=c.crossed_fields(*[self.T[:,i] for i in range(4)])
        g=c.calibration(A,N,fields,self.x)
        for k,v in fields.items():
            np.testing.assert_allclose(self.x@(v*g[k]),self.x@N)
        act,obj,ins,sup=[np.ones(13,bool) for _ in range(4)]
        act[0]=False
        obj[1]=False
        ins[2]=False
        sup[3]=False
        for tag in ['A','M','O','W','K',*fields]:
            a=c.select_rows(tag,A,N,fields,g,act,obj,ins,sup)
            np.testing.assert_array_equal(a[0],0)
            np.testing.assert_array_equal(a[2],A[2])
            np.testing.assert_array_equal(a[1],N[1] if tag=='M' else A[1])
            np.testing.assert_array_equal(a[3],N[3] if tag in ('M','O') else A[3])

    def test_cross_geometry(self):
        x=self.rng.random((20,3))
        d=self.rng.normal(size=(8,3))
        d/=np.linalg.norm(d,axis=1)[:,None]
        t=self.rng.random(8)
        o,v=c.cross_rays(x,d,t)
        np.testing.assert_allclose(o+v*t[None,:,None],np.broadcast_to(x[:,None,:],o.shape),atol=1e-14)
        self.assertTrue((np.linalg.norm(c.disk_centers(),axis=1)<1.).all())

    def test_closure(self):
        s={k:self.rng.normal(size=(16,2,5)) for k in 'A K AA NA AN NN W O M'.split()}
        v=c.contrasts(s)
        np.testing.assert_allclose(v['position']+v['direction'],s['NN']-s['AA'])
        np.testing.assert_allclose(v['position_minus_direction'],s['NA']-s['AN'])

    def test_two_seed_and_ids(self):
        out=c.two_seed(np.array([4.,1.]),np.array([2.,3.]),np.array([3.,2.]))
        self.assertEqual(out['cross_residual'],-1.)
        self.assertEqual(out['variance'],2.)
        a=dict(first_id=[4615,4607],second_id=[4608,4611],first_e=[0,1],second_e=[2,3])
        self.assertEqual(c.row_hits(a,1),dict(ids=[4607,4611],e=[1.,3.]))


if __name__=='__main__':
    unittest.main()
