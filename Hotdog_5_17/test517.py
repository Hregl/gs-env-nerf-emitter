"""Small synthetic CPU tests only. Run audit517.py for real 5.16R arithmetic."""
import unittest,tempfile
from pathlib import Path
import numpy as np
import audit517 as a
import surface517 as v
import score517 as sc
import run517 as run

def sphere(n=32,r=.24):
    z,y,x=np.mgrid[0:n,0:n,0:n].astype('f4')
    p=(np.stack([x,y,z],-1)+.5)/n
    return np.linalg.norm(p-.5,axis=-1)-r,p
def cube(g=1,m=2,interaction=0):
    def val(x):
        return np.ones((3,3,20,4))*np.array([30+x,.9+.001*x,.05-.001*x,.02-.001*x])
    return {'UU':val(0),'UR':val(m),'RU':val(g),'RR':val(g+m+interaction)}
def result(c,coverage=True,replay=True):
    return sc.analyze(c,c['UU'],c['RR'],coverage,replay)['interpretation']
class Checks(unittest.TestCase):
    def test_interpolation_xyz(self):
        sdf,p=sphere()
        points=np.array([[.4,.7,.45],[.1,.2,.6]],'f4')
        np.testing.assert_allclose(v.sample(p,points),points,atol=1e-6)
    def test_transfer(self):
        f,av=sphere()
        g,bv=sphere(36,.245)
        own,cross,valid,m=v.prepare(f,g,av,bv*.25,10000)
        self.assertGreater(m['grid_fraction'],.98)
        np.testing.assert_array_equal(own[valid==0],av[valid==0])
        np.testing.assert_array_equal(cross[valid==0],av[valid==0])
        self.assertLess(cross[valid>0].mean(),.15)
    def test_identity(self):
        f,a=sphere()
        own,cross,mask,meta=v.prepare(f,f,a,a)
        np.testing.assert_array_equal(own,cross)
        self.assertGreater(mask.sum(),1)
    def test_unmatched(self):
        f,a=sphere()
        with self.assertRaises(ValueError):
            v.prepare(f,np.ones_like(f),a,a)
    def test_paths(self):
        j=list(sc.jobs())
        self.assertEqual(len(set(j)),48)
        self.assertEqual(sum(c=='R0' for _,c,_ in j),3)
        self.assertEqual(sum(c in sc.CELLS for _,c,_ in j)*20,720)
    def test_closure(self):
        c=cube(.2,1,.4)
        d=sc.decompose(c)
        np.testing.assert_allclose(d['material'][...,0],1.2)
        np.testing.assert_allclose(d['geometry'][...,0],.4)
        np.testing.assert_allclose(d['interaction'][...,0],.4)
    def test_material(self):
        self.assertEqual(result(cube()),'material')
    def test_geometry(self):
        self.assertEqual(result(cube(2,1)),'geometry')
    def test_coupling(self):
        self.assertEqual(result(cube(1,-.1,2)),'coupled')
    def test_no_decision(self):
        c=cube()
        self.assertEqual(result(c,False),'indeterminate')
        self.assertEqual(result(c,True,False),'indeterminate')
        self.assertEqual(result(cube(1,1)),'mixed_or_uncertain')
    def test_identity_drift(self):
        c=cube()
        self.assertEqual(sc.analyze(c,c['UU']+.21,c['RR'],True,True)['interpretation'],'indeterminate')
    def test_lost_frame(self):
        d={'rows':[dict(frame=f,seed=0) for f in a.REL]}
        d['rows'][-1]=d['rows'][0]
        with self.assertRaises(ValueError):
            a.ordered(d,'lythwood')
    def test_write_once(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json'
            a.save(p,{'key':'123'})
            with self.assertRaises(ValueError):
                a.save(p,{'key':'124'})
            with self.assertRaises(ValueError):
                a.bound(p,'1'*64)
if __name__=='__main__':
    unittest.main(verbosity=2)
