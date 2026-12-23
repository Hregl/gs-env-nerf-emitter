"""CPU-only controls. Tests consume only the 5.23R thin archive and synthetic pixels."""
import argparse
import unittest
import tempfile
from pathlib import Path
import numpy as np
import audit524 as a
import material524 as b
import score524 as s
import run524 as r
REPO=Path('.')
def synthetic():
    rng=np.random.default_rng(234)
    rho=rng.uniform(.1,.99,(10,10,10,3)).astype('f4')
    sdf=np.ones((10,10,10,1),'f4');sdf[2:9,2:9,2:9]=0
    g=b.Grid(rho,sdf)
    beta=b.challenge(g.mass)
    z=g.candidate(beta)[0]
    light=rng.uniform(.5,1,(2,1000,3))
    imgs=np.stack([rho]+[g.column(j) for j in range(b.K)]).reshape(b.K+1,-1,3)[None]*light[:,None]
    pred=z.reshape(1,-1,3)*light
    return g,imgs,pred
def rows():
    y=np.ones((50,3))*.42
    return {'eval'+str(seed):{f:{k:s.frame_stats(np.repeat((y+e)[None],2,axis=0),y)
            for k,e in zip(b.MODES,(.1,.04,.08))} for f in b.VAL} for seed in a.SEEDS}
class Cases(unittest.TestCase):
    def test_archive(self):
        a.equal(a.audit(REPO),a.read(a.HERE/'reference524.json'))
    def test_cameras(self):
        self.assertTrue(set(b.VAL+b.FIT).isdisjoint(a.prev.CAL+a.prev.FRAMES+list(a.prev.TEST)))
        self.assertEqual(len(set(b.VAL+b.FIT)),64)
        for fs in (b.FIT,b.VAL):
            self.assertEqual(list(map(b.group,fs)),list(np.repeat(np.arange(4),8)))
        self.assertEqual(set(b.PILOT),set(b.FIT[::8]))
        self.assertEqual(len(b.JOBS),7)
    def test_draws(self):
        seq=[x+i for phase,ff in [('pilot',b.PILOT),('fit',b.FIT),('eval',b.VAL)]
             for f in ff for x in b.draws(f,phase) for i in range(8)]
        self.assertEqual(len(set(seq)),len(seq))
        with self.assertRaises(ValueError):b.draws('0009','eval')
        with self.assertRaises(ValueError):b.draws(b.VAL[0],'fit')
    def test_pixels(self):
        m=np.arange(8192)%3!=0
        x=b.pixels(b.FIT[3],m)
        np.testing.assert_array_equal(x,b.pixels(b.FIT[3],m))
        self.assertTrue(m[x].all() and len(set(x))==b.SIZE)
        with self.assertRaises(ValueError):b.pixels(b.FIT[3],m[:300])
    def test_grid(self):
        g,_,_=synthetic()
        v=np.sum([g.column(i)-g.rho for i in range(b.K)],axis=0)
        np.testing.assert_allclose(v,g.amp,atol=1e-6)
        for axis in g.axes:np.testing.assert_allclose(axis.sum(1),1)
        np.testing.assert_allclose(g.mass.sum(0),1)
        self.assertEqual(g.band.sum(),343)
    def test_resample(self):
        x=b.band_grid(np.zeros((6,6,6,1)),10)
        self.assertTrue(x.shape==(10,10,10) and x.all())
        with self.assertRaises(ValueError):b.band_grid(np.zeros((2,3,4)),3)
    def test_bounds(self):
        g,_,_=synthetic()
        beta=b.center(np.arange(81).reshape(27,3),g.mass)
        v,q=g.candidate(beta)
        self.assertTrue(v.min()>=0 and v.max()<=1 and q['peak']>0)
        self.assertTrue(abs((v-g.rho)[g.band].mean(0)).max()<1e-7)
        np.testing.assert_array_equal(g.candidate(np.zeros_like(beta))[0],g.rho)
        with self.assertRaises(ValueError):g.candidate(beta*3)
        with self.assertRaises(ValueError):g.candidate(beta+.01)
    def test_closure(self):
        g,x,p=synthetic()
        z=b.closure(p[0],x,p,g.mass)
        self.assertLess(z['max_rel'],1e-5)
        with self.assertRaises(ValueError):b.closure(p[0],x,p[...,::-1],g.mass)
        with self.assertRaises(ValueError):b.closure(p[0],x,x[:,0],g.mass)
    def test_moments(self):
        g,x,p=synthetic()
        y=p.mean(0)
        t=b.moments(y,x)
        v=np.vstack([b.challenge(g.mass),np.ones(3)])
        loss=np.einsum('ic,cij,jc->c',v,t,v)
        z=np.einsum('dkpc,kc->dpc',x[:,1:]-x[:,:1],v[:-1])+x[:,0]-y
        np.testing.assert_allclose(loss,(z[0]*z[1]*(.05+y.clip(0,1))**(-1.2)).mean(0),atol=1e-12)
        np.testing.assert_allclose(t,b.moments(y,x[::-1]),atol=1e-12)
    def test_fit(self):
        g,x,p=synthetic()
        t=b.moments(p.mean(0),np.repeat(x[:1],2,axis=0))
        z=b.fit_all({f:t for f in b.FIT},g.mass)
        self.assertEqual(set(z),{'P','X0','X1','X2','X3'})
        for q in z.values():
            self.assertLess(q['after'],q['before'])
            self.assertTrue(np.abs(q['beta']).max()<=1.)
            self.assertFalse(set(q['fit_frames'])&set(b.VAL))
            g.candidate(q['beta'])
    def test_exclusion(self):
        g,x,p=synthetic()
        t=b.moments(p.mean(0),x);q={f:t for f in b.FIT}
        u=b.solve(q,g.mass,2)
        for f in b.FIT:
            if b.group(f)==2:q[f]=t*100
        self.assertEqual(u,b.solve(q,g.mass,2))
        self.assertEqual(len(u['fit_frames']),24)
        q.pop(b.FIT[0])
        with self.assertRaises(ValueError):b.solve(q,g.mass,2)
    def test_invalid(self):
        g,x,p=synthetic()
        x[0,4,2,0]=np.nan
        with self.assertRaises(ValueError):b.moments(p[0],x)
        with self.assertRaises(ValueError):b.solve({f:np.zeros((3,28,28)) for f in b.FIT},g.mass)
    def test_loss(self):
        g,x,p=synthetic()
        r=s.frame_stats(p,p.mean(0))
        self.assertLess(r['cross'],0.)
        self.assertAlmostEqual(np.mean(r['raw_mse']),r['cross']+r['half_pair_mse'])
    def test_decision(self):
        q=s.score(rows());d=q['decision']
        self.assertTrue(d['worthy_of_later_validation'])
        self.assertFalse(any(d[k] for k in ['full_training_allowed','quality_claim','model_selected','test_access_allowed']))
        p,x=(q['contrasts'][k] for k in ['P-I','X-I'])
        x['psnr']['groups'][0]=-.11
        self.assertEqual(s.classify(p,x)['outcome'],'transfer_failed')
        p['cross']['delta']=0.
        self.assertEqual(s.classify(p,x)['outcome'],'no_supported_material_gain')
    def test_axes(self):
        r=rows()
        r.pop('eval123')
        with self.assertRaises(ValueError):s.score(r)
        x=np.ones((3,32,2))
        x[0]=0;x[1,:,1]=2
        q=s.paired(x,np.arange(32)[None])
        self.assertAlmostEqual(q['delta'],x.mean())
        self.assertEqual(q['positive'],32)
        with self.assertRaises(ValueError):s.paired(x[0],np.arange(32)[None])
    def test_digest(self):
        with tempfile.TemporaryDirectory() as t:
            w=Path(t);(w/'job').mkdir()
            y=np.ones((3,3));pix=np.arange(3)
            f=w/'job'/'q.npz';np.savez(f,y=y,pix=pix)
            z=dict(hash=a.sha(f),sampled=a.sig(y),pix=a.sig(pix),n=3)
            np.testing.assert_array_equal(s.load_arrays(w,'job','q',z)['pix'],pix)
            np.savez(f,y=y+1,pix=pix)
            with self.assertRaises(ValueError):s.load_arrays(w,'job','q',z)
    def test_gate(self):
        with tempfile.TemporaryDirectory() as t:
            repo=Path(t)
            self.assertIsNone(r.gate(repo,repo,'p','pilot'))
            with self.assertRaises(FileNotFoundError):r.gate(repo,repo,'p','eval')
            a.save(repo/a.OUT/'pilot524.json',dict(plan='other',ok=True,probes=4,max_probe=0.))
            with self.assertRaises(ValueError):r.gate(repo,repo,'p','fit')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,default=Path('.'))
    REPO=ap.parse_args().repo.resolve()
    unittest.main(argv=['test524.py'],verbosity=2)
