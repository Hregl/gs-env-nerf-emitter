"""CPU tests. No renderer, checkpoint or image access."""
import argparse,sys,unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import audit525 as a
import groups525 as g
import native525 as n
import score525 as sc
import run525

def fixture():
    rng=np.random.default_rng(525)
    out={}
    for f in g.FIT:
        s=rng.uniform(.02,.12,(2,24,3))
        u=rng.uniform(.0001,.052,(2,8,24,3))
        def make(z):return s+np.einsum('dgpc,g->dpc',u,z)
        b=np.stack([make(z) for z in g.modes('fit').values()],1)
        out[f]=((make(g.TRIAL).mean(0)).astype('f4'),b.astype('f4'))
    return out

def image():
    rng=np.random.default_rng(25)
    s=rng.uniform(.01,.13,(2,6,7,3))
    i=s+.25
    fg=np.zeros((6,7),bool);fg[:3]=1
    return dict(gt=i.mean(0)-.06,I=i,T=s+.9*(i-s),S=s,B=i-.06,fg=fg,bg=~fg)

class Suite(unittest.TestCase):
    def test_package(self):
        self.assertIn('run525.py',run525.package())
    def test_audit(self):
        x=a.audit(REPO)
        a.equal(x,a.read(a.HERE/'reference525.json'))
        self.assertEqual([x['at_bound'],x['entries'],x['P_bound'],x['P_entries']],[35,1215,8,243])
        p=x['contrasts']['P-I']['cross']
        self.assertTrue(p['neg']==9 and p['max_loo_remove']=='0091' and p['mean']<0<p['loo'][1])
    def test_geometry(self):
        d,x=a.geom(REPO)
        self.assertEqual(d['size'],[4,7,2,11,4,12,5,12])
        self.assertTrue(np.allclose(np.linalg.norm(x,axis=1),np.array(d['depth'])[d['groups']]))
    def test_split(self):
        z=g.FIT+g.VAL
        self.assertEqual(len(set(z)),68);self.assertTrue(set(z)<=set(a.prev.TRAIN))
        self.assertFalse(set(z)&set(a.prev.CAL+a.prev.FRAMES+a.m24.FIT+a.m24.VAL+g.PILOT))
        for p,c in [(g.FIT,9),(g.VAL,8)]:
            self.assertEqual([int(f)//50 for f in p],list(np.repeat(np.arange(4),c)))
    def test_draws(self):
        seeds=[];count=0
        for tag,(s,phase,fs) in g.JOBS.items():
            batches=dict(fit=2,pilot=1,eval=4)[phase]
            count+=(2*len(fs)*(4 if phase=='eval' else 11)+1)*batches+(16 if phase=='pilot' else 0)
            if phase=='eval' and s!=123:continue
            for f in fs:
                for v in g.bases(f,phase):
                    seeds.extend(range(v,v+8))
                if phase=='pilot':seeds.extend(range(n.history_seeds(f)[0],n.history_seeds(f)[0]+8))
        self.assertEqual(len(seeds),len(set(seeds)));self.assertEqual(count,4775)
        self.assertRaises(ValueError,g.bases,g.VAL[0],'fit')
    def test_subsample(self):
        mask=np.arange(512**2).reshape(512,512)%2==0
        fn=g.FIT[0];p=g.pixels(fn,mask)
        self.assertEqual(len(set(p)),4096);self.assertTrue(mask.ravel()[p].all())
        self.assertTrue(np.array_equal(g.pixels(fn,mask),p))
        self.assertRaises(ValueError,g.pixels,g.VAL[0],mask)
    def test_basis(self):
        x=np.arange(57*12,dtype=float).reshape(57,4,3);before=x.copy()
        d,_=a.geom(REPO)
        gains=g.modes('fit')
        groups=d['groups']
        self.assertTrue(np.array_equal(g.regroup(x,groups,gains['I']),x))
        self.assertTrue(np.array_equal(sum(g.regroup(x,groups,r) for r in np.eye(8)),x))
        r=g.regroup(x,groups,g.TRIAL)
        for j,v in enumerate(groups):np.testing.assert_array_equal(r[j],x[j]*g.TRIAL[v])
        np.testing.assert_array_equal(before,x)
        self.assertRaises(ValueError,g.regroup,x,[0]*57,g.TRIAL)
        self.assertRaises(ValueError,g.regroup,x,groups,-g.TRIAL)
    def test_basis_corruption(self):
        y,b=fixture()[g.FIT[0]]
        self.assertLess(g.check_fit(y,b)[2]['rel'],1e-5)
        self.assertRaises(ValueError,g.check_fit,y,b[:,1:])
        b[:,[4,5]]=b[:,[5,4]]
        self.assertRaises(ValueError,g.check_fit,y,b)
    def test_restore_on_error(self):
        class Array:
            def __init__(self,x):self.x=x
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return self.x
        class Q:
            def dir_token(self):return self.dir_key
            def set_direction(self,t,u,v,width,key):
                self.dir_key=key
                self._dir=dict(coef=Array(t),width=width,key=key,axes=Array(np.r_[u,v]))
        q=Q()
        x=np.ones((57,4,3));q.set_direction(x,np.eye(3)[0],np.eye(3)[1],.15,a.sig(x))
        old=q._dir
        api=SimpleNamespace(direction_key=lambda t,*args:a.sig(t))
        with self.assertRaises(RuntimeError):
            with n.alternate(q,api,2*x):
                self.assertEqual(q.dir_key,a.sig(2*x))
                raise RuntimeError('synthetic interruption')
        self.assertTrue(q._dir is old and q.dir_key==a.sig(x))
    def test_empty_response(self):
        d=fixture()
        for y,b in d.values():b[:]=b[:,1:2]
        self.assertRaises(ValueError,g.data,d)
    def test_no_eval_fit(self):
        d=fixture();d[g.VAL[0]]=d.pop(g.FIT[0])
        self.assertRaises(ValueError,g.solve,d)
    def test_gradient(self):
        args=g.data(fixture())[:3];t=np.linspace(.93,1.08,8)
        val,grad=g.obj(t,*args)
        fd=[(g.obj(t+d,*args)[0]-g.obj(t-d,*args)[0])/2e-6 for d in np.eye(8)*1e-6]
        np.testing.assert_allclose(fd,grad,rtol=2e-6,atol=1e-7)
    def test_transport(self):
        r=g.solve(fixture())
        self.assertLess(abs(r['mass_mismatch']),1e-8)
        self.assertLess(r['objective']['B'],r['objective']['T']-.01)
        self.assertTrue(np.ptp(r['B'])>.1 and r['effective_rank']==8)
        self.assertEqual(set(g.modes('eval',r)),set(g.EVAL_NAMES))
    def test_lock_rejection(self):
        a=dict(T=[1.]*8,B=[1.]*8,q=[.125]*8)
        g.modes('eval',a)
        for bad in [dict(B=[.8]*8),dict(q=[.2]*8),dict(T=g.TRIAL),dict(B=[0.,2.]+[1.]*6)]:
            self.assertRaises(ValueError,g.modes,'eval',{**a,**bad})
    def test_eval_rejection(self):
        d=image()
        u=sc.frame(d,.9);self.assertLess(u['closure'],1e-10)
        d['T'][0,0]+=1.
        self.assertRaises(ValueError,sc.frame,d,.9)
    def test_decomposition(self):
        u=sc.frame(image(),.9)
        for k in g.EVAL_NAMES:
            for mask in ['fg','bg']:
                x=u[mask][k]
                self.assertAlmostEqual(x['cross']+x['half'],np.mean(x['raw_mse']),12)
    def test_pairing(self):
        d=np.ones((3,32,2));d[0]=-999
        ix=np.tile(np.arange(32),(100,1))
        v=sc.paired(d,ix)
        self.assertEqual(v['delta'],1.);self.assertLess(v['all3'],0)
        self.assertEqual(v['groups'],[1.]*4);self.assertEqual(v['loo'],[1.]*2)
        d[1:]=-.01;d[1:,0]=9
        v=sc.paired(d,ix)
        self.assertGreater(v['delta'],0);self.assertLess(v['loo'][0],0)
    def test_score(self):
        r=sc.frame(image(),.9);r['seconds']=dict.fromkeys(g.EVAL_NAMES,2.)
        data={'eval'+str(s):dict.fromkeys(g.VAL,r) for s in a.SEEDS}
        t=sc.score(data)
        self.assertAlmostEqual(t['mass']['T_over_I'][1],.9,12)
        self.assertEqual(t['decision']['outcome'],'stop_group_gain')
        self.assertFalse(t['decision']['gates']['transport'])
        del data['eval123'][g.VAL[0]]
        self.assertRaises(ValueError,sc.score,data)
    def test_exact_control(self):
        r=g.solve(fixture())
        t=r['T'][0]
        self.assertLess(abs(np.dot(r['q'],r['B'])-t),1e-8)
        self.assertTrue(.5<=min(r['B'])<=max(r['B'])<=1.5)
        self.assertRaises(ValueError,g.modes,'fit',r)
        self.assertRaises(ValueError,g.modes,'pilot',r)
    def test_decisions(self):
        def d(v):
            return dict(delta=v,ci=[.01,.9],seeds=[-.1,.12,.33],draws=[.1,.3],loo=[.12,.15],groups=[.1]*4)
        f={'B-I':dict(psnr=d(.3),mae=d(-.001)),'B-T':dict(psnr=d(.15),mae=d(-.001))}
        def run():return sc.decide(dict(fg=f,bg=f),dict(B_over_T=[1]*3),dict(B_over_I=[1]*3))
        r=run()
        self.assertTrue(all(r['gates'].values()))
        self.assertFalse(any(r[k] for k in ('full_training_allowed','quality_claim','model_selected','test_access_allowed')))
        f['B-T']['psnr']['delta']=.09
        self.assertEqual(run()['outcome'],'stop_group_gain')
        f['B-I']['psnr']['loo'][0]=0.
        self.assertFalse(run()['gates']['foreground'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'));REPO=p.parse_args().repo.resolve()
    unittest.main(argv=[sys.argv[0]],verbosity=2)

