"""CPU controls and archived evidence. No local data or GPU needed."""
import sys,unittest,tempfile,argparse,types
from pathlib import Path
from unittest.mock import patch
import numpy as np
import audit523 as a
import protocol523 as p
import native523 as n
from native521 import render_seeds
import run523,score523 as s,report523
REPO=Path('.')
def synthetic():
    rng=np.random.default_rng(402)
    y=rng.uniform(.08,.43,(60,3))
    fg=np.arange(60)<30
    v=np.stack([y,y])
    return {k:v*b for k,b in zip(p.MODES,(1.3,.6,.45,.25,1.1,.8))},y,fg,~fg
class T(unittest.TestCase):
    def test01(self):
        a.equal(a.audit(REPO),a.read(a.HERE/'reference523.json'))
    def test02(self):
        x=np.array([[.2,.1,.5],[.4,-.15,.7]])
        f=lambda g:(x[:,2]+2*x[:,1]*g+x[:,0]*g*g).sum()
        g=-x[:,1]/x[:,0]
        self.assertAlmostEqual(a.ceiling(x),1-f(g)/f(0))
        self.assertLessEqual(a.ceiling(x.mean(0)),a.ceiling(x))
    def test03(self):
        with self.assertRaises(ValueError):a.ceiling(np.array([0,1,1]))
        with self.assertRaises(ValueError):a.ceiling(np.array([1,1,-1]))
    def test04(self):
        self.assertTrue(set(p.NEW).isdisjoint(set(a.prev.CAL)|set(a.FRAMES)|a.prev.TEST))
        self.assertEqual(len(set(p.NEW)),32)
        self.assertEqual([int(f)//50 for f in p.NEW],list(np.repeat(range(4),8)))
        self.assertEqual(set(p.OLDREST+p.PILOT),set(a.FRAMES))
        self.assertEqual(sum(len(f)*12+1 for _,f in p.JOBS.values()),1349)
    def test05(self):
        raw=[k+i for f in p.NEW+a.FRAMES for k in p.seeds(f) for i in range(8)]
        self.assertEqual(len(raw),len(set(raw)))
        for f in a.FRAMES:self.assertEqual(p.seeds(f),render_seeds(f))
        with self.assertRaises(ValueError):p.seeds('0009')
    def test06(self):
        c=np.arange(57*12).reshape(57,4,3)
        d=np.ones((57,3))
        v=p.variants(c,d)
        self.assertTrue(np.all(v['D']==1) and not v['S'].any())
        np.testing.assert_allclose(v['M'].mean(1),c.mean(1))
        self.assertTrue(np.all(v['M'][:,0]==v['M'][:,3]))
        with self.assertRaises(ValueError):p.variants(c,-d)
    def test07(self):
        x,y,fg,bg=synthetic()
        self.assertLess(p.check(x,fg,bg),1e-12)
        x['O']*=1.005
        with self.assertRaises(ValueError):p.check(x,fg,bg)
    def test08(self):
        x,y,fg,bg=synthetic()
        with self.assertRaises(ValueError):p.check(x,fg,fg)
        x['M'][1,1,1]=np.nan
        with self.assertRaises(ValueError):p.check(x,fg,bg)
    def test09(self):
        x,y,fg,bg=synthetic()
        y[30]=21;y[31]=5
        r=p.summarize(x,y,fg,bg)
        b=r['regions']['bg']
        for key in b:
            self.assertAlmostEqual(b[key],sum(r['regions'][q][key] for q in ('dark','mid','core')))
        self.assertAlmostEqual(b['phi_C']+b['phi_O'],b['I']-b['S'])
        self.assertEqual(r['regions']['core']['n'],1)
    def test10(self):
        x,y,fg,bg=synthetic()
        x['I'][0]*=.95;x['S'][0]-=.05*1.3*y
        q=p.summarize(x,y,fg,bg)
        e=(x['I'][0]-y)*(x['I'][1]-y)
        self.assertAlmostEqual(q['regions']['fg']['I'],e[fg].mean())
        self.assertAlmostEqual(q['regions']['bg']['I'],(e[bg]/(1+y[bg]@np.array([.2126,.7152,.0722]))[:,None]**2).mean())
    def test11(self):
        idx=s.indices()
        self.assertEqual(idx.shape,(10000,32))
        self.assertTrue(np.all(idx//8==np.repeat(range(4),8)))
        v=np.broadcast_to(np.arange(32)[None,:,None],(3,32,2))
        q=s.diff(v,idx);self.assertEqual(q['positive'],31)
        self.assertEqual(q['delta'],15.5)
    def test12(self):
        v=np.zeros((3,32))
        q=s.reduction(v,v,s.indices(3))
        self.assertIsNone(q['ci']);self.assertFalse(q['valid'])
    def test13(self):
        v=np.ones((3,32,2));idx=s.indices()
        b=s.reduction(v[:,:,0],v[:,:,0]*.1,idx)
        d=s.classify(s.diff(-v,idx),s.diff(v,idx),b,b)
        self.assertEqual(d['outcome'],'direction_beats_mean')
        self.assertTrue(d['tradeoff'])
        self.assertFalse(d['full_training_allowed'] or d['quality_claim'] or d['model_selected'])
        v[0]*=-.01
        self.assertEqual(s.classify(s.diff(-v,idx),s.diff(v,idx),b,b)['outcome'],'no_clear_foreground_effect')
    def test14(self):
        x,y,fg,bg=synthetic()
        with tempfile.TemporaryDirectory() as td:
            fn=Path(td)/'frame.npz'
            np.savez(fn,gt=y,fg=fg,bg=bg,**x)
            a.equal(p.summarize(x,y,fg,bg),p.dense(fn))
    def test15(self):
        def real(self,scene,d):d['rgb']*=2
        box=type('I',(),dict(evaluate_light=real))
        pkg=types.ModuleType('integrators.reparam_split_light');pkg.ReparamSplitLightIntegrator=box
        def select(m,x,y):return np.where(m[:,None] if np.ndim(x)>1 else m,x,y)
        dr=types.SimpleNamespace(sum=np.sum,select=select,
            eq=lambda a,b:np.equal(a,b),neq=lambda a,b:np.not_equal(a,b))
        mi=types.SimpleNamespace(Bool=lambda x:x.astype(bool),UInt32=np.uint32,Color3f=float)
        integ=box();integ._strategy=np.array([4.,1.,4.,3.])
        def data():return dict(valid_ray=np.array([0.,1.,0.,1.]),active_s=np.ones(4),rgb=np.ones((4,3)))
        with patch.dict(sys.modules,{'integrators.reparam_split_light':pkg}):
            out=[]
            for mode in 'CO':
                st=[];d=data()
                with n.split(mi,dr,mode,st):integ.evaluate_light(None,d)
                self.assertIs(box.evaluate_light,real);self.assertEqual(st,[[2,2,0]])
                out.append(d['rgb'])
            self.assertTrue(np.all(out[0]+out[1]==2))
            self.assertTrue(np.all(out[0][[0,2]]==2)); self.assertTrue(np.all(out[0][[1,3]]==0))
            with self.assertRaises(ValueError):
                d=data();d['valid_ray'][0]=1
                with n.split(mi,dr,'C',[]):integ.evaluate_light(None,d)
            self.assertIs(box.evaluate_light,real)
    def test16(self):
        class A:
            def __init__(self,x):self.x=x
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return self.x
        class Q:
            def dir_token(self):return id(self._dir),self.dir_key
            def set_direction(self,t,u,v,width,key=None):
                self._dir=dict(coef=A(t),key=key);self.dir_key=key
        q=Q();q._dir=dict(axes=A(np.arange(6)),width=.15);q.dir_key='j'
        token=q.dir_token()
        with self.assertRaises(ArithmeticError):
            with n.alternate(q,types.SimpleNamespace(direction_key=lambda *x:'k'),np.ones(4)):
                self.assertEqual(q.dir_key,'k')
                raise ArithmeticError()
        self.assertEqual(token,q.dir_token())
    def test17(self):
        q=p.summarize(*synthetic())
        rows={tag:{f:q for f in fs} for tag,(_,fs) in p.JOBS.items()}
        z=s.collect(rows)
        self.assertEqual(z['decision']['outcome'],'mean_beats_direction')
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td);d=repo/a.OUT
            for name,v in [('rows523',rows),('scores523',z),('plan523',{})]:a.save(d/(name+'.json'),v)
            a.save(d/'manifest523.json',dict(assets_after=True,plan=a.sha(d/'plan523.json'),
                files={f.name:a.sha(f) for f in d.glob('*.json')}))
            a.equal(z,s.thin(repo))
            t=report523.make(z,{'summary':{'123_U_U':{'old_pair_share':.4}}},a.read(a.HERE/'reference523.json'))
            self.assertIn('mean_beats_direction',t)
            with (d/'rows523.json').open('ab') as f:f.write(b' ')
            with self.assertRaises(ValueError):s.thin(repo)
    def test18(self):
        for k,v in run523.PIN.items():
            self.assertEqual(a.old.digest((REPO/k).read_bytes().replace(b'\r\n',b'\n')),v)
    def test19(self):
        # Test legacy array provenance and all 16 matched pairs against the original moment routine.
        import scale522
        x,y,fg,bg=synthetic()
        n0=x['C']+x['O']
        u,v=x['I'],x['M']
        gt=y[bg]
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td);P=repo/'521';Q=repo/'522'
            paths={a.old.OLD:P,a.old.OUT:Q}
            for num,(out,w) in enumerate(paths.items(),521):
                a.save(repo/out/('plan%d.json'%num),dict(work=str(w)))
            for seed in a.SEEDS:
                for geo in 'JU':
                    for w,l,v0,d in [(P,'J',u,a.old.OLD),(P,'U',v,a.old.OLD),(Q,'U',n0,a.old.OUT)]:
                        k=f'{seed}_{geo}_{l}'
                        parent=w/'jobs'/k;parent.mkdir(parents=True)
                        rec={}
                        for f in a.FRAMES:
                            fn=parent/(f+'.npz')
                            np.savez(fn,bg=v0[:,bg],bg_y=gt,bg_pix=np.flatnonzero(bg),y=y[fg],pix=np.flatnonzero(fg))
                            rec[f]={'hash':a.sha(fn)}
                        a.save(repo/d/'jobs'/(k+'.json'),dict(frames=rec))
            z=scale522.bg_stats(dict(J=u[:,bg],U=v[:,bg]),n0[:,bg],gt)
            a.save(repo/a.old.OUT/'gains522.json',dict(stats=dict(shell=[z.tolist()]*16)))
            with patch.object(a.old,'PH',None),patch.object(s,'read',side_effect=lambda p,*args:a.read(p)):
                r=s.historical(repo)
            self.assertAlmostEqual(r['summary']['all']['old_pair_share'],.125)
    def test20(self):
        # Full matrix of 112 small synthetic frame archives plus bootstrap and hashes.
        x,y,fg,bg=synthetic()
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td);work=repo/'work'
            for tag,(seed,frames) in p.JOBS.items():
                d=work/tag;d.mkdir(parents=True)
                rec={}
                for f in frames:
                    file=d/(f+'.npz')
                    np.savez(file,gt=y,fg=fg,bg=bg,**x)
                    rec[f]=dict(hash=a.sha(file))
                a.save(repo/a.OUT/'jobs'/(tag+'.json'),dict(frames=rec))
            r=s.pixels(work,repo)
            self.assertEqual(sum(len(v) for v in r.values()),112)
            self.assertEqual(s.collect(r)['decision']['outcome'],'mean_beats_direction')
            with (file).open('ab') as w:w.write(b' ')
            with self.assertRaises(ValueError):s.pixels(work,repo)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,default=Path('.'))
    args=ap.parse_args();REPO=args.repo.resolve()
    unittest.main(argv=[sys.argv[0]])
