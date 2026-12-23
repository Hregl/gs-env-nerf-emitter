"""Fast CPU tests, no need for ML packages, images, model weights or a GPU."""
from pathlib import Path
import sys,unittest,argparse,tempfile
import numpy as np
import audit522 as a
import scale522 as k
import score522 as z
import run522 as runner
from native522 import TRIAL
from audit522 import sc
REPO=Path('.')
class Test(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(92)
        self.n=r.random((2,30,3))*.1
        self.x=r.random((2,30,3))*.3
        self.y=(self.x+self.n)[0]
        self.l={'J':self.x+self.n,'U':self.x*.9+self.n}
        self.b=k.counts(51)
    def test01(self):
        a.equal(a.audit(REPO),a.read(a.HERE/'reference522.json'))
    def test02(self):
        self.assertEqual(len(set(a.FRAMES)),16)
        self.assertFalse(set(a.FRAMES)&(set(a.prev.CAL)|a.prev.TEST))
        self.assertEqual([int(i)//50 for i in a.FRAMES],np.repeat(np.arange(4),4).tolist())
    def test03(self):
        self.assertEqual(self.b.shape,(52,4,4))
        self.assertTrue(np.all(self.b.sum(-1)==4))
        self.assertTrue(np.all(self.b[0]==1))
        np.testing.assert_array_equal(k.counts(51),self.b)
    def test04(self):
        xx=np.array([k.bg_stats(self.l,self.n,self.y)]*16)
        g,_=k.calibrate(xx,self.b,'shell_gray')
        xx[:4,:,:,1]+=.002
        h,_=k.calibrate(xx,self.b,'shell_gray')
        np.testing.assert_allclose(g[:,0],h[:,0],atol=1e-12)
        self.assertGreater(np.max(abs(g[:,1:]-h[:,1:])),.001)
    def test05(self):
        n=self.n[:1].repeat(2,axis=0);x=self.x[:1].repeat(2,axis=0)
        y=(n+x)[0]
        for target in (np.array([.8,.8,.8]),np.array(TRIAL)):
            v=n+x/target
            t=k.bg_stats({'J':v,'U':v},n,y)
            g,ok,raw=k.fit(t,not np.all(target==target[0]))
            self.assertTrue(ok.all());np.testing.assert_allclose(g[0],target)
            self.assertLess(np.max(abs(k.bgloss(t,g))),1e-12)
    def test06(self):
        t=k.bg_stats(self.l,self.n,self.y)
        for h,l in enumerate(k.L):
            gain=np.array(TRIAL)
            diff=k.change(self.l[l],self.n,gain,False)-self.y
            wt=(1+self.y@np.array([.2126,.7152,.0722]))**-2
            self.assertAlmostEqual(k.bgloss(t,gain)[h],float((diff[0]*diff[1]*wt[:,None]).mean()),13)
    def test07(self):
        for whole in [True,False]:
            n={m:self.n*(1.+i/6) for i,m in enumerate('0JU')}
            c={l+m:n[m]+self.l[l]*(1+.2*i) for l in k.L for i,m in enumerate('0JU')}
            t=k.matrix(c,n,self.y,whole)
            g=np.array([TRIAL,TRIAL[::-1]])
            v=k.adj(c,n,g,whole)
            p=sc.terms(v,self.y,'U')
            q,axis=k.moment(t[None,None],g[None,None])
            self.assertAlmostEqual(p['LL'],q[0,0],12)
            self.assertAlmostEqual(axis[0],np.mean(p['proj_L'])/np.mean(p['gt2']),12)
            orig=k.adj(c,n,np.ones((2,3)),whole)
            for l in c:np.testing.assert_array_equal(c[l],orig[l])
    def test08(self):
        x=np.zeros((16,2,3,3))
        g,d=k.calibrate(x,self.b,'shell_rgb')
        self.assertFalse(d['clean'] or d['bg_supported'])
        self.assertTrue((g==1).all())
        x[...,0]=1;x[...,1]=-3;x[...,2]=10
        g,d=k.calibrate(x,self.b,'shell_gray')
        self.assertFalse(d['all_folds_valid']);self.assertTrue((g==2).all())
    def test09(self):
        self.assertEqual(k.closure(self.x,self.x),0.)
        with self.assertRaises(ValueError):k.closure(self.x,self.x[::-1])
        with self.assertRaises(ValueError):k.closure(self.x,self.x[1:])
        with self.assertRaises(ValueError):k.closure(self.x,self.x*np.nan)
    def test10(self):
        m=np.array([k.bg_stats(self.l,self.n,self.y)]*16)
        m[4:7,:,:,1]+=.002
        t=k.groupmean(self.b,m)
        g,_,_=k.fold(t,True)
        for i in range(4):
            rows=np.repeat(np.arange(16),self.b[3].ravel().astype(int))
            rows=rows[rows//4!=i]
            np.testing.assert_allclose(g[3,i],k.fit(m[rows].mean(0),True)[0])
    def test11(self):
        self.assertEqual(len(runner.jobs(True)),2);self.assertEqual(len(runner.jobs(False)),6)
        self.assertEqual(6*len(runner.jobs(False))*len(a.FRAMES),576)
    def test12(self):
        b={k.PRIMARY:dict(clean=True,bg_supported=True)}
        f={k.PRIMARY:{g:dict(pooled=dict(passes=True),seeds_positive=True) for g in k.L}}
        self.assertTrue(k.decision(b,f)['mechanism_supported'])
        f[k.PRIMARY]['U']['seeds_positive']=False
        self.assertFalse(k.decision(b,f)['mechanism_supported'])
        b[k.PRIMARY]['clean']=False
        self.assertEqual(k.decision(b,f)['branch'],'unstable_background_fit')
        for k0 in ['model_selected','full_training_allowed','quality_claim']:self.assertFalse(k.decision(b,f)[k0])
    def test13(self):
        r=self.l['J'];E=np.broadcast_to(self.y,r.shape)
        a0=sc.terms({l+m:E*(1+(.1 if m=='U' else 0)-(.08 if l=='U' else 0)) for m in '0JU' for l in 'JU'},self.y,'J')
        q=a.project([a0])
        self.assertAlmostEqual(q['gray_fraction'],1)
        self.assertAlmostEqual(q['extra_pp'],0.)
    def test14(self):
        with self.assertRaises(ValueError):k.bg_stats(self.l,self.n[:1],self.y)
        with self.assertRaises(ValueError):k.bg_stats(self.l,self.n,self.y*np.nan)
    def test15(self):
        # Fit input reader is denied access to foreground arrays, including y and im_0.
        from unittest.mock import patch
        b=self.y.astype("f4");ix=np.arange(len(b))
        r={"bg_y":b,"bg_pix":ix,"bg":self.x}
        rec={"frames":{"0005":{"hash":"abc","pair":{"bg_gt":a.sig(b),"bg":a.sig(ix)}}}}
        class ReadOnly:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __getitem__(self,n):
                if n not in r:raise AssertionError(n)
                return r[n]
        with patch.object(z,"read",return_value=rec),patch.object(z,"sha",return_value="abc"),patch.object(np,"load",return_value=ReadOnly()):
            arr=z.inputs(REPO,REPO,REPO,123,"U","0005",True)
            self.assertEqual(len(arr),3)
            self.assertEqual(set(arr[0]),set(r))
            with self.assertRaises(AssertionError):z.inputs(REPO,REPO,REPO,123,"U","0005",False)
    def test16(self):
        t=np.asarray([k.bg_stats(self.l,self.n,self.y) for _ in range(16)])
        g1,_=k.calibrate(t,self.b,'shell_gray')
        g2,_=k.calibrate(t[:,::-1],self.b,'shell_gray')
        np.testing.assert_allclose(g1,g2[:,:,::-1])
    def test17(self):
        x=np.zeros((16,3,4,4))
        x[...,0,0]=x[...,3,3]=1
        r=k.transfer(x,self.b,np.ones((len(self.b),4,2,3)))
        self.assertFalse(r['passes']);self.assertEqual(r['axis_drop_ci'],None)
    def test18(self):
        # Lightweight synthetic, independent J and U records on all 96 geometry/camera pairs.
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td);old=repo/'in';work=repo/'out'
            rows={}
            rng=np.random.default_rng(32)
            for s in a.SEEDS:
                for g in k.L:
                    key=f'{s}_{g}'
                    rows[key]=[]
                    recs=[dict(frames={}) for _ in range(3)]
                    for f in a.FRAMES:
                        y=(rng.random((18,3))*.35+.10).astype('f4')
                        m={'J':1.,'U':1.08,'0':1. if g=='J' else 1.08}
                        cells={};bg={}
                        meta=dict(y=y,bg_y=y[:8],pix=np.arange(18),bg_pix=np.arange(8))
                        for j,(d,w,l,factor) in enumerate([(a.OLD,old,'J',1.1),(a.OLD,old,'U',.9),(a.OUT,work,'U',0.)]):
                            p=w/'jobs'/(key+'_'+l)/(f+'.npz');p.parent.mkdir(exist_ok=True,parents=True)
                            def img(v):return np.stack([v,v]).astype('f4')
                            data={**meta,'bg':img((.2+.8*factor)*y[:8])}
                            for mm,u in m.items():
                                data['im_'+mm]=img(u*(.2+.8*factor)*y)
                                if j<2:cells[l+mm]=data['im_'+mm].astype(float)
                            if j<2:bg[l]=sc.metrics(data['bg'].astype(float),y[:8].astype(float))
                            np.savez(p,**data)
                            pair={n:a.sig(data[name]) for n,name in zip(['gt','bg_gt','pix','bg'],meta)}
                            recs[j]['frames'][f]=dict(hash=a.sha(p),pair=pair)
                        v=sc.terms(cells,y.astype(float),g);v['background']=bg;rows[key].append(v)
                    for r,(d,l) in zip(recs,[(a.OLD,'J'),(a.OLD,'U'),(a.OUT,'U')]):
                        a.save(repo/d/'jobs'/(key+'_'+l+'.json'),r)
            a.save(repo/a.OLD/'scores521.json',dict(camera_rows=rows))
            a.save(repo/a.OUT/'plan522.json',dict(frames=a.FRAMES))
            h=a.sha(repo/a.OUT/'plan522.json')
            # Use fewer bootstrap draws only in this synthetic unit test.
            n=k.counts
            try:
                k.counts=lambda:n(51)
                r=z.analyze(repo,work,old,h)
                self.assertTrue(r['decision']['mechanism_supported'])
                a.equal(z.thin(repo),r['decision'])
                import report522
                self.assertIn('shared_shell_scale_supported',report522.table(repo))
                r2=z.analyze(repo,work,old,h,True)
                a.equal(r2,r)
            finally:k.counts=n
    def test19(self):
        # A purely common dimming can pass absolute reduction while doing nothing vs tied gains.
        t=np.zeros((16,2,3,3));t[...,0]=1;t[...,1]=.36;t[...,2]=.2
        g,r,h=k.calibrate(t,self.b,k.PRIMARY,True)
        self.assertGreater(r["relative_drop"],.50)
        self.assertAlmostEqual(r["drop_vs_tied"],0.)
        self.assertFalse(r["bg_supported"])
        np.testing.assert_allclose(g,h)
        v=np.array([1.,-1.,2.,2.])
        m=np.broadcast_to(np.outer(v,v),(16,3,4,4))
        f=k.transfer(m,self.b,g,h)
        self.assertGreater(f["LL_drop"],.5)
        self.assertFalse(f["passes"])
    def test20(self):
        # Sensitive to cancellation of two opposite draw errors, and zero information safeguards.
        u=self.l["U"];v=2*self.n-u
        v[0]=u[0]
        t=k.bg_stats({"U":v,"J":u},self.n,self.y)
        d,ok,_=k.fit(t,False)
        self.assertFalse(ok[1].any())
        self.assertTrue((d[1]==1).all())
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--repo',type=Path,default=Path('.'))
    args=pa.parse_args();REPO=args.repo.resolve()
    unittest.main(argv=[sys.argv[0]])
