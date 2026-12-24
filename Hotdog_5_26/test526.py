"""CPU and synthetic tests. No OptiX, checkpoints or real NPZ files needed."""
from pathlib import Path
import unittest,tempfile,argparse,sys
import numpy as np
import audit526 as a
import metrics526 as m
import run526 as r

def fixture(sz=(10,12),seed=61):
    rng=np.random.default_rng(seed)
    y=rng.uniform(.06,1.4,sz+(3,)).astype('f4')
    x=np.maximum(y+rng.normal(0,.055,(2,)+y.shape),0.).astype('f4')
    s=(x*.3).astype('f4')
    f=np.ones(sz,bool);f[sz[0]//2:]=0
    z=dict(gt=y,I=x,S=s,fg=f,bg=~f)
    d={k:m.fingerprint(z[k]) for k in ('gt','fg','bg')}
    d.update(n_fg=int(f.sum()),n_bg=int((~f).sum()))
    prev={}
    for area in ['fg','bg']:
        prev[area]={}
        for name in ['I','S']:
            u=z[name][:,z[area]].astype(float)
            target=y[z[area]].astype(float)
            p=m.pair(u,target);terms=m.terms(u-target)
            prev[area][name]=dict(mae=p['mae'],psnr=p['psnr'],raw_mse=p['linear_mse'],**terms)
    return z,d,prev

class Tests(unittest.TestCase):
    def test_package(self):
        self.assertIn('RUN_5_26.md',r.package())
    def test_history(self):
        summary=a.audit(REPO)
        a.equal(summary,a.read(a.HERE/'reference526.json'))
        self.assertEqual(summary['prior_contrasts'],36)
        self.assertAlmostEqual(summary['predicted_linear']['contrast']['delta'],1.202104606112)
        self.assertFalse(summary['prior0091_in_525'])
        v=summary['paired']['B-I_mae']
        self.assertEqual((v['win'],v['tie'],v['loss'],v['worst']),(11,11,10,'0094'))
    def test_split(self):
        i=a.boot()
        self.assertEqual(i.shape,(20000,32))
        self.assertTrue(((i//8)==np.repeat(np.arange(4),8)).all())
        self.assertEqual(len(set(a.FRAMES)),32)
        self.assertNotIn('0091',a.FRAMES)
    def test_lower_is_better(self):
        v=a.signed(np.r_[-2.,np.zeros(30),.1],True)
        self.assertEqual((v['best'],v['worst']),('0004','0194'))
    def test_exact(self):
        x=np.array([[4.,1.,0.],[2.,3.,2.]])
        v=m.terms(x)
        self.assertAlmostEqual(v['single']-.5*v['half'],np.mean(x.mean(0)**2))
        self.assertAlmostEqual(v['single'],v['cross']+v['half'])
    def test_linear_not_srgb(self):
        x=np.array([0.,2.])
        self.assertGreater(m.srgb(m.average(x)),m.srgb(x).mean())
        self.assertGreater(m.db(.1),m.db(.2))
    def test_same_seed(self):
        x=np.array([[1.,1.],[-1.,-1.]])
        v=m.endpoint_pair(x,x)
        self.assertEqual(v['same'],1.);self.assertEqual(v['opposite'],-1.)
        self.assertEqual(v['dispersion'],0.)
    def test_different_endpoints(self):
        a=np.array([[2.,1.],[2.,1.]])
        b=2*a;v=m.endpoint_pair(a,b)
        self.assertAlmostEqual(v['dispersion'],.25*np.mean((a-b)**2))
        self.assertAlmostEqual(v['common'],np.mean(((a+b)/2)**2))
    def test_split_signed_cov(self):
        s=np.array([1.,0.]);i=.2*s
        p=m.components(i,s)
        self.assertLess(p['near_alloc'],0.)
        self.assertAlmostEqual(p['total'],p['complement_alloc']+p['near_alloc'])
    def test_fingerprint(self):
        z,d,_=fixture();m.valid(z,d,(10,12))
        z['gt'][0,0,0]+=.01
        self.assertRaises(ValueError,m.valid,z,d,(10,12))
    def test_masks(self):
        z,d,_=fixture();z['fg']=z['bg'];d['fg']=d['bg']
        self.assertRaises(ValueError,m.valid,z,d,(10,12))
    def test_nonfinite(self):
        z,d,_=fixture()
        z['I'][1,1,1,0]=np.nan
        self.assertRaises(ValueError,m.valid,z,d,(10,12))
    def test_old_metrics(self):
        x,d,p=fixture()
        m.analyze(x,p)
        p['fg']['I']['psnr'][1]+=.1
        self.assertRaises(ValueError,m.analyze,x,p)
    def test_identity(self):
        z,d,p=fixture()
        stack,rep=r.triplet(z['I'],lambda x:x,True)
        self.assertEqual(rep,0.)
        a0,e=m.analyze(z,p);a1,ed=m.analyze(z,p,stack)
        self.assertTrue(np.array_equal(e,ed))
        self.assertAlmostEqual(a0['fg']['merged']['psnr'],a1['fg']['merged']['psnr'],5)
    def test_order(self):
        z,d,p=fixture()
        stack,_=r.triplet(z['I'],lambda v:v*v,False)
        q,_=m.analyze(z,p,stack)
        self.assertNotAlmostEqual(q['fg']['merged']['psnr'],q['fg']['post']['psnr'],6)
    def test_stateful_rejected(self):
        z,_,_=fixture()
        k=iter(range(4))
        self.assertRaises(ValueError,r.triplet,z['I'],lambda x:x+np.float32(next(k)),True)
    def test_archive_and_tamper(self):
        z,d,_=fixture();f=a.FRAMES[0];t=a.TAGS[0]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            fp=root/t/(f+'.npz');fp.parent.mkdir()
            np.savez(fp,B=z['I'],T=z['I'],**z)
            d['hash']=a.sha(fp);doc={'jobs/'+t+'.json':{'frames':{f:d}}}
            r.read_cache(root,doc,t,f,(10,12))
            self.assertRaises(ValueError,r.read_cache,root,doc,t,'0091',(10,12))
            with fp.open('ab') as sink:sink.write(b'x')
            self.assertRaises(ValueError,r.read_cache,root,doc,t,f,(10,12))
    def test_paired(self):
        d=np.ones((3,32));d[0]=-400.
        u=m.distribution(d,a.boot())
        self.assertEqual(u['delta'],1.)
        self.assertLess(u['all3'],0.)
        d[1:,0]=100.;d[1:,1:]=-.1
        q=m.distribution(d,a.boot())
        self.assertGreater(q['delta'],0.);self.assertLess(q['loo'][0],0.)
    def test_decision(self):
        q=dict(delta=.21,ci=[.01,.23],groups=[.21]*4,seeds=[0,.20,.22],loo=[.15,.25])
        x={'areas':{'fg':{'psnr':{'delta':q},'mae':{'delta':{'delta':-.001}}},'bg':{'psnr':{'delta':q}}}}
        v=m.decision(x,x)
        self.assertTrue(all(v['gates'].values()))
        self.assertFalse(any(v[k] for k in ['full_training_allowed','xml_allowed','test_access_allowed','model_selected','quality_claim']))
        q['delta']=.19
        self.assertEqual(m.decision(x,x)['outcome'],'stop_512_upgrade')
    def test_inventory(self):
        self.assertRaises(ValueError,m.summarize,{}, {},False)
    def test_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.json';a.save(p,dict(key=2))
            self.assertRaises(ValueError,a.save,p,dict(key=3))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'));REPO=ap.parse_args().repo.resolve()
    unittest.main(argv=[sys.argv[0]],verbosity=2)

