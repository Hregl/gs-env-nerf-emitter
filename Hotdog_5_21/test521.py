"""CPU checks using the pinned archive, analytic controls and a full synthetic job grid."""
import unittest,argparse,sys,copy,tempfile
from pathlib import Path
import numpy as np
from audit521 import OUT,TEST,TRAIN,CAL,FRAMES,SEEDS,TOKEN,audit,read,save,sha
from native521 import render_seeds
from run521 import HERE,sources
from score521 import GEO,MATS,pick,terms,summarize,combine,decide,score
def example(g='J',kind='global'):
    y=np.full((16,3),.45)
    L=y*.2
    if kind=='local':L[::2]*=-1
    M=L*(-.95 if kind!='same' else .95)
    I=np.zeros_like(y)
    if kind=='trap':M=-L;I=np.full_like(y,.24)
    q={}
    for l in GEO:
        for m in MATS:
            p=.5 if l=='U' else -.5
            h=.5 if (g if m=='0' else m)=='U' else -.5
            b=y+p*L+h*M+p*h*I+.005
            if kind=='trap':b+=.15
            q[l+m]=np.stack([b,b])
    return y,q
def dummy(kind='global'):
    d={}
    for g in GEO:
        y,z=example(g,kind)
        u=summarize([terms(z,y,g)]*16)
        d[g]=dict(pooled=u,seeds={str(s):u for s in SEEDS},coverage_mean=.99,coverage_min=.98,lookup_max=0.)
    return d
class Checks(unittest.TestCase):
    def test_archive(self):
        a=audit(ROOT)
        self.assertEqual(a,read(HERE/'reference521.json'))
        self.assertEqual((a['jobs'],a['limits'],a['monitored_calls']),(18,132,0))
    def test_code(self):
        self.assertIn('experiments/hotdog_light516r.py',sources(ROOT)['source'])
    def test_split(self):
        self.assertEqual(len(set(FRAMES)),16)
        self.assertTrue(set(FRAMES)<=set(TRAIN)-set(CAL)-TEST)
        self.assertEqual([sum(int(i)//50==k for i in FRAMES) for k in range(4)],[4]*4)
    def test_offsets(self):
        b=[x+j for f in FRAMES for x in render_seeds(f) for j in range(8)]
        self.assertEqual(len(b),len(set(b)))
    def test_sampling(self):
        a=np.arange(512*512).reshape(512,512)%4==1
        x,y=pick(FRAMES[0],a,~a)
        self.assertEqual((len(x),len(y)),(8192,2048))
        self.assertFalse(set(x)&set(y));self.assertTrue(np.array_equal(x,pick(FRAMES[0],a,~a)[0]))
    def test_independent_products(self):
        rng=np.random.default_rng(4)
        for g in GEO:
            y=rng.random((200,3))
            q={l+m:rng.random((2,200,3)) for l in GEO for m in MATS}
            t=terms(q,y,g)
            self.assertAlmostEqual(t['cancel']+t['gt_interaction'],t['D'])
            self.assertAlmostEqual(t['LL']+t['MM']-t['cancel'],t['together'])
    def test_global(self):
        a=dummy()
        self.assertTrue(decide(a)['matched_both'])
        self.assertEqual(decide(a)['branch'],'global_rgb_component')
        self.assertAlmostEqual(a['J']['pooled']['global_fraction'],1.)
    def test_local(self):
        self.assertEqual(decide(dummy('local'))['branch'],'residual_component')
    def test_same_sign(self):
        self.assertEqual(decide(dummy('same'))['branch'],'no_common_cancellation')
    def test_trap(self):
        t=dummy('trap')
        self.assertAlmostEqual(t['U']['pooled']['kappa'],1.)
        self.assertLess(t['U']['pooled']['matched'],0)
        self.assertEqual(decide(t)['branch'],'cancellation_without_robust_fit_gain')
    def test_zero_signal(self):
        y,z=example()
        a=summarize([terms({k:z['JJ'] for k in z},y,'J')]*16)
        self.assertIsNone(a['kappa']);self.assertIsNone(a['ci'])
    def test_coverage(self):
        r=dummy();r['U']['coverage_min']=.75
        self.assertEqual(decide(r)['branch'],'inconclusive')
    def test_project_bias(self):
        r=dummy();r['J']['pooled']['self_mad']=.11
        self.assertEqual(decide(r)['branch'],'inconclusive')
    def test_nan(self):
        y,z=example();z['U0'][1,1,1]=np.nan
        with self.assertRaises(ValueError):terms(z,y,'J')
    def test_projection(self):
        sys.path.insert(0,str(ROOT/'Hotdog_5_17'))
        from surface517 import sample,prepare
        z,y,x=np.mgrid[:16,:16,:16].astype('f4')
        sdf=(x-7.5)/16
        rgb=np.stack([x/16,y/16,z/16],axis=-1)
        a,b,v,r=prepare(sdf,sdf,rgb,rgb)
        self.assertTrue(np.array_equal(a,b));self.assertTrue(v.any())
        self.assertAlmostEqual(r['grid_fraction'],1.)
    def test_full_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);work=r/'work'
            for s in SEEDS:
                for g in GEO:
                    y,z=example(g)
                    for l in GEO:
                        frames={};key=f'{s}_{g}_{l}'
                        fld=work/'jobs'/key;fld.mkdir(parents=True)
                        for f in FRAMES:
                            p=fld/(f+'.npz')
                            np.savez(p,y=y,bg_y=y,bg=z[l+'0'],**{'im_'+m:z[l+m] for m in MATS})
                            frames[f]=dict(pair={'index':f},hash=sha(p),coverage=1.,lookup=0.,dir_calls=1)
                        rec=dict(seed=s,geometry=g,lamp=l,plan='test',guard=dict(mode='train',blocked=[]),
                           installed='i',shell_sha=l,proposal_sha='g',sdf='z',original='a',host_sha='h',map_sha='m',direction='d',light_sha=l,
                           restored=True,token=TOKEN,neural_calls=0,gs_calls=100,frames=frames,n_renders=96)
                        save(r/OUT/'jobs'/(key+'.json'),rec)
            a=score(r,work,'test')
            self.assertEqual(a['n_images'],1152)
            self.assertEqual(a['decision']['branch'],'global_rgb_component')
            self.assertFalse(a['decision']['full_training_allowed'])
            save(r/'summary.json',a);self.assertEqual(a,read(r/'summary.json'))
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):score(r,work,'test')
    def test_immutable(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'x';save(f,{'i':1})
            with self.assertRaises(ValueError):save(f,{'i':2})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    ROOT=p.parse_args().repo.resolve()
    unittest.main(argv=['test521'],verbosity=2)
