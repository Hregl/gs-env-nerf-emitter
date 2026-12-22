"""CPU verification only. --repo must point at the tree containing 5.18."""
import argparse,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from audit519 import SEEDS,TRAIN,TEST,audit,read,HERE,require,save
from run519 import LABELS,adapter,locks,args_for
from hook519 import dump_props,load_props,Probe
from score519 import decisions,variance,compare,validate_records
from proposal519 import fit,check,pdf,mi_pos,sphere,token
class CPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=sphere(240)
        cls.s=np.full(240,.095)
        cls.w=np.arange(240)+1.
        cls.p=fit(cls.x,cls.s,cls.w,.3333)
    def test01_archive(self):
        d=audit(REPO)
        self.assertEqual(d['records'],600)
        self.assertEqual(d['verified_metrics'],27)
        self.assertFalse(d['verdict']['advance'])
        for k,b in d['contrasts'].items():
            for t in b:
                self.assertAlmostEqual(b[t]['psnr']['mean'],read(HERE/'reference519.json')['contrasts'][k][t]['psnr']['mean'],10)
    def test02_corrected(self):
        d=read(HERE/'reference519.json')
        self.assertGreater(d['rho']['mask'],d['rho']['repeat'])
        for a,f in [('HU0','0069'),('HUM','0139')]:
            z=d['contrasts'][a+'-HR']
            self.assertEqual([k for k,v in zip(TEST,z['novel']['psnr']['by_view']) if v>0],[f])
            self.assertEqual(z['relight']['psnr']['wins'],0)
    def test03_adapter(self):
        code=adapter(REPO)[1]
        self.assertIn('load_dir = u0_ckpt_dir; load_step = 1999',code)
        self.assertIn('hook518.start(trainer.pipeline)',code)
        self.assertIn('trainer.train_iteration = once518 if pilot518 else ti_wrapper',code)
        self.assertEqual(len(locks(REPO)['adapter']),64)
    def test04_labels(self):
        self.assertEqual(3*len(set(LABELS)),57)
        for a in 'FG':
            self.assertEqual([args_for(a+str(k))[1] for k in range(6)],list(range(6)))
            self.assertEqual(args_for(a+'rep')[1],0)
    def test05_determinism(self):
        self.assertEqual(token(fit(self.x,self.s,self.w,.3333)),token(self.p))
        self.assertTrue(np.allclose(np.linalg.norm(self.x,axis=1),1))
        self.assertAlmostEqual(float(self.p['weight'].sum()),1,6)
    def test06_normalization(self):
        for pos in ([.5]*3,[.43,.52,.73]):
            w=pdf(self.p,pos,sphere(12000))
            self.assertTrue(w.min()>0)
            self.assertAlmostEqual(w.mean()*4*np.pi,1,delta=.001)
    def test07_axis(self):
        q=mi_pos(self.x,.3333)
        self.assertLess(np.abs((q[:,[2,0,1]]-.5)*.6666-self.x).max(),1e-12)
    def test08_reject(self):
        with self.assertRaises(ValueError):fit(self.x,self.s,self.w*0,.3333)
        with self.assertRaises(ValueError):check(dict(self.p,std=self.p['std']*0))
        with self.assertRaises(ValueError):fit(self.x,self.s,-self.w,.3333)
    def test09_reload(self):
        with tempfile.TemporaryDirectory() as root:
            f=Path(root)/'p.npz'
            dump_props(f,[self.p]*2)
            self.assertEqual([token(q) for q in load_props(f,2)],[token(self.p)]*2)
    def test10_stats(self):
        x=np.arange(60).reshape(6,10)
        self.assertAlmostEqual(variance(x,x*.5)['ratio'],.25)
        self.assertAlmostEqual(compare(x,x)['cos'],1)
        self.assertAlmostEqual(compare(x,x*2)['rel'],1)
        with self.assertRaises(ValueError):variance(x[:4],x)
    def test11_counter(self):
        one=Probe('.', 'F',0)
        obj=NS(h=lambda:17)
        one.watch(obj,'h','count',True)
        with self.assertRaises(RuntimeError):obj.h()
        self.assertEqual(one.calls['count'],1)
        with self.assertRaises(ValueError):one.attach({},dict(stem=TEST[0]))
    def test12_gates(self):
        r=dict(observed_model_path=True,observed_field_path=True,B_rebuilds=[['a'],['b'],['c']],
               repeat={k:dict(native=.8,locked=.03,skip_effect=.02,gs=.02,frozen=.02) for k in ('sdf_grad','sdf_update')},
               variance={k:dict(F=1,G=.7,mean_check=dict(rel_l1=.01,cos=.98),ratio=.7,shift_vs_noise=1.)
               for k in ('sdf_update_band','rgb','rho_update')})
        out=lambda:decisions({str(s):r for s in SEEDS})
        self.assertTrue(out()['recommend_paired_training'])
        self.assertTrue(out()['guiding_sensitivity_supported'])
        r['variance']['rgb']['mean_check']['rel_l1']=.1
        self.assertFalse(out()['recommend_paired_training'])
        r['repeat']['sdf_grad']['locked']=.7
        self.assertFalse(out()['guiding_sensitivity_supported'])
    def test13_pairing(self):
        rows={}
        for k in LABELS:
            a,j=args_for(k)
            rows[k]=dict(arm=a,draw=j,plan='a',label=k,step=2000,batch=['x']*6,initial=1,u0='x',light='x',
                effective=['G' if a=='G' else 'B'],guard=dict(mode='train',blocked=[]),gs_counts=[1,10],ray_hash='a',
                emitters=1,adjoint='primal',seed=5181,scale=.3333,builds=1,calls=dict(nerf_eval=0),
                render=[dict(seed=j*65536+i,seed_grad=j*65536+100+i,batch=4,spp=16) for i in range(6)],
                pdf=[dict(sample_pdf_rel=0,analytic_rel=0,analytic_uniform_rel=0,min_pdf=.001)])
        validate_records(rows,'a')
        rows['G3']['render'][0]['seed_grad']=100
        with self.assertRaises(ValueError):validate_records(rows,'a')
        rows['G3']['render'][0]['seed_grad']=65536*3+100
        rows['Frep']['calls']['field_forward']=1
        with self.assertRaises(ValueError):validate_records(rows,'a')
    def test14_guard(self):
        with tempfile.TemporaryDirectory() as path:
            f=Path(path)/'x.json'
            save(f,dict(key=1))
            with self.assertRaises(ValueError):save(f,dict(key=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=Path('.'))
    REPO=parser.parse_args().repo.resolve()
    unittest.main(argv=['test519'],verbosity=2)
