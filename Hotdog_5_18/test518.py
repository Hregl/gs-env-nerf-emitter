"""CPU only. No local checkpoint, test image, mask, EXR, or CUDA is required."""
from pathlib import Path
import sys, argparse, unittest, tempfile
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
from audit518 import audit, read, SEEDS, TRAIN, NOV, ARMS, ROOT
from mask518 import area_mask, grad_report, iou_alpha, load_mask, Hook
from run518 import sources, adapt, one, OLD
from score518 import compute, get_hr, modules
def sample():
    x=np.zeros((512,512),np.uint8)
    x[128:379,64:447]=255
    return x
class T(unittest.TestCase):
    def test01_split(self):
        self.assertEqual(len(TRAIN),180)
        self.assertEqual(len(NOV),20)
        self.assertFalse(set(TRAIN)&set(NOV))
        self.assertFalse(set(SEEDS)&{123,2027,3407,42})
    def test02_mask(self):
        for r in (128,256,512):
            x=sample()
            m=area_mask(x,r,r)
            self.assertEqual(m.shape,(r,r,1))
            self.assertAlmostEqual(float(m.mean()),float((x>127).mean()))
            if r<512:self.assertTrue(((m>0)&(m<1)).any())
        self.assertEqual(iou_alpha(m,m),1)
        self.assertTrue(np.array_equal(m,area_mask(np.stack([x]*3,2),512,512)))
    def test03_bad_input(self):
        for x in [np.zeros_like(sample()),sample().astype(float),sample()[:10],np.stack([sample(),sample(),255-sample()],2)]:
            with self.assertRaises(ValueError):area_mask(x,128,128)
        with self.assertRaises(ValueError):area_mask(sample(),127,128)
        with self.assertRaises(ValueError):iou_alpha(np.ones((2,2)),np.ones((2,2)))
    def test04_control(self):
        h=Hook('HU0','.',None,{})
        b=dict(image=sample()[:128,:128,None].repeat(3,2))
        m=dict(image_idx=0,batch_image_idx=0,stem='0000',sensor_film_size=(128,128))
        self.assertIs(h.attach(b,m),b)
        with self.assertRaises(ValueError): h.attach(dict(b,mask=0),m)
        with self.assertRaises(ValueError): h.attach(b,dict(m,batch_image_idx=1))
    def test05_no_test_data(self):
        with self.assertRaises(ValueError):load_mask('does_not_exist',NOV[0],{NOV[0]:['','']},128,128)
    def test06_grad(self):
        x=np.ones(15)
        d=grad_report(x,x.copy(),2*x)
        self.assertEqual(d['mask'],1.)
        self.assertEqual(d['repeat'],0.)
        with self.assertRaises(ValueError): grad_report(x,x,x*np.nan)
    def test07_adapter(self):
        src=sources(REPO)
        self.assertEqual(len(src['in_memory']),4)
        for a in ('eval','relight'):
            f,x=adapt(REPO,a)
            self.assertEqual(x,f.read_text(encoding='utf-8-sig'))
        self.assertTrue('hook518.attach' in adapt(REPO,'train')[1])
        self.assertNotIn("['locks']['J']",adapt(REPO,'freeze')[1])
        with self.assertRaises(ValueError): one('ababa','ab','c')
    def test08_evidence(self):
        x=audit(REPO)
        self.assertEqual((x['records'],x['validated']),(960,53))
        ref=read(ROOT/'reference518.json')
        for k in x['metrics']:
            for v,y in x['metrics'][k].items():
                self.assertAlmostEqual(y['mean'],ref['metrics'][k][v]['mean'],places=10)
        self.assertEqual(x['metrics']['lpips']['G_minus_M']['positive'],20)
        self.assertEqual(x['metrics']['psnr']['G_minus_M']['positive'],10)
    def test09_cpu_exports(self):
        rv,sc,old=modules(REPO)
        r=REPO/OLD
        p=read(r/'plan516r.json')
        ck={}
        hr=get_hr(REPO,p,ck)
        z=rv.exports(r/'s123','SU',read(r/'endpoints516.json')['seeds']['123'],sc,old,p['data'],ck,{},r)
        self.assertAlmostEqual(sc.absolute(z)['relight']['psnr'],30.222473684946696)
        self.assertAlmostEqual(sc.absolute(hr)['novel']['psnr'],33.13693084716797)
    def synth(self):
        _,sc,_=modules(REPO)
        def x():
            return dict(novel=np.ones((20,2,5)),relight=np.ones((3,20,4)),hot=np.ones(20))
        z={a:[x() for _ in SEEDS] for a in ARMS}
        for a in z['HUM']:a['relight'][:,:,0]+=.3
        return z,lambda:compute(sc,z,x())
    def test10_positive(self):
        z,f=self.synth()
        r=f()
        self.assertTrue(r['verdict']['advance'])
        self.assertAlmostEqual(r['pooled']['relight']['psnr']['mean'],.3)
    def test11_no_seed_pooling_escape(self):
        z,f=self.synth()
        z['HUM'][2]['relight'][:,:,0]=.9
        self.assertFalse(f()['verdict']['primary']['across_seeds'])
    def test12_no_env_pooling_escape(self):
        z,f=self.synth()
        for x in z['HUM']: x['relight'][2,:,0]=.99
        self.assertFalse(f()['verdict']['primary']['across_environments'])
    def test13_guards(self):
        z,f=self.synth()
        for x in z['HUM']:
            x['novel'][:,:,0]-=.11
            x['relight'][:,:,2]+=.001
            x['relight'][:,:,3]+=.001
            x['hot']*=1.11
        out=f()['verdict']
        self.assertTrue(out['primary_pass'])
        self.assertFalse(any(out['guards'].values()))
        self.assertFalse(out['advance'])
    def test14_synthetic_batch(self):
        # Simulate original batch + Dr.Jit output without importing torch or mitsuba.
        import mask518
        mask=area_mask(sample(),128,128)
        original=dict(image=NS(shape=(128,128,3),device='cpu'))
        phony=NS(from_numpy=lambda x:NS(to=lambda device:x))
        def multiscale_l1(): pass
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,torch=phony), patch.object(mask518,'load_mask',return_value=mask):
            hook=Hook('HUM',tmp,'dir',{})
            cfg=NS(datamanager=NS(dataparser=NS(load_mask=False)),use_internal_mask=False,use_occlusion_image=False)
            opt=NS(batch_size=6,mask_loss=multiscale_l1)
            def loss(step):
                return ([dict(index=i,mask=mask) for i in range(6)],dict(view_loss=.2,mask_loss=.02),{})
            pipe=NS(config=cfg,opt_config=opt,get_train_loss_dict=loss)
            hook.start(pipe)
            for i in range(6):
                out=hook.attach(original,dict(image_idx=i,batch_image_idx=i,stem=TRAIN[i],sensor_film_size=(128,128)))
                self.assertIs(out['image'],original['image'])
                self.assertNotIn('mask',original)
            res=pipe.get_train_loss_dict(step=2000)
            hook.step(2000,res[1])
            self.assertEqual(cfg.mask_loss_mult,10)
            self.assertEqual(read(Path(tmp)/'loss518.jsonl')['slot'][0]['iou'],1.)
    def test15_pilot_logic(self):
        from run518 import pilot_report, PR, paths
        from audit518 import save
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i,l in enumerate(PR):
                p=paths(root,l,5181)[0]/'logs/s5181_SU'
                d=p/'diag/step0'
                d.mkdir(parents=True)
                save(p/'train_SU_start.json',dict(params_sha256_start={'sdf':'a'},u0_source_checkpoint_sha256='b',
                     voxel_sha256='c',opt_keys=['sdf'],lr=.01,t=0,train_files=['x']))
                save(p/'loss518.jsonl',dict(mask_loss=1 if i==2 else 0,slot=[
                    dict(stem=TRAIN[j],index=j,iou=.7,mask_digest='f') for j in range(6)]))
                np.save(d/'SamplingIntegrator_sdf_data_grad.npy',np.ones(10)*(2 if i==2 else 1))
                np.save(d/'diffuse-bsdf_reflectance_volume_data_grad.npy',np.ones(10))
                for k in ('obs','pred','mask'):
                    for j in range(6):np.save(d/f'cam{j}_{j}_{k}.npy',np.ones(12))
            self.assertTrue(pilot_report(root,5181)['pass'])
            np.save(d/'diffuse-bsdf_reflectance_volume_data_grad.npy',np.ones(10)*2)
            self.assertFalse(pilot_report(root,5181)['pass'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=Path('.'))
    REPO=parser.parse_args().repo.resolve()
    unittest.main(argv=[sys.argv[0]],verbosity=2)
