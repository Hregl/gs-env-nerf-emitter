"""CPU-only protocol tests. No image, network, training checkpoint or GPU necessary."""
import json, unittest, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run515 as runner
import score515 as s
ROOT=Path(__file__).resolve().parent.parent
if '--repo' in sys.argv:
    i=sys.argv.index('--repo')
    ROOT=Path(sys.argv[i+1]).resolve()
    del sys.argv[i:i+2]
class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prev,cls.ref,cls.hist=s.previous(ROOT)
        cls.out=s.audit(ROOT)
        cls.plan=s.load(cls.hist/'plan514.json')['data']
    def test_archive(self):
        from audit514 import check_equal
        check_equal(s.load(Path(__file__).with_name('reference514.json')),self.out)
        self.assertEqual(self.out['records'],600)
    def test_view_pairing(self):
        v=self.out['pairs']['SU-Nold']['relight']['psnr']
        self.assertEqual(v['lost_all'],['0015','0016'])
        self.assertEqual(len(v['won_all']),18)
        self.assertAlmostEqual(v['mean'],1.74657258987)
        self.assertAlmostEqual(v['ci'][0],.8073173356)
        self.assertGreater(v['loo_mean_range'][0],1.62)
    def test_heldout(self):
        v=self.out['pairs']['SU-Nold']['novel']
        self.assertAlmostEqual(v['psnr']['by_rotation'][2],-3.63081436157)
        self.assertLess(max(v['raw_psnr']['by_rotation']),0)
        self.assertGreater(v['psnr']['ci'][1],0)
    def test_schedule(self):
        self.assertEqual(s.schedule_hash(42),'50001e59599b2e1a4938c34ee6cf0c71a985eab60dbea47bb9f53c9245a47b0f')
        self.assertEqual(len({s.schedule_hash(k) for k in (*s.SEEDS,42)}),4)
        for k in s.SEEDS:
            x=np.array(s.schedule(k))
            self.assertEqual(x.shape,(320,6))
            self.assertTrue(all(set(v)==set(range(180)) for v in x.ravel()[:1800].reshape(10,180)))
    def test_duplicate(self):
        y=s.load(self.hist/'export/novel/SU.json')
        y['rows'][-1]=y['rows'][0]
        with self.assertRaises(ValueError):self.prev.validate(y,'SU',self.ref,'novel')
    def test_credential_pose(self):
        y=s.load(self.hist/'export/lythwood/SU.json')
        c=s.load(self.hist/'relight/credentials/credentials_lythwood_SU.json')
        c['eval_dataset']['camera_pose_checks'][0]['pose_max_abs_diff']=.01
        with self.assertRaises(ValueError):s.credential(c,'lythwood','SU',y,self.plan)
    def test_xml_leak(self):
        y=s.load(self.hist/'export/lythwood/SU.json')
        y['rows'][0]['gs_query_rays']=1
        with self.assertRaises(ValueError):self.prev.validate(y,'SU',self.ref,'lythwood')
    def test_binding(self):
        y=s.load(self.hist/'export/novel/SU.json')
        y['dir_key']=None
        with self.assertRaises(ValueError):self.prev.validate(y,'SU',self.ref,'novel')
    def test_bootstrap(self):
        n=np.arange(20).reshape(20,1,1)*np.ones((20,2,5))
        r=np.arange(20).reshape(1,20,1)*np.ones((3,20,4))
        z=s.contrast({'novel':n,'relight':r},{'novel':n*0,'relight':r*0})
        self.assertEqual(z['relight']['psnr']['ci'],s.summary(np.arange(20),s.RI)['ci'])
        self.assertEqual(z['novel']['psnr']['by_rotation'],[2,7,12,17])
        self.assertEqual(z['novel']['lpips']['wins'],0)
        self.assertEqual(z['relight']['fg_srgb_mae']['ties'],1)
    def test_failed_seed(self):
        import copy
        base=self.out['pairs']
        per={str(k):copy.deepcopy(base) for k in s.SEEDS}
        self.assertTrue(s.verdict(per,base,[30]*3)['primary_relight_PSNR'])
        per['2027']['SU-Nold']['relight']['psnr']['mean']=-.01
        self.assertFalse(s.verdict(per,base,[30]*3)['primary_relight_PSNR'])
    def test_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'file.json'
            runner.write_once(p,{'n':1})
            runner.write_once(p,{'n':1})
            with self.assertRaises(ValueError):runner.write_once(p,{'n':2})
    def test_complete_pipeline_mock(self):
        # Temporary copies with artificial identifiers. The historical numbers only test axis order.
        import copy
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            s.save(p/'plan515.json',dict(baseline=s.BASE,seeds=s.SEEDS,arms=s.ARMS))
            lock={'plan_sha256':s.sha(p/'plan515.json'),'seeds':{}}
            def mock(a,d,lk):
                for k in s.MODES:
                    exp=Path('export')/k/(a+'.json')
                    c=(Path('novel/credentials')/('credentials_'+a+'.json') if k=='novel' else
                        Path('relight/credentials')/('credentials_'+k+'_'+a+'.json'))
                    for rel in (exp,c):
                        y=s.load(self.hist/rel)
                        y.update(checkpoint_sha256=lk['checkpoint'],source_config_sha256=lk['config'])
                        s.save(d/rel,y)
            mock('Nold',p/'Nold',self.ref['locks']['Nold'])
            for seed in s.SEEDS:
                row=dict(u0='mock'+str(seed),schedule_sha256=s.schedule_hash(seed),locks={})
                lock['seeds'][str(seed)]=row
                for a in s.ARMS:
                    t=copy.deepcopy(self.ref['locks'][a])
                    t['checkpoint']=a+str(seed)
                    row['locks'][a]=t
                    mock(a,p/('s'+str(seed)),t)
            s.save(p/'endpoints515.json',lock)
            result=s.score(ROOT,p)
            self.assertEqual(result['records'],700)
            self.assertFalse(result['verdict']['novel_PSNR'])
            self.assertTrue(result['verdict']['primary_relight_PSNR'])
            self.assertTrue(result['verdict']['shell_increment_PSNR'])
            self.assertAlmostEqual(result['pooled']['SU-Nold']['relight']['psnr']['mean'],1.74657258987)
            k=str(s.SEEDS[0])
            lock['seeds'][k]['u0']=self.ref['u0']
            s.save(p/'endpoints515.json',lock)
            with self.assertRaises(ValueError):s.score(ROOT,p)

    def test_training_trace_and_seed(self):
        # Synthetic, tiny checkpoint stand-ins under TemporaryDirectory.
        with tempfile.TemporaryDirectory() as temp:
            seed=123
            base=Path(temp)
            with patch.multiple(runner,ROOT=ROOT,OUT=base/'out',RUN=base/'run'):
                root=runner.RUN/'s123'
                md='nerfstudio_models'
                ck='step-000001999.ckpt'
                cfg='machine: !example\n  num_devices: 1\n  seed: 123\nsettings: null\n'
                names=[f'{i:04d}.exr' for i in range(200) if f'{i:04d}' not in self.prev.TEST]
                for a in ('u0','J','SU'):
                    rr=runner.configdir(seed,a)
                    (rr/md).mkdir(parents=True)
                    (rr/'config.yml').write_text(cfg)
                    (rr/md/ck).write_bytes(b'test only')
                    (rr/md/'sidecar-000001999.pt').write_bytes(b'state only')
                    if a=='u0':
                        s.save(root/'u0_witness.json',{'checkpoint_sha256':s.sha(rr/md/ck),
                            'config_sha256':s.sha(rr/'config.yml'),'step':1999})
                        runner.validate_train(seed,a)
                        continue
                    start=dict(arm=a,loaded_step=1999,dir_backend='deployed',
                        u0_checkpoint_sha256=s.sha(rr/md/ck),schedule_sha256=s.schedule_hash(seed),
                        config_sha256=s.sha(rr/'config.yml'),train_files=names,params_sha256_start={},lr={},t={},
                        sealed_guard=dict(eval_dataloader_cached_batch=False,eval_num_images_to_sample_from=0),
                        light_witness=dict(light_sha256=self.ref['locks'][a]['light'],
                            direction=dict(key=s.DKEY,sha256=s.JFILE)))
                    prefix=str(root/'logs'/('train_'+a))
                    s.save(prefix+'_start.json',start)
                    target=rr/md/'step-000002319.ckpt'
                    target.write_bytes(a.encode())
                    s.save(prefix+'_checkpoints.json',{'2319':dict(checkpoint_sha256=s.sha(target))})
                    shell=dict(has_dir=True,dir_key=s.DKEY,dir_backward_rays=3,
                               dir_forward_rays=3,dir_bwd_grad_abs=2,fallback_rays=0)
                    rows=[dict(step=i+2000,images=[dict(image_idx=j,stem=names[j][:4]) for j in batch],
                      gs_shell=shell,lr_before={},lr_after={},wall_s=2,gpu_peak_mib=100)
                      for i,batch in enumerate(s.schedule(seed))]
                    fn=Path(prefix+'_steps.jsonl')
                    fn.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
                    key,pair,metric=runner.validate_train(seed,a)
                    self.assertEqual(metric['wall_s'],640)
                    rows[120]['images'][0]['image_idx']=-1
                    fn.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
                    with self.assertRaises(ValueError):runner.validate_train(seed,a)
    def test_isolated_worker_paths(self):
        from types import SimpleNamespace
        import os
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            fake=SimpleNamespace(ROOT=ROOT,REPO=ROOT/'third_party/nerf-emitter-main')
            record=[]
            def load_mock(name):
                if name=='head_common514':
                    return fake
                return SimpleNamespace(RESULTS=fake.RESULTS,EXPORT=fake.RESULTS/'export',
                    __file__='mock.py',main=lambda:record.append((fake.RESULTS,fake.OUT_ROOT,fake.TRAIN513_LOGS)))
            s.save(p/'plan',{})
            s.save(p/'lock',dict(plan_sha256=s.sha(p/'plan'),seeds={'123':{'locks':{}}}))
            with patch.multiple(runner,ROOT=ROOT,OUT=p/'out',RUN=p/'run',PLAN=p/'plan',LOCK=p/'lock',
                    verify_plan=lambda:None),patch.object(runner.importlib,'import_module',side_effect=load_mock),patch.object(sys,'argv',[]),patch.object(sys,'path',sys.path.copy()):
                runner.worker('novel',123,'SU')
                runner.worker('ballroom',0,'Nold')
            self.assertEqual(record,[(p/'run'/g,p/'out'/g,p/'run'/g/'logs') for g in ['s123','Nold']])

    def test_field_freeze(self):
        from types import SimpleNamespace
        import hashlib
        class Fake:
            def detach(self):return self
            def contiguous(self):return self
            def numpy(self):return np.arange(9,dtype=np.float32)
        state={'step':2319,'pipeline':{k:Fake() for k in runner.FIELD}}
        with patch.dict(sys.modules,{'torch':SimpleNamespace(load=lambda *a,**kw:state)}):
            m=runner.field_hash(123,'SU')
            self.assertEqual(len(m),4)
            self.assertEqual(set(m.values()),{hashlib.sha256(Fake().numpy().tobytes()).hexdigest()})
            with self.assertRaises(ValueError):runner.field_hash(123,'u0')
if __name__=='__main__':
    unittest.main(verbosity=2)

