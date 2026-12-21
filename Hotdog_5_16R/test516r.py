"""CPU regression suite. All fabricated fixtures live only under TemporaryDirectory."""
import argparse,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import revision516 as r
import native516r as native

def key(x):
    return hashlib.sha256(str(x).encode()).hexdigest()
def put(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(b if isinstance(b,bytes) else json.dumps(b).encode())

class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc,cls.old=r.scoring_modules(REPO)
        cls.arch=r.historical(REPO)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo=Path(self.tmp.name)
        self.run=self.repo/r.RESULTS
        self.ph=key('plan')
        self.data={'transforms_sha256':key('novel'),'relight':{
            e:dict(transforms_sha256=key('XML'),xml_sha256=key(e),texture_sha256=key(e+'texture')) for e in r.ENV}}
    def test_01_repo_history(self):
        self.assertAlmostEqual(self.arch['novel']['psnr'],33.12575702667236)
        self.assertAlmostEqual(self.arch['relight']['psnr'],31.148961385091145)
        self.assertFalse(self.arch['historical_model_replayed'])
    def test_02_missing_and_fake(self):
        path=self.repo/r.ORIG/r.CK
        self.assertFalse(r.candidate(path)['matches_HN'])
        put(path,b'x')
        with patch.object(r,'SIZE',1):
            self.assertFalse(r.candidate(path)['matches_HN'])
    def test_03_lock_without_original(self):
        t=self.repo/r.VENDOR
        cap=t/'data/instant-ngp'/r.CAPTURE
        put(cap/'transforms.json',dict(frames=[{'file_path':'images/%04d.exr'%i} for i in range(200)]))
        for f in r.TRAIN:
            put(cap/'images'/(f+'.exr'),b'train')
            put(cap/'masks'/(f+'.png'),b'mask')
        put(t/'scenes/init_voxels/hotdog-diffuse/sdf-data-.vol',b'vol')
        for e,tex in zip(r.ENV,r.TEX):
            put(t/'data/instant-ngp/relight_evaluate'/('hotdog-diffuse_in_'+e)/'transforms.json',dict(frames=[{}]*20))
            put(t/'scenes/emitters'/e/'scene.xml',b'xml')
            put(t/'scenes/emitters'/e/'textures'/tex,b'tex')
        cf=self.repo/'results/hotdog_train/config.yml'
        put(cf,b'config')
        with patch.object(r,'CFG',key('config')),patch.object(r.subprocess,'check_output',return_value=r.BASE), \
                patch.object(r,'source_refs',return_value={}),patch.object(r,'historical',return_value=self.arch):
            plan=r.make_plan(self.repo)
            r.save(self.run/'plan516r.json',dict(plan,utc=r.now()))
            self.assertEqual(len(r.verified(self.repo)[0]['train_stems']),180)
            put(cap/'images/0001.exr',b'changed')
            with self.assertRaises(ValueError):
                r.verified(self.repo)
    def test_04_wrong_cfg_and_no_overwrite(self):
        p=self.repo/'file.json'
        r.save(p,{'a':0})
        with self.assertRaises(ValueError):
            r.config_path(self.repo,p)
        with self.assertRaises(ValueError):
            r.save(p,{'a':1})
    def test_05_native_recipe(self):
        p=NS(datamanager=NS(dataparser=NS(load_mask=False)),takeover_step=2000,load_mean_step=2319,
             mi_opt_config_name='diffuse-12-relativel1-hqq',override_trainer_config=True,no_update_nerf=False,detach_op=False)
        c=NS(pipeline=p,method_name='sdf-nerfacto',experiment_name=r.EXP,max_num_iterations=2320,
             machine=NS(num_devices=1,num_machines=1,machine_rank=0))
        c.get_base_dir=lambda:c.output_dir/r.EXP/'sdf-nerfacto'/c.timestamp
        c.get_checkpoint_dir=lambda:c.get_base_dir()/'nerfstudio_models'
        native.configure(c,self.repo)
        self.assertEqual(c.get_base_dir(),self.repo/r.TARGET)
        p.no_update_nerf=True
        with self.assertRaises(ValueError):
            native.configure(c,self.repo)
    def fixture(self,full=False):
        light=dict(plan_sha256=self.ph,fit_seed=42,n_shell=4500,n_local=108)
        light.update({k:key(k) for k in ('J','SU','direction','geometry','near_tensor')})
        lf=self.run/'lights516.json'
        put(lf,light)
        doc=dict(plan_sha256=self.ph,lights_sha256=r.sha(lf),seeds={})
        for s in r.SEEDS:
            row=dict(u0=key(s),schedule_sha256=self.sc.schedule_hash(s),paired_steps_verified=True,
                     updates={'J':320,'SU':320},locks={})
            doc['seeds'][str(s)]=row
            for a in ('J','SU'):
                lock=dict(checkpoint=key(a+str(s)),config=key(a+'c'),light=light[a],direction=light['direction'])
                row['locks'][a]=lock
                self.fake_export(self.run/('s'+str(s)),a,lock)
        put(self.run/'endpoints516.json',doc)
        if full:
            ck=self.repo/r.TARGET/r.CK
            cf=self.repo/r.TARGET/'config.yml'
            put(ck,b'new');put(cf,b'new configuration')
            lock=dict(checkpoint=r.sha(ck),config=r.sha(cf),light=None,direction=None)
            put(self.repo/r.TARGET/'started516r.json',dict(plan_sha256=self.ph,source=r.CFG,seed=42,config=r.sha(cf)))
            put(self.run/'hr516r.json',dict(name='HR',machine_seed=42,plan_sha256=self.ph,original_config=r.CFG,pretrain=2000,
                 mi_updates=320,step=2319,native_field_changed=True,fresh=True,locks={'N':lock}))
            self.fake_export(self.run/'HR','N',lock)
    def fake_export(self,root,a,lock):
        for k in self.sc.MODES:
            nov=k=='novel'
            native_arm=a=='N'
            frames=r.TEST if nov else self.sc.REL
            ds=self.data if nov else self.data['relight'][k]
            name=r.CAPTURE if nov else 'hotdog-diffuse_in_'+k
            rows=[dict(frame=f,seed=seed,psnr={'SU':34.,'J':33.,'N':32.}[a],ssim=.9,lpips=.03,fg_srgb_mae=.02,
                fg_pixels=17,raw_psnr=31.,group=90*(i//5),sensor_index=i,rotation_ok=True,
                seed_sequence=list(range(seed,seed+4)),nerf_queries=4*int(nov and native_arm),
                gs_query_rays=int(nov and not native_arm),dir_calls=int(nov and not native_arm),
                gs_query_calls=0,gs_eval_calls=0,gt_exr_sha256=key(k+f),gt_mask_sha256=key(f))
                for i,f in enumerate(frames) for seed in ([0,1000] if nov else [0])]
            base=dict(arm=a,step=2319,checkpoint_sha256=lock['checkpoint'],source_config_sha256=lock['config'])
            put(root/'export'/k/(a+'.json'),dict(**base,mode=k,eval_use_mask=True,reloaded=True,training_updates=0,
                spp=256,spp_per_batch=64,filter='box',primal_spp_mult=1,power_of_two=False,denoise='optix_plain_no_gbuffer',
                width=512,height=512,light_sha256=lock['light'],dir_key=lock['direction'],emitter=k,effective_spp=512,
                mock_zero_rotation=True,pre_mult_mask=False,eval_mode='all',rows=rows,
                timing=[dict(frame=f,seed=0,hot_total_s=40. if native_arm else 2.) for f in frames]))
            mode='novel' if nov else 'relight'
            put(root/mode/'credentials'/('credentials_'+('' if nov else k+'_')+a+'.json'),dict(**base,mode=mode,env=k,
                guard=dict(installed=True,train_cache_disabled=True,blocked=[]),torch_param_digest_before_eval='x',
                torch_param_digest_after_eval='x',param_digest_before_eval='y',param_digest_after_eval='y',
                process=dict(rows=len(rows),completed=True,complete=True,row_minus_official_mean={'psnr':0}),
                eval_dataset=dict(data_root='data/'+name,cached_train_len=0,width=512,height=512,fx=256,fy=256,cx=256,cy=256,
                    transforms_sha256=ds['transforms_sha256'],camera_pose_checks=[dict(frame=f,pose_max_abs_diff=0) for f in frames]),
                relight_env=ds))
    def score(self,full=False):
        with patch.object(r,"scoring_modules",return_value=(self.sc,self.old)):
            return r.score(self.repo,{'data':self.data,'archive':self.arch},self.ph,full)
    def test_06_gs_only(self):
        self.fixture()
        x=self.score()
        self.assertEqual((x['records'],x['credentials']),(600,24))
        self.assertIsNone(x['verdict']['primary_HU_HR'])
        self.assertIsNone(x['hot_HR_over_HU'])
        self.assertNotIn('HU-HR',x['pooled'])
        self.assertTrue(x['verdict']['shell_increment'])
        with self.assertRaises(FileNotFoundError):
            self.score(True)
    def test_07_complete(self):
        self.fixture(True)
        x=self.score(True)
        self.assertEqual((x['records'],x['credentials']),(700,28))
        self.assertEqual(x['pooled']['HU-HR']['relight']['psnr']['ci'],[2,2])
        self.assertEqual(x['hot_HR_over_HU'],[20]*3)
        self.assertTrue(x['verdict']['primary_HU_HR'])
        self.assertFalse(x['verdict']['novel_quality_and_speed'])
        self.assertFalse(x['verdict']['historic_replay'])
        self.assertNotIn('ci',x['minus_archive_descriptive']['HU']['relight'])
        json.dumps(x,allow_nan=False)
    def test_08_wrong_routing_and_missing_frame(self):
        self.fixture()
        f=self.run/'s123/export/novel/SU.json'
        row=r.read(f);row['rows'][0]['nerf_queries']=4
        put(f,row)
        with self.assertRaises(ValueError):
            self.score()
        row['rows'].pop(0);put(f,row)
        with self.assertRaises(ValueError):
            self.score()
    def test_09_wrong_hr(self):
        self.fixture(True)
        f=self.run/'hr516r.json'
        doc=r.read(f);doc['locks']['N']['checkpoint']=r.HN;put(f,doc)
        with self.assertRaises(ValueError):
            self.score(True)
    def test_10_xml_gt(self):
        self.fixture()
        f=self.run/'s123/export/lythwood/J.json'
        row=r.read(f);row['rows'][0]['gt_exr_sha256']=key('wrong');put(f,row)
        with self.assertRaises(ValueError):
            self.score()
    def test_11_negative_seed(self):
        self.fixture(True)
        for e in r.ENV:
            f=self.run/'s3407/export'/e/'SU.json'
            row=r.read(f)
            for t in row['rows']:
                t['psnr']=31.
            put(f,row)
        x=self.score(True)
        self.assertGreater(x['pooled']['HU-HR']['relight']['psnr']['ci'][0],0)
        self.assertFalse(x['verdict']['primary_HU_HR'])

    def test_12_native_seed_substitution(self):
        self.fixture(True)
        f=self.repo/r.TARGET/'started516r.json'
        doc=r.read(f);doc['seed']=123;put(f,doc)
        with self.assertRaisesRegex(ValueError,'HR pre-launch binding'):
            self.score(True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=Path('.'))
    REPO=parser.parse_args().repo.resolve()
    unittest.main(argv=[sys.argv[0]],verbosity=2)
