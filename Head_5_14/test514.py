"""In-memory synthetic fixtures only. No access to held-out images or models."""
import tempfile,unittest
from pathlib import Path
from score514 import REF,TEST,REL,ARMS,ENVS,SEEDS,NEURAL,read,dump,run
ref=read(REF)
def fixture(t,kind):
    key=ref['locks'][t]; novel=kind=='novel'
    data=dict(arm=t,step=2319,mode=kind,checkpoint_sha256=key['checkpoint'],source_config_sha256=key['config'],
              reloaded=True,training_updates=0,eval_use_mask=True,rows=[])
    if novel:
        data.update(spp=256,spp_per_batch=64,filter='box',primal_spp_mult=1,power_of_two=False,
                     denoise='optix_plain_no_gbuffer',width=512,height=512,light_sha256=key['light'],
                     dir_key=key['direction'],timing=[dict(frame=f,seed=0,hot_total_s=2 if t in NEURAL else 1) for f in TEST])
    else:
        data.update(emitter=kind,effective_spp=512,mock_zero_rotation=True,pre_mult_mask=False,eval_mode='all')
    for i,f in enumerate(TEST if novel else REL):
        for s in (SEEDS if novel else [0]):
            r=dict(frame=f,seed=s,fg_pixels=321+i,psnr=30.+int(t=='SF'),ssim=.9,lpips=.05,
                   fg_srgb_mae=.012,nerf_queries=4 if novel and t in NEURAL else 0,
                   gs_query_rays=99 if novel and t not in NEURAL else 0)
            if novel:r.update(group=90*(i//5),sensor_index=i,rotation_ok=True,
                 seed_sequence=list(range(s,s+4)),dir_calls=2 if t in ['J','SF','SU'] else 0)
            data['rows'].append(r)
    data['rows'].reverse()
    return data
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        for t in ARMS:
            for mode in ['novel']+ENVS:dump(self.root/mode/(t+'.json'),fixture(t,mode))
    def tearDown(self):self.tmp.cleanup()
    def reject(self,change,mode='novel'):
        x=fixture('SF',mode);change(x);dump(self.root/mode/'SF.json',x)
        with self.assertRaises(ValueError):run(self.root)
    def test_full(self):
        s=run(self.root)
        self.assertEqual(s['paired']['SF-Nold']['psnr']['ci'],[1.,1.])
        self.assertEqual(s['hot_speedup']['SF']['Nold'],2.)
        self.assertEqual(s['relight']['contrasts']['SF-Nold']['macro']['psnr'],1.)
        self.assertTrue(s['comparability_review'])
    def test_ckpt(self):self.reject(lambda x:x.update(checkpoint_sha256='wrong'))
    def test_missing(self):self.reject(lambda x:x['rows'].pop())
    def test_dup(self):self.reject(lambda x:x['rows'].append(x['rows'][0]))
    def test_wrong_last(self):self.reject(lambda x:x['rows'][0].update(frame='0199'))
    def test_routing(self):self.reject(lambda x:x['rows'][0].update(nerf_queries=1))
    def test_leak(self):self.reject(lambda x:x['rows'][0].update(gs_query_rays=7),ENVS[0])
    def test_rotation(self):self.reject(lambda x:x['rows'][0].update(rotation_ok=False))
    def test_mask(self):self.reject(lambda x:x['rows'][0].update(fg_pixels=17))
    def test_seed(self):self.reject(lambda x:x['rows'][0].update(seed_sequence=[1,2,3,4]))
    def test_dc(self):self.reject(lambda x:x['rows'][0].update(dir_calls=0))
    def test_tune(self):self.reject(lambda x:x.update(training_updates=1))
if __name__=='__main__':unittest.main()
