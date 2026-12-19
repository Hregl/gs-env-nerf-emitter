"""Synthetic data only. No trained result is created or reported."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,unittest
from score513 import FRAMES,ARMS,MET,run
from check513 import checks

def make(t,k):
    scores=dict.fromkeys(MET,0.01)
    scores.update(psnr=30.+k,wall_s=1.,nerf_queries=int(t in ['Nold','N']))
    return dict(mode='eval',spp=256,spp_per_batch=64,seeds=[1,1001],filter='box',eval_use_mask=True,
        power_of_two=False,primal_spp_mult=1,denoise='optix_plain_no_gbuffer',
        seed_sequences={'1':[1,2,3,4],'1001':[1001,1002,1003,1004]},light=('N' if t=='Nold' else t)+'256',
        run513=dict(arm=t,step=2319,reloaded=True,n_mi_updates=320,train_seed=42,
                    checkpoint_sha256=str(k)*64,u0_sha256='e'*64),
        frames={f:dict(file=f,group=90*(i//4),seeds={'1':dict(scores),'1001':dict(scores)}) for i,f in enumerate(FRAMES)})
class Test(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(); self.folder=Path(self.tmp.name)
        for k,t in enumerate(ARMS+['Nold']):
            (self.folder/(t+'256.json')).write_text(json.dumps(make(t,k)),encoding='utf8')
    def tearDown(self):self.tmp.cleanup()
    def failcase(self,change):
        a=make('SF',3);change(a)
        (self.folder/'SF256.json').write_text(json.dumps(a),encoding='utf8')
        with self.assertRaises(ValueError):run(self.folder)
    def test_paired(self):self.assertEqual(run(self.folder)['paired']['SF-N']['psnr']['ci'],[3.,3.])
    def test_ckpt(self):self.failcase(lambda a:a['run513'].update(checkpoint_sha256='0'*64))
    def test_mix(self):self.failcase(lambda a:a['frames']['0004']['seeds']['1'].update(nerf_queries=11))
    def test_root(self):self.failcase(lambda a:a['run513'].update(u0_sha256='f'*64))
    def test_step(self):self.failcase(lambda a:a['run513'].update(n_mi_updates=319))
    def test_missing(self):self.failcase(lambda a:a['frames'].pop('0104'))
    def test_spp(self):self.failcase(lambda a:a.update(spp=64))
    def test_vjp(self):checks()
if __name__=='__main__':unittest.main()
