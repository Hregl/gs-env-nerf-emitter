"""Numerical tests only. Synthetic data below never represent rendered results."""
import tempfile,unittest,json
from pathlib import Path
import numpy as np
import head56 as h


class Test56(unittest.TestCase):
    def test_roundtrip_and_negative_check(self):
        h.selftest()

    def test_full_table_refused(self):
        a = np.ones((h.N,3))
        with self.assertRaises(ValueError):
            h.near_design(a,a,a,np.ones(13))

    def test_frame_join_and_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for host in h.HOSTS:
                for tag,offset in zip(['A','Gn','Un','B','F','P','H','M'],[0,1,2,3,5,4,7,6]):
                    x=dict(host=host,light=tag,spp=256,spp_per_batch=64,
                           seed_sequences={'1':[1,2,3,4],'1001':[1001,1002,1003,1004]},frames={})
                    for i,k in enumerate(h.FRAMES):
                        vals={s:{m:float(i+offset) for m in h.METRICS} for s in h.SEEDS}
                        x['frames'][k]=dict(group=h.ROT[i//4],seeds=vals)
                    p=root/(host+'_'+tag+'.json')
                    p.write_text(json.dumps(x))
            out=h.score56(root)
            self.assertEqual(out['gs']['M-F']['mean'],1.)
            self.assertEqual(out['gs']['F_factorial']['interaction']['mean'],-6.)
            self.assertEqual(out['nerf']['B_factorial']['interaction']['mean'],0.)
            self.assertEqual(out['nerf']['F-P']['wins'],16)
            x['frames']['0104']['group']=90
            p.write_text(json.dumps(x))
            with self.assertRaises(ValueError):
                h.score56(root)

    def test_analytic_raw_identity(self):
        rng=np.random.default_rng(986)
        n=30
        a=np.zeros((13,3))
        a[[2,5,6,8,9]]=rng.uniform(1,2500,(5,3))
        b=a.copy()
        b[[5,9]]*=.5
        f=rng.uniform(0,2800,(13,3))
        q=rng.uniform(1e-5,2e-4,13)
        v=h.near_design(a,b,f,q)
        T=rng.random((n,13,3))
        S=rng.random((n,3))
        def I(e):
            return S+(T*e).sum(1)
        for tag,old,ratio in [('Gn',a,(q@b)/(q@a)),('Un',b,(q@a)/(q@b)),
                              ('Pcalc',a,(q@f)/(q@a)),('H',f,(q@a)/(q@f))]:
            np.testing.assert_allclose(I(v[tag]),S+ratio*(I(old)-S),rtol=1.e-13)

if __name__=='__main__':
    unittest.main()
