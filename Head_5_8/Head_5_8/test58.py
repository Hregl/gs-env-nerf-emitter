"""Run with python test58.py in the extracted directory."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from audit58 import FRAMES,HOSTS,SEEDS,load_scores,read,variance_rows
from rays58 import Ledger,along,rel_l1
from score58 import SPP,COLUMNS,score,two_seed


def dummy(h,tag,spp):
    value,clock={"A256":(28,1),"O256":(30,12),"A1024":(29.5,4),
                 "O1024":(30.5,45),"A4096":(31,16),"N256":(30,52)}[tag]
    x = dict(host=h,mode="eval",light=tag,spp=spp,spp_per_batch=64,seeds=SEEDS,
             seed_sequences={str(s):list(range(s,s+spp//64)) for s in SEEDS},frames={})
    for i,f in enumerate(FRAMES):
        y = dict(file=f,group=90*(i//4),seeds={})
        for s in SEEDS:
            r = dict.fromkeys(COLUMNS,0.01)
            r.update(psnr=value+i/10+(s==1)*0.1,wall_s=clock)
            y["seeds"][str(s)]=r
        x["frames"][f]=y
    return x


class Test58(unittest.TestCase):
    def test_variance(self):
        z = np.zeros((2,2,3))
        r = two_seed(z+2,z-1,z,np.ones((2,2),bool))
        self.assertEqual((r["variance"],r["cross_residual"],r["mean_single_seed_mse"]),(4.5,-2,2.5))
        with self.assertRaises(ValueError):
            two_seed(z,z,z,np.zeros((2,2),bool))
        d = dict(r,frames=[dict(r,frame=f) for f in FRAMES],variance_share=1.8)
        self.assertEqual(variance_rows(d).shape,(16,3))

    def test_line(self):
        p = np.ones((4,3))
        d = np.tile([0.,0.,1.],(4,1))
        t = np.arange(1.,5.)
        np.testing.assert_allclose(along(p,d,t,1.02)+1.02*t[:,None]*d,p)
        with self.assertRaises(AssertionError):
            along(p,d*2,t,1)

    def test_zero(self):
        z=np.zeros((2,3))
        self.assertIsNone(rel_l1(z,z+1)["all"])
        self.assertEqual(rel_l1(z+1,z+1.5,np.array([0,5]))["all"],0.5)
        self.assertIsNone(Ledger().report()["transport"]["Y_N_over_A"])

    def test_transport(self):
        u=np.ones((4,3))
        flags=np.ones(4,bool)
        p=[u,u*np.array([1,5,0,300])[:,None],u*np.array([1,0,2,10])[:,None],
           flags,flags,np.array([1,1,1,0],bool)]
        a,b=Ledger(),Ledger()
        a.add(*p)
        for k in (slice(0,1),slice(1,None)):
            b.add(*(x[k] for x in p))
        self.assertEqual(a.report(),b.report())
        self.assertEqual(a.report()["count"]["N_over_A"],[2]*3)
        self.assertEqual(a.report()["transport"]["N_over_A"],[1/3]*3)
        with self.assertRaises(ValueError):
            a.add(*p[:-1],np.array([True]))

    def test_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for h in HOSTS:
                for k,n in SPP.items():
                    (root/(h+"_"+k+".json")).write_text(json.dumps(dummy(h,k,n)),encoding="utf8")
            out=score(root)
            for z in out.values():
                self.assertAlmostEqual(z["gap_shrink"]["mean"]["psnr"],1.)
                self.assertAlmostEqual(z["shrink_fraction"],.5)
                self.assertEqual(z["N256_over_A_time"]["A4096"],3.25)
            p=root/"gs_A256.json"
            x=read(p)
            x["seed_sequences"]["1"]=[1,2,3,3]
            p.write_text(json.dumps(x),encoding="utf8")
            with self.assertRaises(ValueError):
                load_scores(p,"gs","A256")
            p.write_text('{"k":1,"k":2}',encoding="utf8")
            with self.assertRaises(ValueError):
                read(p)


if __name__=="__main__":
    unittest.main(verbosity=2)
