"""Fold isolation, fitting and tabulation for local response blocks, no image access."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
from pathlib import Path
import argparse
import numpy as np
from audit59 import CALIB,LIGHT,write,require
from fit59 import fit,base,loss,energy,combine,finite

def load(file):
    with np.load(file,allow_pickle=False) as x:
        names=[str(s) for s in x["frames"].tolist()]
        require(len(names)==32 and set(names)==set(CALIB),"only the fixed 32 calibration stems")
        idx=np.array([names.index(s) for s in CALIB])
        require(str(x['light_sha256'].item())==LIGHT and str(x['host'].item())=='gs','fit inputs')
        require(x['groups'].shape==(32,) and np.array_equal(x['groups'][idx],np.repeat([0,90,180,270],8)),'group map')
        require(np.array_equal(x['seeds'],[2001,3001]),'response seeds')
        e=finite(x['e0'],(13,3))
        q=finite(x['q'],(32,13,4))[idx]
        require((q>=0).all(),'negative q')
        z=finite(x['blocks'],(2,32,3,3,53,53))[:,idx]
        mask=x['present'][idx]
        require(mask.dtype==bool and mask.shape==(32,3) and mask[:,0].all(),'present')
        return e,q,z,mask

def mk(z,m,which,k):
    parts=[[z[k,i,j] if m[i,j] else None for i in np.flatnonzero(which)] for j in range(3)]
    return combine(*parts)

def run(file):
    e,q,z,m=load(file)
    out={"frames":CALIB,"folds":{}}
    for g in range(4):
        val=np.arange(32)//8==g
        tr=~val
        Q=q[tr].mean(0)
        models,diag=fit(mk(z,m,tr,0),e,Q)
        models['A']=base(e)
        scores={}
        for k in (0,1):
            M=mk(z,m,val,k)
            G=z[k,val,0].mean(0)
            scores[str([2001,3001][k])]={n:dict(combined=loss(M,c,e),fg=loss(G,c,e),
                heldout_energy_ratio=(energy(q[val].mean(0),c)/energy(q[val].mean(0),models['A'])).tolist())
                for n,c in models.items()}
        out["folds"][str(90*g)]={"scores":scores,"diagnostics":diag}
    Q=q.mean(0)
    full=np.ones(32,bool)
    model,stats=fit(mk(z,m,full,0),e,Q)
    model2,_=fit(mk(z,m,full,1),e,Q)
    out["full"]={"diagnostics":stats,
        "energy":{tag:energy(Q,c).tolist() for tag,c in dict(A=base(e),**model).items()},
        "independent_refit_rel_L2":{k:float(np.linalg.norm(c-model2[k])/np.linalg.norm(c)) for k,c in model.items()}}
    return out,dict(A=base(e),**model)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--blocks',required=True)
    p.add_argument('--outdir',required=True,type=Path)
    args=p.parse_args()
    rep,models=run(args.blocks)
    args.outdir.mkdir(parents=True,exist_ok=True)
    write(args.outdir/'fit59.json',rep)
    np.savez(args.outdir/'coeff59.npz',**models)
    print(rep["full"]["energy"])
