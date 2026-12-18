"""Fixed response regression. Only accepts 32 GS training frames and J shell e0.
No dual-host input, no GT from the 16 internal frames, no NeRF labels.
"""
import argparse,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy import sparse as sp
from audit512 import TRAIN,need,dump
from response512 import NS,CAP

ARMS=('SL','SB','SF','SU')
RIDGE=1.e-4
def row_scale(group,frame,arm):
    """Equal frames, equal present strata within that frame. Total squared weight 1."""
    group,frame=map(np.asarray,(group,frame))
    need(arm in ARMS and group.shape==frame.shape and group.ndim==1 and np.isin(group,range(4)).all(),'strata')
    keep=np.isin(group,{'SB':[0,1],'SF':[2,3]}.get(arm,[0,1,2,3]))
    out=np.zeros(len(group))
    for f in np.unique(frame):
        sel=(frame==f)&keep
        u,n=np.unique(group[sel],return_counts=True)
        need(len(n)>0,('empty objective',f,arm))
        for g,count in zip(u,n):out[sel&(group==g)]=1/(len(n)*count)
    return np.sqrt(out/out.sum())

def proxy_slope(j,y):
    # Frozen derivative at midpoint, bounded in deep shadows and smoothly downweighted in HDR.
    mid=np.maximum(.01,(j+y)*.5)
    return (1.055/2.4)*np.minimum(mid,1.)**(1./2.4-1)/np.maximum(mid,1.)

def solve(A,j,y,e,group,frame,arm):
    """One channel. Delta e = s*x. The full shell scaling control has one gain per channel."""
    j,y,e=map(lambda v:np.asarray(v,dtype=float),(j,y,e))
    need(A.shape==(len(j),len(e)) and j.shape==y.shape==group.shape==frame.shape and e.ndim==1,'design')
    need(all(np.isfinite(x).all() for x in [j,y,e,A.data]) and (e>=0).all(),'nonfinite/radiance')
    s=e+max(float(np.median(e[e>0])) if (e>0).any() else 0.,1e-4)
    r=row_scale(group,frame,arm)*proxy_slope(j,y)
    b=(y-j)*r
    M=A.multiply(r[:,None]).multiply(s).tocsr()
    M.eliminate_zeros()
    lam=RIDGE/len(e)
    x0=e/s
    gain=None
    if arm=='SL':
        v=M@x0
        den=v@v+lam*(x0@x0)
        g=float(np.clip((v@b)/den,-1.,1.)) if den>0 else 0.
        gain=1.+g
        x=x0*g
        pg=abs(g-np.clip(g-(den*g-v@b)/max(den,1e-30),-1.,1.))
        nit=0
        active=np.ones(len(e),bool)
    else:
        # right diagonal preconditioner and bounds in preconditioned coordinates
        norm=np.sqrt(np.asarray(M.multiply(M).sum(axis=0)).ravel()+lam)
        lo=-x0*norm
        hi=norm
        P=M.multiply(1./norm).tocsr()
        active=np.bincount(P.indices,minlength=len(e))>0
        def fun(z):
            err=P@z-b
            x=z/norm
            return .5*(err@err+lam*(x@x)),P.T@err+lam*x/norm
        res=minimize(fun,np.zeros_like(e),jac=True,bounds=list(zip(lo,hi)),method='L-BFGS-B',
                     options=dict(maxiter=2000,maxls=50,ftol=1.e-15,gtol=1.e-9,maxcor=12))
        z=res.x
        pg=float(np.max(np.abs(z-np.clip(z-fun(z)[1],lo,hi))))
        need(res.success and pg<=1.e-6,('solver',str(res.message),pg))
        x=z/norm
        nit=int(res.nit)
        need((x[~active]==0).all(),'unseen changed')
    sol=np.maximum(0.,e+s*x)
    err=M@x-b
    after=float(err@err+lam*(x@x))
    need(after<=float(b@b)+1e-11 and pg<=1.e-6 and np.isfinite(sol).all(),'optimality')
    return sol,dict(gain=gain,iters=nit,pg=float(pg),rows=len(b),active=int(active.sum()),cost_J=float(b@b),
                    cost_after=after,fit=float(err@err),penalty=float(lam*(x@x)),
                    at_upper=int((x>1-1.e-6).sum()),at_zero=int((sol<=1e-9).sum()),
                    changed=int((np.abs(sol-e)>1.e-9).sum()),max_abs=float(np.max(np.abs(sol-e))))
def read_channel(folder,c):
    mats=[]; g=[]; j=[]; y=[]; f=[]
    for k,frame in enumerate(TRAIN):
        for seed in (2001,3001):
            p=folder/f'{frame}_{seed}.npz'
            with np.load(p,allow_pickle=False) as z:
                need(str(z['frame'])==frame and int(z['seed'])==seed and str(z['host'])=='gs',p)
                px,group,gt,raw=z['pix'],z['group'],z['gt'],z['J']
                n=len(px)
                need(len(np.unique(px))==n and px.dtype.kind in 'iu' and 0<=px.min() and px.max()<512**2 and
                    group.shape==(n,) and group.dtype.kind in 'iu' and np.isin(group,range(4)).all() and
                    (np.bincount(group.astype(int),minlength=4)<=np.array(CAP)).all() and
                    gt.shape==raw.shape==(n,3),p)
                if seed==2001: ref=px,group,gt
                else:
                    for a,t in zip(ref,(px,group,gt)):need(np.array_equal(a,t),('GT/selection mismatch',p))
                a=sp.csr_matrix(tuple(z[b+str(c)] for b in ('data','indices','indptr')),shape=(n,NS))
                a.check_format(full_check=True)
                need(a.dtype==np.float64 and a.has_canonical_format,p)
                mats.append(a)
                g.append(group); f.append(np.full(n,k)); j.append(raw[:,c]); y.append(gt[:,c])
    return (sp.vstack(mats,format='csr'),np.concatenate(j),np.concatenate(y),np.concatenate(g),np.concatenate(f))
def fit(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    e=np.load(folder/'e0.npy',allow_pickle=False)
    need(e.shape==(NS,3) and e.dtype==np.float64,'e0 must be 4605 x 3 float64')
    sol={a:np.zeros_like(e) for a in ARMS}
    report={a:[] for a in ARMS}
    for c in range(3):
        W,j,y,group,frame=read_channel(folder,c)
        for arm in ARMS:
            sol[arm][:,c],info=solve(W,j,y,e[:,c],group,frame,arm)
            report[arm].append(info)
            print(arm,c,info,flush=True)
        need(report["SU"][-1]["cost_after"]<=report["SL"][-1]["cost_after"]+1e-10,("nested level check",c))
        del W
    for arm,x in sol.items(): np.save(out/(arm+'.npy'),x,allow_pickle=False)
    hashes={a:hashlib.sha256(x.tobytes()).hexdigest() for a,x in dict(sol,e0=e).items()}
    dump(out/'fit512.json',dict(ridge=RIDGE,train=TRAIN,hash_c_order=hashes,info=report))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--blocks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    fit(a.blocks,a.out)
