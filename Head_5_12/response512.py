"""§5.12 response primitives for fixed J. NumPy/SciPy, PyTorch only inside hit_alpha.
Use per-batch counts for the WHOLE film, then pass aligned selected samples in chunks.
No neural radiance or held-out score enters this module.
"""
import numpy as np
from scipy import sparse as sp
from audit512 import TRAIN,need
NS=4605
N=4618
C0=0.28209479177387814
CAP=(4096,2048,2048,2048)

def pick(frame,fg):
    """Group 0/1/2/3 = BG far, BG inner band, FG inner band, FG interior."""
    from scipy.ndimage import binary_dilation,binary_erosion
    fg=np.asarray(fg)
    need(frame in TRAIN and fg.dtype==np.bool_ and fg.shape==(512,512),'training mask')
    s=np.ones((5,5),bool)
    core=binary_erosion(fg,s,border_value=1)
    outer=binary_dilation(fg,s,border_value=0)
    masks=[~outer,outer&~fg,fg&~core,core]
    rng=np.random.default_rng(512000+int(frame))
    px=[]; g=[]
    for k,(m,n) in enumerate(zip(masks,CAP)):
        p=np.flatnonzero(m)
        if len(p)>n:p=np.sort(rng.choice(p,n,replace=False))
        px.append(p)
        g.append(np.full(len(p),k,dtype=np.uint8))
    return np.concatenate(px),np.concatenate(g)

def hit_alpha(qc,o,d,aux,cfg):
    """Optional local adapter to §5.3 shell_cuda. Call with actual post-fallback aux."""
    import torch
    with torch.no_grad():
        need(o.dtype==d.dtype==torch.float64 and qc.n_s==NS,'use f64 Head')
        v=aux['valid'].bool()
        i=aux['ids'].long().masked_fill(~v,0)
        b=qc.bf
        a=b._density_alpha(o,d,b.centers[i],b.sigma2[i],b.opac[i],cfg.alpha_clamp)
        return tuple(t.detach().cpu().numpy() for t in (i,v,a))

def weights(ids,valid,alpha,cutoff):
    """Return shell-only emission derivatives. A masked near hit STILL consumes beta."""
    i,v,a=map(np.asarray,(ids,valid,alpha))
    need(i.ndim==2 and i.shape[1]==2 and i.shape==v.shape==a.shape,'hit shape')
    need(i.dtype.kind in 'iu' and v.dtype==np.bool_ and 0<=cutoff<1,'hit type')
    need(not np.any(v&((i<0)|(i>=N))) and not np.any(v[:,1]&(~v[:,0]|(i[:,0]==i[:,1]))),'id/order')
    a=np.where(v,a,0.).astype(np.float64)
    need(np.isfinite(a).all() and (a>=0).all() and (a<=1).all(),'alpha')
    trans=1.-a[:,0]
    a[:,1]*=np.where(trans>cutoff,trans,0)
    return np.where(v&(i<NS),a,0.)

def assemble(nrow,local,ids,w,pre,denom,nb=4):
    """Return 3 CSR blocks to SUM over all chunks and 4 batches. denom is counts_b[pix]."""
    p,i,w,t,z=map(np.asarray,(local,ids,w,pre,denom))
    n=len(p)
    need(p.shape==(n,) and i.shape==w.shape==(n,2) and t.shape==(n,3) and z.shape==(n,),'sample dimensions')
    need(p.dtype.kind in 'iu' and (p>=0).all() and (p<nrow).all() and nb>0,'pixel id')
    need((z>0).all() and np.isfinite(z).all() and np.isfinite(t).all() and
         np.isfinite(w).all() and (w>=0).all() and (w<=1).all(),'film')
    row,slot=np.nonzero(w)
    j=i[row,slot]
    need(i.dtype.kind in 'iu' and (j>=0).all() and (j<NS).all(),'shell id')
    factor=w[row,slot]/(z[row].astype(float)*nb)
    out=[]
    for c in range(3):
        a=sp.coo_matrix((factor*t[row,c],(p[row],j)),shape=(nrow,NS),dtype=float).tocsr()
        a.eliminate_zeros()
        out.append(a)
    return out

def save_block(folder,frame,seed,fg,jraw,obs,mat):
    """All pixels selected by pick(), in its order. One file per frame and response seed."""
    from pathlib import Path
    need(seed in (2001,3001),'response seed')
    pix,g=pick(frame,fg)
    dat=dict(frame=frame,seed=seed,host='gs',pix=pix,group=g)
    for k,x in [('J',jraw),('gt',obs)]:
        a=np.asarray(x)
        need(a.shape==(512,512,3) and a.dtype in (np.float32,np.float64),'RGB linear')
        dat[k]=a.reshape(-1,3)[pix].astype(float)
    need(len(mat)==3,'RGB matrices')
    for c,v in enumerate(mat):
        a=v.tocsr().astype(float)
        a.sum_duplicates()
        a.eliminate_zeros()
        need(a.shape==(len(pix),NS) and np.isfinite(a.data).all(),'matrix')
        for key in ['indices','indptr','data']:dat[key+str(c)]=getattr(a,key)
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    np.savez(folder/f'{frame}_{seed}.npz',**dat)

def encode_sh(sh,e):
    """Returns an edited NumPy copy. Near, higher SH and unchanged shell bits stay intact."""
    sh=np.asarray(sh); e=np.asarray(e)
    need(sh.ndim==3 and sh.shape[0]==N and sh.shape[2]==3 and sh.shape[1]>=1 and
         sh.dtype in (np.float32,np.float64) and np.isfinite(sh).all(),'DC array')
    need(e.shape==(NS,3) and (e>=0).all() and np.isfinite(e).all(),'radiance')
    out=sh.copy()
    old=np.maximum(.5+C0*sh[:NS,0,:].astype(float),0.)
    diff=e!=old
    out[:NS,0,:][diff]=((e[diff]-.5)/C0).astype(sh.dtype)
    new=np.maximum(.5+C0*out[:NS,0,:].astype(float),0.)
    np.testing.assert_allclose(new,e,atol=2e-7,rtol=2e-7)
    return out

def routes(inside,obj,ids,w,pre):
    """Diagnostic masks for rows already compressed to active. No dependence on N values."""
    i,o,ids,w,t=map(np.asarray,(inside,obj,ids,w,pre))
    n=len(i)
    need(i.shape==o.shape==(n,) and o.dtype==i.dtype==np.bool_,'row flags')
    need(w.shape==ids.shape==(n,2) and t.shape==(n,3) and np.isfinite(w).all()
         and np.isfinite(t).all() and (w>=0).all() and (w<=1).all(),'transport')
    need(not (((ids<0)|(ids>=NS))&(w>0)).any(),'weight on non-shell')
    C=~o&~i
    touch=(w>0).any(1)&(t!=0).any(1)
    return dict(CT=C&touch,CZ=C&~touch,UC=~o,UO=o)
