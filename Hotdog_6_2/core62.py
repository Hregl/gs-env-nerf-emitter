"""Hotdog 6.2. CPU-only definitions. No model or image IO."""
import hashlib,json,random
from pathlib import Path
import numpy as np

BASE="e0bace89de57154d1ddf3b3690862177e9e4177e"
OUT=Path("results/hotdog_early_62")
SEEDS=(5181,5182,5183)
VAL="0004 0011 0016 0023 0025 0032 0037 0044 0054 0061 0066 0073 0075 0082 0087 0094 0104 0111 0116 0123 0125 0132 0137 0144 0154 0161 0166 0173 0175 0182 0187 0194".split()
TEST=["%04d"%i for i in range(9,190,10)]+["0198"]
TRAIN=sorted(set("%04d"%i for i in range(200))-set(TEST))
POOL=sorted(set(TRAIN)-set(VAL))
CAL="0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196".split()
# 4 views per rotation, same set across refreshes, no data-driven selection.
FIT=CAL[::2]
ARMS=("F","E")
STEPS=192
AT=(64,112,160)
K=8
BOUND=.25
ETA=.5
RIDGE=.10
PROBE=.4
TOKEN='1664ee80fa0dab7475d38f58cb63d8f7ae7b1ba30110519e0714dc826d4cace5'
def need(ok,msg):
    if not ok: raise ValueError(str(msg))
def hashb(x):return hashlib.sha256(x).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def sig(x):
    v=np.ascontiguousarray(x)
    return hashb(repr((v.shape,v.dtype.str)).encode()+v.tobytes())
def read(f):
    return json.loads(Path(f).read_text("utf-8-sig"))
def encode(d):
    return (json.dumps(d,sort_keys=True,ensure_ascii=False,indent=1,allow_nan=False)+"\n").encode("utf8")
def save(path,d):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    b=encode(d)
    if path.exists():need(path.read_bytes()==b,("immutable",path))
    else:
        with path.open("xb") as f:f.write(b)
def schedule(seed,n):
    need(seed in SEEDS and n in (3,STEPS),"schedule")
    r=random.Random(610000+seed)
    rest=[]; seq=[]
    for i in range(n):
        if len(rest)<6:
            cycle=POOL.copy();r.shuffle(cycle)
            first=[x for x in cycle if x not in rest]
            rest+=first+[x for x in cycle if x in rest]
        seq.append(rest[:6]);rest=rest[6:]
    need(all(len(set(row))==6 and set(row)<=set(POOL) for row in seq),"batch")
    return seq
def light_seeds(u,f):
    b=61000000+u*10000+32*int(f)
    return (b,b+16)
def eval_seeds(f):
    b=68000000+32*int(f)
    return (b,b+16)
def rel(a,b):
    return float(np.abs(np.asarray(a,float)-b).sum()/max(1e-12,np.abs(np.asarray(b,float)).sum()))
def finite(*xs):return all(np.isfinite(x).all() for x in xs)
def basis(center,e):
    center=np.asarray(center,float);e=np.asarray(e,float)
    need(e.shape==center.shape and e.ndim==2 and e.shape[1]==3 and len(e)>8 and finite(center,e)
         and e.min()>=0 and e.sum(0).min()>1e-10,"shell data")
    r=np.linalg.norm(center,axis=1)
    need(r.min()>1e-8,"center")
    x,y,z=(center/r[:,None]).T
    b=np.column_stack([x,y,z,2*x*y,2*y*z,2*x*z,x*x-y*y,(3*z*z-1)/2])
    need(np.linalg.matrix_rank(b)==K,"basis")
    # [row, channel, coordinate]. Bound each basis column by one.
    d=b[:,None,:]-(e.T@b/e.sum(0)[:,None])[None,:,:]
    d/=np.maximum(np.abs(d).max(0),1e-12)[None,:,:]
    need(np.max(np.abs(np.einsum("nc,nck->ck",e,d)/e.sum(0)[:,None]))<1e-10,"gauge")
    return d
def gains(B,t):
    t=np.asarray(t,float)
    need(t.shape==(3,K) and finite(t),"coefficients")
    return np.einsum("nck,ck->nc",B,t)
def emission(e,B,t,probe=False):
    s=gains(B,t)
    need(np.abs(s).max() <= (PROBE if probe else BOUND)+1e-10,"gain bound")
    e1=e*(1+s)
    need(finite(e1) and e1.min()>=0 and np.max(abs(e1.sum(0)/e.sum(0)-1))<1e-9,"RGB sum")
    return e1
def moment(x,y,w):
    """x [2,pixels,3,9]. Column zero is fixed HU, others are HU+0.4 basis renders."""
    x=np.asarray(x,float);y=np.asarray(y,float);w=np.asarray(w,float)
    need(x.shape==(2,len(y),3,K+1) and y.shape==w.shape==(len(y),3)
         and len(y)>0 and w.min()>=0 and finite(x,y,w),"block")
    Z=np.concatenate([(x[:,:,:,1:]-x[:,:,:,:1])/PROBE,(x[:,:,:,0]-y)[...,None]],axis=3)
    Z=Z.transpose(0,2,1,3)
    a=Z[0].transpose(0,2,1)@(Z[1]*w.T[:,:,None])
    return .5*(a+a.transpose(0,2,1))
def solve(M,B,current):
    m=np.asarray(M,float)
    need(m.shape==(3,9,9) and finite(m) and np.allclose(m,m.transpose(0,2,1),rtol=0,atol=1e-12),"moments")
    current=np.asarray(current,float)
    need(np.abs(gains(B,current)).max()<=BOUND+1e-10,"prior bounds")
    t=np.empty((3,K)); log=[]
    for c in range(3):
        H=m[c,:K,:K];g=m[c,:K,K]
        ev=np.linalg.eigvalsh(H)
        scale=max(np.trace(H)/K,1e-12)
        lam=RIDGE*scale+max(0.,-ev[0])
        target=np.linalg.solve(H+lam*np.eye(K),-g)
        mx=float(abs(B[:,c,:]@target).max())
        target*=min(1.,BOUND/max(mx,1e-30))
        t[c]=(1-ETA)*current[c]+ETA*target
        log.append(dict(eig=ev.tolist(),ridge=float(lam),unbounded_peak=mx,
                        scaled=bool(mx>BOUND),grad_norm=float(np.linalg.norm(2*(H@current[c]+g)))))
    need(finite(t) and abs(gains(B,t)).max()<=BOUND+1e-10,"invalid update")
    return t,log
def probe_mix():
    a=np.random.default_rng(6101).uniform(-1,1,(3,K))
    return .23*a/np.abs(a).sum(1)[:,None]
def predicted(x,t):
    return x[...,0]+np.einsum("...ck,ck->...c",(x[...,1:]-x[...,:1])/PROBE,t)
def srgb(a):
    a=np.clip(np.asarray(a,float),0,1)
    return np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)
def scores(x,y,fg,bg):
    need(x.shape==y.shape and fg.shape==bg.shape==x.shape[:2] and x.shape[2]==3
         and fg.dtype==bg.dtype==np.bool_ and fg.any() and bg.any() and not (fg&bg).any() and finite(x,y),"pixels")
    d=srgb(x)-srgb(y)
    mse=lambda a:float(np.mean(a*a))
    db=lambda a:float(-10*np.log10(max(a,1e-30)))
    return dict(psnr=db(mse(d[fg])),mae=float(np.abs(d[fg]).mean()),bg=db(mse(d[bg])),
                mse=mse(d[fg]),linear=mse((x.astype(float)-y)[fg]))


def choose(arm,first,proposal,prior):
    """The initial proposal uses eta=.5 from zero. Use the clipped target once."""
    a=np.asarray(proposal,float);b=np.asarray(prior,float)
    need(arm in ARMS and a.shape==b.shape==(3,K) and finite(a,b),"invalid light state")
    if first:need(not b.any(),"nonzero initial offset")
    if arm=="F":
        need(not b.any(),"F drift")
        return b.copy()
    return a/ETA if first else b.copy()
