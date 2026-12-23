"""One bounded RGB correction per HU endpoint. No learned geometry or light."""
import numpy as np
from audit524 import need,prev,NEW,SEEDS,sig

FIT=list(NEW)
PILOT=FIT[::8]
def selection():
    frames=[]
    for g in range(4):
        ids=[f for f in prev.TRAIN if int(f)//50==g and f not in prev.CAL+prev.FRAMES+FIT]
        need(len(ids)==25,'unseen-in-fit pool')
        frames.extend(ids[(2*i+1)*len(ids)//16] for i in range(8))
    return frames
VAL=selection()
JOBS={'pilot':(123,'pilot',PILOT)}
for phase,frames in [('fit',FIT),('eval',VAL)]:
    for s in SEEDS:JOBS[phase+str(s)]=(s,phase,frames)
K=27
SIZE=4096
RIDGE=.05
LIMIT=.20
MODES=('I','P','X')
def group(f):return int(f)//50
def draws(f,phase):
    need(f in {'pilot':PILOT,'fit':FIT,'eval':VAL}[phase],'forbidden frame')
    b={'pilot':5240000,'fit':5250000,'eval':5260000}[phase]+32*int(f)
    return [b,b+16]
def pixels(f,mask):
    ids=np.flatnonzero(mask)
    need(f in FIT and len(ids)>=SIZE,'fit pixels')
    return np.sort(np.random.default_rng(524+int(f)).choice(ids,SIZE,replace=False))
def basis_axes(n,band):
    need(band.shape==(n,n,n) and band.any(),'invalid surface band')
    axes=[]
    for i in range(3):
        k=np.flatnonzero(band.any(axis=tuple(j for j in range(3) if j!=i)))
        need(k[-1]>k[0],'degenerate surface')
        v=2*((np.arange(n)-k[0])/(k[-1]-k[0])).clip(0,1)
        axes.append(np.maximum(0,1-abs(v[:,None]-np.arange(3))))
    return axes
def band_grid(sdf,n):
    if sdf.ndim==4 and sdf.shape[-1]==1:sdf=sdf[...,0]
    need(sdf.ndim==3 and len(set(sdf.shape))==1 and np.isfinite(sdf).all(),'SDF')
    threshold=max(.02,2./n)
    if sdf.shape[0]==n:return abs(sdf)<threshold
    from scipy.ndimage import map_coordinates
    t=(np.arange(n)+.5)*sdf.shape[0]/n-.5
    b=np.empty((n,n,n),bool)
    for i,u in enumerate(t):
        p=np.stack(np.broadcast_arrays(u,t[:,None],t[None,:]))
        b[i]=abs(map_coordinates(sdf,p,order=1,mode='nearest',prefilter=False))<threshold
    return b
def field(axes,beta):
    need(beta.shape==(K,3) and np.isfinite(beta).all() and np.max(abs(beta))<=1.000001,'RGB coefficients')
    # Use only local contractions. Array order z,y,x.
    x=np.tensordot(axes[2],beta.reshape(3,3,3,3),axes=(1,2))
    y=np.tensordot(axes[1],x,axes=(1,2))
    return np.einsum('zi,yxic->zyxc',axes[0],y,optimize=True)
class Grid:
    def __init__(self,rho,sdf):
        n=len(rho)
        need(rho.shape==(n,n,n,3) and np.isfinite(rho).all(),'RGB grid')
        self.rho=rho.copy()
        self.amp=np.maximum(0,np.minimum(LIMIT*rho,1-rho)).astype('f4')
        self.band=b=band_grid(sdf,n)
        self.axes=axes=basis_axes(n,b)
        vol=self.amp*b[...,None]
        w=np.einsum('zyxc,zi,yj,xk->ijkc',vol,*axes,optimize=True).reshape(K,3)
        need(np.min(w.sum(0))>0 and (w>=0).all(),'missing channel')
        self.mass=w/w.sum(0)
        self.desc=dict(band=sig(b),shape=list(rho.shape),n_band=int(b.sum()),
            original_range=[float(rho.min()),float(rho.max())],
            outside=int(((rho<0)|(rho>1)).sum()),mass=self.mass.tolist())
    def column(self,j):
        need(0<=j<K,'basis index')
        z,y,x=(ax[:,k].astype('f4') for ax,k in zip(self.axes,np.unravel_index(j,(3,3,3))))
        v=z[:,None,None]*y[None,:,None]*x[None,None,:]
        return self.rho+self.amp*v[...,None]
    def candidate(self,beta):
        beta=np.asarray(beta,float)
        need(beta.shape==(K,3) and abs((beta*self.mass).sum(0)).max()<1e-8,'changed RGB mean')
        v=self.rho+self.amp*field(self.axes,beta).astype('f4')
        delta=v-self.rho
        d=delta[self.band].mean(0,dtype=float)
        need(np.isfinite(v).all() and np.max(abs(d))<2e-7 and
             np.all(abs(delta)<=self.amp+2e-7) and np.all(v>=np.minimum(self.rho,0)-2e-7)
             and np.all(v<=np.maximum(self.rho,1)+2e-7),'volume limits')
        return v,dict(mean_shift=d.tolist(),peak=float(abs(delta).max()),sha=sig(v),
                     mean_abs_in_band=float(np.mean(abs(delta[self.band]),dtype=float)))
def center(raw,m):
    need(m.shape==raw.shape==(K,3) and np.allclose(m.sum(0),1) and np.isfinite(raw).all(),'weights')
    z=raw-(raw*m).sum(0)
    return z/np.maximum(1,abs(z).max(0))
def challenge(m):
    return center(.64*np.sin(np.arange(81).reshape(K,3)*1.239+np.array([.1,1.7,-.3])),m)
def data_arrays(y,imgs):
    a=imgs.astype(float)
    need(a.shape==(2,K+1,len(y),3) and y.shape==(len(y),3)
         and np.isfinite(a).all() and np.isfinite(y).all(),'response block')
    return a[:,0],a[:,1:]-a[:,0:1]
def closure(y,imgs,test,m):
    b,x=data_arrays(y,imgs)
    need(test.shape==b.shape and np.isfinite(test).all(),'probe')
    z=np.einsum('dkpc,kc->dpc',x,challenge(m))
    real=test-b
    den=abs(real).sum(1)
    err=abs(real-z).sum(1)
    need(den.min()>1e-7 and np.max(err/den)<=.002,('material closure',(err/np.maximum(den,1e-30)).tolist()))
    return dict(max_rel=float(np.max(err/den)),mean_response=float(abs(real).mean()))
def moments(y,imgs):
    b,x=data_arrays(y,imgs)
    w=(.05+y.astype(float).clip(0,1))**(-1.2)
    # r0*r1 gives a cross-draw objective. No prediction-dependent weights.
    a=np.concatenate([x,(b-y)[:,None]],1).transpose(0,3,1,2)
    t=(a[0]*w.T[:,None]) @ a[1].transpose(0,2,1)/len(y)
    return (t+t.transpose(0,2,1))*.5
def solve(blocks,mass,omit=None):
    need(set(blocks)==set(FIT) and omit in (0,1,2,3,None),'fit inventory')
    f=[x for x in FIT if group(x)!=omit]
    t=np.mean([blocks[k] for k in f],axis=0)
    need(t.shape==(3,K+1,K+1) and np.isfinite(t).all(),'fit statistics')
    coeff=[];cond=[];floors=[]
    for c in range(3):
        # Orthogonal projection onto the 26-dimensional zero-mean subspace.
        w=mass[:,c]
        p=np.eye(K)-np.outer(w,w)/(w@w)
        h=p@t[c,:K,:K]@p
        h=.5*(h+h.T)
        ev=np.linalg.eigvalsh(h)
        need(ev[-1]>1e-16 and np.trace(h)>0,'insufficient response')
        lam=RIDGE*np.trace(h)/(K-1)+max(0.,-ev[0])
        coeff.append(np.linalg.solve(h+lam*np.eye(K),-p@t[c,:K,K]))
        cond.append(float((ev[-1]+lam)/(ev[0]+lam)))
        floors.append(float(lam))
    raw=np.stack(coeff,1)
    # Remove roundoff along constraint normal. One radial bound per RGB channel.
    raw-=mass*((mass*raw).sum(0)/(mass*mass).sum(0))
    scale=np.maximum(1,abs(raw).max(0))
    beta=raw/scale
    b=np.vstack([beta,np.ones(3)])
    need(abs((mass*beta).sum(0)).max()<1e-9,'solution mean')
    return dict(omit=omit,fit_frames=f,beta=beta.tolist(),scale=scale.tolist(),ridge=floors,
        cond=cond,before=float(t[:,K,K].mean()),after=float(np.einsum('ic,cij,jc->',b,t,b)/3))
def fit_all(blocks,mass):
    return {'P' if i is None else 'X'+str(i):solve(blocks,mass,i) for i in [None,0,1,2,3]}
