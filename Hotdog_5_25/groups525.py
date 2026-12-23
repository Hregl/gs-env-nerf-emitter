"""Endpoint-shared near-emitter changes with one matched transported-luminance constraint."""
import numpy as np
from audit525 import need,sc,prev,SEEDS,m24,rel

def split():
    excluded=set(prev.CAL+prev.FRAMES+m24.FIT+m24.VAL)
    a=[];b=[]
    for g in range(4):
        left=[f for f in prev.TRAIN if int(f)//50==g and f not in excluded]
        need(len(left)==17,'split sizes')
        a+=left[::2];b+=left[1::2]
    return a,b
FIT,VAL=split()
PILOT=['0003','0053','0103','0160']
JOBS={'pilot':(123,'pilot',PILOT),'fit':(123,'fit',FIT)}
JOBS.update({'eval'+str(s):(s,'eval',VAL) for s in SEEDS})
K=8
NPIX=4096
PENALTY=.01
Y=np.array([.2126,.7152,.0722])
TRIAL=np.array([.69,1.19,.76,1.32,1.11,.83,1.39,.62])
TRAIN_NAMES=['I','S']+['L'+str(i) for i in range(K)]+['probe']
EVAL_NAMES=['I','T','B','S']
def bases(f,stage):
    need(f in {'pilot':PILOT,'fit':FIT,'eval':VAL}[stage],'frame')
    j={'pilot':52500000,'fit':52510000,'eval':52520000}[stage]+32*int(f)
    return [j,j+16]
def pixels(f,fg):
    ids=np.flatnonzero(fg)
    need(len(ids)>=NPIX and f in FIT+PILOT,'fit mask')
    return np.sort(np.random.default_rng(525000+int(f)).choice(ids,NPIX,replace=False))
def modes(stage,lock=None):
    v={'I':np.ones(K),'S':np.zeros(K)}
    if stage=='eval':
        t=np.array(lock['T'],float);b=np.array(lock['B'],float)
        q=np.array(lock['q'],float)
        need(t.shape==b.shape==q.shape==(K,) and np.ptp(t)<=1e-10 and q.min()>=0 and
             abs(q.sum()-1)<1e-8 and abs(q@(b-t))<=1e-8 and np.abs(np.r_[t,b]-1).max()<=.50000001,'locked gains')
        v.update(T=t,B=b)
    else:
        need(stage in ('pilot','fit') and lock is None,'no fit gains')
        v.update({'L'+str(i):r for i,r in enumerate(np.eye(K))})
        v['probe']=TRIAL.copy()
    return v
def regroup(c,g,x):
    c=np.asarray(c);g=np.asarray(g);x=np.asarray(x)
    need(c.shape==(57,4,3) and np.min(c)>=0 and np.isfinite(c).all(),'direction')
    need(g.shape==(57,) and g.dtype.kind in 'ui' and set(g)==set(range(K)) and x.shape==(K,) and
        np.min(x)>=0 and np.max(x)<=1.50000001 and np.isfinite(x).all(),'group gains')
    return np.ascontiguousarray(c*x[g,None,None],dtype=np.float64)
def check_fit(y,blocks):
    # Arrays [draw, plane, pixel, channel], I, S, L0..L7, independent challenge.
    need(y.shape==(len(y),3) and blocks.shape==(2,K+3,len(y),3)
        and np.isfinite(y).all() and np.isfinite(blocks).all(),'response shape')
    a=blocks.astype(float)
    i,s,h=a[:,0],a[:,1],a[:,-1]
    u=a[:,2:-1]-s[:,None]
    pred=s+u.sum(1);predh=s+np.einsum('dgpc,g->dpc',u,TRIAL)
    err=max(rel(pred,i),rel(predh,h))
    norm=float(abs(i-s).sum())
    diff=float(max(abs(pred-i).sum(),abs(predh-h).sum()))
    need(err<=1e-5 and diff<=1e-4*norm+1e-6*abs(i).sum(),'superposition')
    return i,u,dict(rel=err,den=norm,diff=diff)
def data(records):
    need(set(records)==set(FIT),'wrong fitting cameras')
    xs=[];rs=[];ys=[];rnorm=0.;derr=0.
    for f in FIT:
        y,b=records[f]
        i,u,t=check_fit(y,b)
        rnorm+=t['den'];derr+=t['diff']
        # Keep draws separate. Each frame contributes the same count.
        xs.append(u.transpose(0,2,3,1));rs.append(i);ys.append(y)
    need(rnorm>0 and derr/rnorm<=1e-4,'no usable responses')
    x=np.array(xs);base=np.array(rs);gt=sc.srgb(np.array(ys,dtype=float))[:,None]
    need(x.ndim==5 and x.shape[2]==base.shape[2] and x.shape[-2:]==(3,8),'axes')
    raw=np.einsum('fdpcg,c->g',x,Y,optimize=True)
    need(raw.sum()>0 and raw.min()>=-1e-6*raw.sum(),'invalid group signal')
    mass=np.maximum(raw,0);mass/=mass.sum()
    return x,base,gt,mass,float(derr/rnorm)
def obj(g,x,base,gt):
    # Average log per-camera sRGB MSE. The renderer is linear in emission before the sRGB curve.
    p=base+np.einsum('...g,g->...',x,g-1)
    y=sc.srgb(p)
    r=y-gt
    err=np.mean(r**2,axis=(2,3))+1e-10
    slope=np.where(p<=.0031308,12.92,(1.055/2.4)*np.maximum(p,.0031308)**(1/2.4-1))
    slope[(p<=0)|(p>=1)]=0.
    der=(2./p.size)*r*slope/err[...,None,None]
    v=der.ravel()@x.reshape(-1,K)
    return float(np.log(err).mean()+PENALTY*np.mean((g-1)**2)),v+2*PENALTY*(g-1)/K
def solve(records):
    from scipy.optimize import minimize
    x,base,gt,q,err=data(records)
    def fn(g):return obj(g,x,base,gt)
    def tied(t):
        loss,v=fn(np.full(K,t[0]))
        return loss,np.array([v.sum()])
    cfg=dict(method='SLSQP',jac=True,options=dict(ftol=1e-10,maxiter=200))
    rt=minimize(tied,[1.],bounds=[(.5,1.5)],**cfg)
    need(rt.success and np.isfinite(rt.fun),('tied solver',rt.message))
    t=np.full(K,float(rt.x[0]))
    rb=minimize(fn,t.copy(),bounds=[(.5,1.5)]*K,
                constraints=[dict(type='eq',fun=lambda g:float(q@(g-t)),jac=lambda g:q)],**cfg)
    need(rb.success and np.isfinite(rb.fun),('group solver',rb.message))
    b=rb.x
    orig=fn(np.ones(8))[0]
    need(rb.fun<=rt.fun+1e-8 and rt.fun<=orig+1e-8,'worse training objective')
    gram=x.reshape(-1,K).T@x.reshape(-1,K)
    sv=np.sqrt(np.maximum(0,np.linalg.eigvalsh(gram)[::-1]))
    need(sv[0]>0,'zero sensitivity')
    v=dict(T=t.tolist(),B=b.tolist(),q=q.tolist(),closure=err,
           mass_mismatch=float(q@(b-t)),bounds=[.5,1.5],penalty=PENALTY,
           objective=dict(I=orig,T=float(rt.fun),B=float(rb.fun)),iterations=[int(rt.nit),int(rb.nit)],
           sv_relative=(sv/sv[0]).tolist(),effective_rank=int((sv>sv[0]*.01).sum()),
           relative_shape_rms=float(np.sqrt(max(0.,(b-t)@gram@(b-t))/max(gram.sum(),1e-30))))
    modes('eval',v)
    return v
def verify_eval(img,t):
    need(set(img)==set(EVAL_NAMES),'conditions')
    i=img['I'].astype(float);s=img['S'].astype(float)
    need(all(np.isfinite(a).all() and a.shape==i.shape for a in img.values()),'eval shapes')
    err=rel(s+t*(i-s),img['T'])
    need(err<=1e-5,('tied closure',err))
    return err
