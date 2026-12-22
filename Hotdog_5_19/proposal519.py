"""64-lobe proposal only. No learned values, no HR images or camera labels."""
import numpy as np
from audit519 import require,digest
def sphere(n):
    i=np.arange(n,dtype=float)
    z=1-2*(i+.5)/n
    r=np.sqrt(1-z*z)
    t=np.pi*(3-np.sqrt(5))*i
    return np.stack([np.cos(t)*r,np.sin(t)*r,z],1)
def mi_pos(c,s):
    return .5+np.asarray(c)[:,[1,2,0]]/(2*s)
def check(p):
    c,w,t=[np.asarray(p[k]) for k in ('position','weight','std')]
    require(c.shape==(64,3) and w.shape==t.shape==(64,),'proposal shape')
    require(np.isfinite(c).all() and np.isfinite(t).all() and np.isfinite(w).all() and
            (w>=0).all() and w.sum()>0 and np.min(t)>0,'invalid proposal')
    return c,w,t
def token(p):
    return digest(b''.join(np.ascontiguousarray(x,dtype='<f4').tobytes() for x in check(p)))
def fit(pos,sig,mass,scale):
    """Deterministic weighted angular Lloyd iterations. Depth informs assignments.
    Input mass is an integrated contribution proxy, not physical emitter power.
    """
    pos,sig,mass=[np.asarray(x,dtype=float) for x in (pos,sig,mass)]
    require(pos.shape==(len(mass),3) and sig.shape==mass.shape==(len(pos),)
            and scale>0 and (mass>=0).all() and (sig>0).all() and np.isfinite(pos).all()
            and np.isfinite(sig).all() and np.isfinite(mass).all(),'input')
    mask=mass>0
    require(mask.sum()>=63,'insufficient active rows')
    m=mass[mask]/mass.sum()
    r=np.linalg.norm(pos[mask],axis=1)
    require(np.min(r)>1e-5,'invalid radius')
    u=pos[mask]/r[:,None]
    z=np.column_stack((u,.30*np.log(r)))
    def distance(v):
        return ((z-v)**2).sum(1)
    centers=[z[m.argmax()]]
    d=distance(centers[0])
    for _ in range(62):
        j=(d*m).argmax()
        require(d[j]>1e-20,'duplicate active directions')
        centers.append(z[j])
        d=np.minimum(d,distance(z[j]))
    c=np.array(centers)
    for _ in range(12):
        lab=np.argmin(np.stack([distance(v) for v in c]),axis=0)
        for j in range(63):
            sel=lab==j
            if sel.any(): c[j]=np.average(z[sel],axis=0,weights=m[sel])
    x=[]; w=[]; sd=[]
    for j in range(63):
        sel=lab==j
        if not sel.any():continue
        def avg(a):return np.average(a[sel],axis=0,weights=m[sel])
        v=avg(u)
        center=v/max(np.linalg.norm(v),1e-30)
        radius=avg(r)
        # For a small angle vMF, per-coordinate variance is 1/kappa.
        var=avg(np.maximum(0,1-u@center)+(sig[mask]/r)**2)
        var=float(np.clip(var,.012**2,.8**2))
        x.append(mi_pos((center*radius)[None],scale)[0])
        sd.append(np.sqrt((radius/(2*scale))*var))
        w.append(.95*m[sel].sum())
    # Split the broad component in case of a vanishing cell. Total = 5%.
    n=64-len(w)
    for _ in range(n):
        x.append([.5,.5,10.5])
        sd.append(np.sqrt(10/.05))
        w.append(.05/n)
    data=dict(position=np.asarray(x,'f'),weight=np.asarray(w,'f'),std=np.asarray(sd,'f'))
    check(data)
    require(abs(data['weight'].sum()-1)<2e-6,'weight normalization')
    return data
def pdf(p,origin,dirs):
    c,w,sd=check(p)
    v=c.astype(float)-np.asarray(origin,float)
    r=np.linalg.norm(v,axis=1)
    require(r.min()>0,'proposal center')
    k=r/(sd.astype(float)**2)
    ct=np.minimum(1,np.asarray(dirs,float)@(v/r[:,None]).T)
    y=k/(-2*np.pi*np.expm1(-2*k))
    return (np.exp((ct-1)*k)*y)@(w.astype(float)/np.sum(w,dtype=float))
def quadrature(qc,cfg,scale):
    """Sum exact two-hit forward contributions per row before any vMF fitting."""
    import torch
    cpu=lambda t:t.detach().cpu().numpy()
    t=qc.bf
    pos=cpu(t.centers)
    sigma=cpu(t.sigma2).reshape(-1)**.5
    require(len(pos)==4608 and qc.near_min==4551 and qc.keep_all and qc._dir is not None,'HU required')
    mass=np.zeros(len(pos))
    direc=torch.tensor(sphere(65536),device=t.centers.device,dtype=torch.float64).contiguous()
    geom=np.r_[np.zeros((1,3)),.2*np.eye(3),-.2*np.eye(3)]
    stats=[]
    with torch.no_grad():
        for base in geom:
            o=torch.as_tensor(base,device=direc.device,dtype=direc.dtype).expand_as(direc).contiguous()
            rgb,a=qc.forward(o,direc,cfg)
            i,v=a['ids'],a['valid']
            require(a['keep'].all().item(),'boundary not keep-all')
            # Removing the second hit cannot alter the first contribution.
            valid=v.clone()
            valid[:,1]=False
            first=qc._compose_dir(o,direc,i,valid,a['keep'],a['local'],cfg)
            full=qc._compose_dir(o,direc,i,v,a['keep'],a['local'],cfg)
            rgb,first,full=map(cpu,(rgb,first,full))
            rel=float(abs(rgb-full).sum()/max(1e-30,abs(rgb).sum()))
            require(rel<1e-8 and np.isfinite(full).all(),'forward mismatch')
            for h,x in enumerate([first,full-first]):
                require(x.min()>=-1e-9,'negative emission')
                y=np.maximum(0,x)@np.array([.2126,.7152,.0722])
                use=cpu(v[:,h])
                require(abs(y[~use]).sum()<1e-8,'invalid ID contribution')
                mass+=np.bincount(cpu(i[:,h])[use],weights=y[use],minlength=len(pos))
            stats.append(dict(origin=base.tolist(),rel=rel))
    p=fit(pos,sigma,mass,scale)
    return p,dict(rays=7*65536,active=int((mass>0).sum()),local_mass_fraction=float(mass[4551:].sum()/mass.sum()),
                  samples=stats,token=token(p))

