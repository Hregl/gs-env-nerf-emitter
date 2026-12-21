"""Frozen diffuse-volume correspondence. No images, neural field predictions or fitted gains."""
import numpy as np
from scipy.ndimage import map_coordinates
from audit517 import need

ALB='diffuse-bsdf.reflectance.volume.data'
SDF='SamplingIntegrator.sdf.data'
def sample(vol,pts):
    # Mitsuba 3D textures use x,y,z world coordinates and z,y,x tensor indexing.
    q=(pts[:,::-1]*np.asarray(vol.shape[:3])-.5).T
    def one(v):
        return map_coordinates(v,q,order=1,mode='nearest',prefilter=False)
    if vol.ndim==3:
        return one(vol)
    return np.stack([one(vol[...,i]) for i in range(vol.shape[-1])],1)
def project(sdf,points):
    h=.5/min(sdf.shape)
    p=points.copy()
    for step in range(9):
        v=sample(sdf,p)
        g=np.empty_like(p)
        for i,e in enumerate(np.eye(3,dtype='f4')*h):
            g[:,i]=(sample(sdf,p+e)-sample(sdf,p-e))/(2*h)
        norm2=(g*g).sum(1)
        if step!=8:
            step_size=np.where((norm2>1e-10)&(np.abs(v)>1e-7),v/np.maximum(norm2,1e-10),0.)
            p=p-np.clip(step_size,-.03,.03)[:,None]*g
    ok=(norm2>1e-10)&(np.abs(v)<.005)&(p>=0).all(1)&(p<=1).all(1)
    return p,g/np.maximum(np.sqrt(norm2[:,None]),1e-10),ok

def correspondence(own,other,p):
    # The same receiver-side correspondence mask is used in both matched branches.
    x,n,ok=project(own,p)
    y,m,ok2=project(other,x)
    z,_,ok3=project(own,y)
    distance=np.linalg.norm(x-y,axis=1)
    cycle=np.linalg.norm(x-z,axis=1)
    cos=(m*n).sum(1)
    ok &= ok2 & ok3 & (distance<.05) & (cycle<=2./min(own.shape)) & (cos>=.5)
    return x,y,ok,distance,cycle,cos

def prepare(own,other,ah,ad,chunk=65536):
    for f in (own,other,ah,ad):
        need(len(set(f.shape[:3]))==1 and np.isfinite(f).all(),'finite cubic grid')
    need(ah.ndim==ad.ndim==4 and ah.shape[-1]==ad.shape[-1]==3 and own.ndim==other.ndim==3,'shape')
    n=ah.shape[0]
    band=max(.02,2./n)
    diag=ah.copy()
    cross=ah.copy()
    valid=np.zeros(ah.shape[:3],dtype='f4')
    n_band=0
    lists=[]
    # Iterate slabs, never allocate a dense n^3 x 3 coordinate array.
    for i in range(0,n**3,chunk):
        q=np.arange(i,min(i+chunk,n**3))
        pos=np.stack([q%n,(q//n)%n,q//(n*n)],1).astype('f4')
        pos=(pos+.5)/n
        mask=np.abs(sample(own,pos))<band
        if not mask.any():
            continue
        p=pos[mask]
        x,y,ok,dist,cyc,cos=correspondence(own,other,p)
        n_band+=len(p)
        k=q[mask][ok]
        diag.reshape(-1,3)[k]=sample(ah,x[ok])
        cross.reshape(-1,3)[k]=sample(ad,y[ok])
        valid.reshape(-1)[k]=1.
        lists.append(np.stack((dist,cyc,cos),axis=1))
    need(n_band>0 and valid.sum()>0,'no valid correspondence')
    stats=np.vstack(lists)
    meta=dict(own_resolution=own.shape[0],other_resolution=other.shape[0],reflectance_resolution=n,
              band=band,n_band=n_band,valid_grid=int(valid.sum()),grid_fraction=float(valid.sum()/n_band),
              distance_cycle_cos_p10_p50_p90=np.percentile(stats,[10,50,90],axis=0).tolist())
    return diag,cross,valid,meta

