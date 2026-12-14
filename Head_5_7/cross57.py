"""§5.7 numerical reference. Pure NumPy; no ray tracing, fitting or model writes.
A and N denote native GS and NeRF radiance INSIDE the fixed ellipse.
Rows index positions and columns index emission directions. Last axis is linear RGB.
"""
import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rgb(x):
    x=np.asarray(x,float)
    check(x.ndim>=2 and x.shape[-1]==3 and np.isfinite(x).all() and (x>=0).all(),
          'Require finite nonnegative linear RGB')
    return x


def weights(w,n):
    a=np.asarray(w,float)
    check(a.shape==(n,) and np.isfinite(a).all() and (a>=0).all() and a.sum()>0,'bad weights')
    return a/a.sum()


def disk_centers(n=64):
    z=2*(np.arange(n)+.5)/n-1
    xy=np.stack(np.meshgrid(z,z,indexing='xy'),-1).reshape(-1,2)
    return xy[(xy**2).sum(1)<1]


def cross_rays(points,directions,distances):
    """points [I,3] in GL. directions [J,3] unit object-to-light, t [J] > 0.
    Generates crossed origins and incoming d. Call per tile.
    """
    x,d,t=(np.asarray(v,float) for v in (points,directions,distances))
    check(x.ndim==2 and d.ndim==2 and x.shape[1]==d.shape[1]==3,'xyz shape')
    check(t.shape==(len(d),) and np.all(t>0) and np.isfinite(t).all(),'distance')
    check(np.isfinite(x).all() and np.max(abs(np.linalg.norm(d,axis=1)-1))<1e-6,'unit d')
    o=x[:,None,:]-d[None,:,:]*t[None,:,None]
    return o,np.broadcast_to(d[None,:,:],o.shape)


def reduce_table(chunks,wx,wd):
    """Each chunk is (slice_x,slice_d,L), L [nx,nd,3]. Require a full rectangular product.
    Marginals are normalized by a common vector mean, not by individual pixels.
    """
    nx,nd=len(wx),len(wd)
    a,b=weights(wx,nx),weights(wd,nd)
    v=np.zeros((nx,3))
    u=np.zeros((nd,3))
    seen=np.zeros((nx,nd),bool)
    for sx,sd,L in chunks:
        L=rgb(L)
        check(L.shape==(len(a[sx]),len(b[sd]),3) and not seen[sx,sd].any(),'duplicate / invalid tile')
        seen[sx,sd]=True
        v[sx]+=np.einsum('ijc,j->ic',L,b[sd])
        u[sd]+=np.einsum('ijc,i->jc',L,a[sx])
    check(seen.all(),'missing cells cannot be silently filled')
    mu=a@v
    check((mu>0).all(),'zero channel')
    np.testing.assert_allclose(mu,b@u,rtol=1e-10,atol=1e-12)
    return dict(mean=mu,pos=v/mu,ang=u/mu)


def factors(table,wx=None,wd=None):
    nx,nd=table.shape[:2]
    return reduce_table([(slice(None),slice(None),table)],
        np.ones(nx) if wx is None else wx, np.ones(nd) if wd is None else wd)


def crossed_fields(Pa,Pn,Da,Dn):
    """Inputs already interpolated for the same rays, all [R,3].
    Returns unscaled dimensionless products. No mixing on camera/other rays.
    """
    pa,pn,da,dn=map(rgb,(Pa,Pn,Da,Dn))
    check(pa.ndim==2 and pa.shape==pn.shape==da.shape==dn.shape,'unaligned marginal samples')
    return dict(AA=pa*da,NA=pn*da,AN=pa*dn,NN=pn*dn)


def calibration(native_A,native_N,fields,w):
    """Common-domain object probes only. w includes solid angle and group/frame balance.
    Freeze ONCE using the 32 calibration frames. Reuse for all evaluation rays.
    """
    check(set(fields)=={'AA','NA','AN','NN'},'four crossed fields required')
    a,n=rgb(native_A),rgb(native_N)
    check(a.ndim==2 and n.shape==a.shape,'reference shape')
    w=weights(w,len(n))
    target=w@n
    check((target>0).all(),'dark target channel')
    gain={}
    for k,v in dict(K=a,**fields).items():
        v=rgb(v)
        check(v.shape==a.shape and np.min(w@v)>0,'dark or missing mode '+k)
        gain[k]=target/(w@v)
        np.testing.assert_allclose(w@(v*gain[k]),target,rtol=1.e-9)
    return gain


def select_rows(tag,A,N,fields,gain,active,object_hit,inside,supported):
    """Small dense CPU reference for branch masks. Production may gather first.
    N here denotes actual full NeRF output. Never needed by K or any product at run time.
    """
    A=rgb(A)
    check(A.ndim==2,'expected [rays,3]')
    act,obj,ins,sup=(np.asarray(x,bool) for x in (active,object_hit,inside,supported))
    check(all(x.shape==(len(A),) for x in (act,obj,ins,sup)),'mask shape')
    mask=act&ins
    if tag!='M':
        mask=mask&obj
    if tag not in ('M','O'):
        mask=mask&sup
    out=A.copy()
    if tag in ('M','O','W'):
        out[mask]=rgb(N)[mask]
    elif tag=='K':
        out[mask]=A[mask]*gain['K']
    elif tag in ('AA','NA','AN','NN'):
        out[mask]=fields[tag][mask]*gain[tag]
    elif tag!='A':
        raise ValueError('unknown tag')
    out[~act]=0.
    return out


def contrasts(s):
    """Pointwise score decomposition. Positive deltas improve PSNR only.
    Input may hold arrays of scores indexed by frame, seed, host, or metric.
    """
    a,k,aa,na,an,nn,w,o,m=[np.asarray(s[t],float) for t in ('A','K','AA','NA','AN','NN','W','O','M')]
    check(all(x.shape==a.shape and np.isfinite(x).all() for x in (a,k,aa,na,an,nn,w,o,m)),'score shape')
    p=.5*((na-aa)+(nn-an))
    d=.5*((an-aa)+(nn-na))
    out=dict(camera=m-o,uncovered=o-w,level=k-a,discard_A=aa-k,
             position=p,direction=d,remaining_N=w-nn)
    np.testing.assert_allclose(sum(out.values()),m-a,rtol=1e-10,atol=1e-10)
    out.update(net=m-a,object_only=o-a,interaction=nn-na-an+aa,
               pos_at_A=na-aa,pos_at_N=nn-an,dir_at_A=an-aa,dir_at_N=nn-na,
               position_minus_direction=p-d)
    return out


def two_seed(raw1,raw2,obs):
    """All pixels masked in advance. Unclipped linear RGB. Diagnostic only.
    Cross residual is unbiased for squared bias only with independent unbiased samples.
    Never clip a negative estimate or convert it to PSNR.
    """
    a,b,c=map(lambda x:np.asarray(x,float),(raw1,raw2,obs))
    check(a.size>0 and a.shape==b.shape==c.shape and all(np.isfinite(x).all() for x in (a,b,c)),
          'image shape')
    bias2=np.mean((a-c)*(b-c))
    variance=.5*np.mean((a-b)**2)
    mse=.5*np.mean((a-c)**2+(b-c)**2)
    np.testing.assert_allclose(bias2+variance,mse,rtol=1e-10,atol=1e-12)
    return dict(mean_single_seed_mse=float(mse),cross_residual=float(bias2),variance=float(variance))


def row_hits(aux,i):
    """Fix for 0128: index the requested ray first, then combine the two fields."""
    return dict(ids=[int(aux[k][i]) for k in ('first_id','second_id')],
                e=[float(aux[k][i]) for k in ('first_e','second_e')])
