"""Head §5.13. A small fixed-hit VJP oracle and an optional PyTorch fallback.
Inputs are the actual canonical origins/directions in qc.forward, not camera-space
rays. This file never selects hits or assigns radiance based on camera class.
"""
import numpy as np

def reference(o,d,g,center,sigma2,op,dc,coeff,axes,width,valid,near,keep,clamp,cut):
    """NumPy forward and analytic VJP, batched two-hit data. coeff is gathered [M,2,4,3].
    dc is gathered [M,2,3]. Invalid slots must use finite, harmless gathers.
    Avoid derivatives exactly at cutoff, opacity clamp and selection boundaries.
    """
    o,d,g,center,sigma2,op,dc,coeff,axes=[np.asarray(x,np.float64) for x in
        (o,d,g,center,sigma2,op,dc,coeff,axes)]
    valid,near,keep=[np.asarray(x) for x in (valid,near,keep)]
    n=len(o)
    if not (o.shape==d.shape==g.shape==(n,3) and center.shape==dc.shape==(n,2,3)
            and sigma2.shape==op.shape==valid.shape==near.shape==(n,2) and
            coeff.shape==(n,2,4,3) and axes.shape==(2,3) and keep.shape==(n,)
            and all(x.dtype==bool for x in (valid,near,keep))):
        raise ValueError('invalid shape or masks')
    norm=np.linalg.norm(d,axis=1,keepdims=True)
    if (norm<=1e-14).any() or width<=0 or (sigma2<=0).any() or (valid[:,1]&~valid[:,0]).any():
        raise ValueError('invalid direction, width, variance or order')
    u=d/norm
    st=np.tanh(-(u@axes.T)/width)
    signs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],float)
    basis=1+st[:,None,:]*signs
    b=.25*basis.prod(axis=-1)
    emit=np.where(near[:,:,None],np.einsum('ni,nkic->nkc',b,coeff),dc)
    visible=valid&(~near|keep[:,None])
    emit*=visible[:,:,None]
    v=o[:,None,:]-center
    tp=-(v*d[:,None,:]).sum(-1)/(norm**2)
    p=v+tp[:,:,None]*d[:,None,:]
    raw=op*np.exp(-.5*(p*p).sum(-1)/sigma2)
    a=np.where(valid,np.minimum(raw,clamp),0.)
    a[:,1]*=valid[:,0]&((1-a[:,0])>cut)
    weights=np.stack([a[:,0],(1-a[:,0])*a[:,1]],1)
    rgb=np.einsum('nk,nkc->nc',weights,emit)
    q=np.einsum('nc,nkc->nk',g,emit)
    da=np.stack([q[:,0]-a[:,1]*q[:,1],(1-a[:,0])*q[:,1]],1)
    spatial=(-da*a*(raw<clamp)/sigma2)[:,:,None]*p
    go=spatial.sum(1)
    gd=(spatial*tp[:,:,None]).sum(1)
    db=np.einsum('nc,nkic,nk->ni',g,coeff,weights*near*visible)
    dst=.25*(db[:,:,None]*signs*basis[:,:,::-1]).sum(1)
    du=-(dst*(1-st**2))@axes/width
    gd+=(du-u*(du*u).sum(1,keepdims=True))/norm
    return rgb,go,gd

def torch_vjp(qc,o,d,g,aux,cfg,expected_key,chunk=65536):
    """Local integration option. Use CustomOp._fast_aux (global ids + valid + keep + local).
    This reference runs outside the Dr.Jit graph. Only rays require gradients.
    Call at the same boundary as the existing CUDA backward. Native checks required.
    """
    import torch
    if not expected_key or qc.dir_key!=expected_key or qc._dir is None or qc._dir['key']!=expected_key:
        raise RuntimeError('direction state lost or changed')
    if not (o.shape==d.shape==g.shape and o.ndim==2 and o.shape[1]==3 and chunk>0):
        raise ValueError('bad inputs')
    if aux['ids'].shape!=(len(o),2) or aux['valid'].shape!=(len(o),2) or aux['keep'].shape!=(len(o),):
        raise ValueError('require decoded two-hit ids after fallback')
    go,gd=torch.empty_like(o),torch.empty_like(d)
    with torch.enable_grad():
        for k in range(0,len(o),chunk):
            s=slice(k,k+chunk)
            oo=o[s].detach().double().contiguous().requires_grad_(True)
            dd=d[s].detach().double().contiguous().requires_grad_(True)
            v=aux['valid'][s].bool()
            ids=aux['ids'][s].long().masked_fill(~v,0)
            local=v & (ids>=qc.near_min)
            y=qc._compose_dir(oo,dd,ids,v,aux['keep'][s],local,cfg)
            x,z=torch.autograd.grad(y,(oo,dd),g[s].detach().double(),create_graph=False)
            go[s]=x.detach().to(go.dtype)
            gd[s]=z.detach().to(gd.dtype)
    return go,gd
