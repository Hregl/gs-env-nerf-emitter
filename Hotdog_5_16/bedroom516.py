"""CPU reference for the Bedroom adaptation. No dataset or neural light requests.
Inputs are canonical train-camera geometry and GS-only transport from a native adapter.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from audit516 import need,CALIB
N=4608
C0=0.28209479177387814
WIDTH=.15
def unit(x):
    x=np.asarray(x,float)
    r=np.linalg.norm(x,axis=-1,keepdims=True)
    need(np.isfinite(r).all() and (r>1e-10).all(),'invalid vector')
    return x/r
def grid():
    i=np.arange(N)+.5
    p=np.arccos(1-2*i/N)
    a=np.pi*(1+5**.5)*i
    return np.stack([np.sin(p)*np.cos(a),np.sin(p)*np.sin(a),np.cos(p)],1)
def proposals(points):
    """Strict centroids in fixed order. Returns all projected proxy positions, prior to hit selection."""
    points=np.asarray(points,float)
    need(points.ndim==2 and points.shape[1]==3 and len(points)>0,'no strict bedroom center')
    i=(grid()@unit(points).T).argmax(1)
    return grid()*np.linalg.norm(points,axis=1)[i,None]
def geometry(points,hits):
    """hits indexed in original Fibonacci order. Reorder once BEFORE fitting radiance."""
    X=proposals(points)
    h=np.asarray(hits)
    need(h.shape==(N,) and h.dtype.kind in 'iu' and np.min(h)>=0 and np.max(h)<=180,'hit counts')
    loc=np.flatnonzero(h>=3)
    far=np.flatnonzero(h<3)
    need(len(loc)>0 and len(far)>=2,'degenerate local/shell partition')
    order=np.r_[far,loc]
    xyz=np.vstack([1.5*grid()[far],X[loc]])
    sig=np.linalg.norm(xyz,axis=1)*np.tan(np.sqrt(4*np.pi/N)/2)*1.1
    u=unit(unit(X[loc]).mean(0))
    tmp=np.array([0.,0.,1.] if abs(u[2])<.9 else [1.,0.,0.])
    f1=unit(np.cross(u,tmp))
    axes=np.stack([f1,np.cross(u,f1)])
    return dict(centers=xyz.astype('f4'),scales=np.repeat(sig[:,None],3,1).astype('f4'),
        quats=np.tile(np.array([0,0,0,1],'f4'),(N,1)),opacities=np.full(N,.95,'f4'),
        global_to_grid=order,grid_to_global=np.argsort(order),n_shell=len(far),n_local=len(loc),
        shell_mask=np.arange(N)<len(far),axes=axes,width=WIDTH)
def angular(d,axes):
    axes=np.asarray(axes,float)
    need(axes.shape==(2,3) and np.max(abs(axes@axes.T-np.eye(2)))<1e-7,'basis')
    s,t=np.tanh((-unit(d)@axes.T)/WIDTH).T
    return np.stack([(1-s)*(1-t),(1-s)*(1+t),(1+s)*(1-t),(1+s)*(1+t)],1)/4
def weights(ids,valid,alpha,cutoff):
    ids,valid=np.asarray(ids),np.asarray(valid)
    need(ids.ndim==2 and ids.shape[1]==2 and ids.dtype.kind in 'iu'
         and valid.dtype==np.bool_ and valid.shape==ids.shape==np.shape(alpha),'top2')
    need(np.all((ids[valid]>=0)&(ids[valid]<N)) and
         not np.any(valid[:,1]&(~valid[:,0]|(ids[:,0]==ids[:,1]))),'invalid ID or order')
    a=np.where(valid,np.asarray(alpha,float),0.)
    need(np.isfinite(a).all() and (a>=0).all() and (a<=1).all() and 0<=cutoff<1,'opacity')
    beta=1-a[:,0]
    a[:,1]*=np.where(beta>cutoff,beta,0.)
    return a
def response(nrow,local,ids,valid,alpha,cutoff,pre,denom,ns,kind,d=None,axes=None,nb=4):
    """One chunk. SUM returned RGB matrices over chunks and batches.
    local indexes selected pixels. denom uses the full batch film count, pre is T BEFORE querying.
    Bedroom has no hard support mask. The two hits share attenuation, regardless of kind.
    """
    p,ids=np.asarray(local),np.asarray(ids)
    pre,z=np.asarray(pre,float),np.asarray(denom,float)
    need(2<=ns<N and kind in ('near','shell') and nb>0,'partition')
    need(p.shape==(len(ids),) and p.dtype.kind in 'iu' and (p>=0).all() and (p<nrow).all(),'film index')
    need(pre.shape==(len(p),3) and z.shape==p.shape and (z>0).all() and
         np.isfinite(z).all() and np.isfinite(pre).all(),'film weight')
    w=weights(ids,valid,alpha,cutoff)
    sel=(ids>=ns) if kind=='near' else (ids<ns)
    r,k=np.nonzero(sel&(w>0))
    pix=p[r]
    col=ids[r,k].astype('i8')
    mult=w[r,k]/(z[r]*nb)
    val=mult[:,None]*pre[r]
    dim=ns
    if kind=='near':
        need(np.shape(d)==(len(p),3),'canonical directions required')
        b=angular(np.asarray(d)[r],axes)
        dim=4*(N-ns)
        col=(4*(col-ns)[:,None]+np.arange(4)).ravel()
        val=(b[:,:,None]*val[:,None,:]).reshape(-1,3)
        pix=np.repeat(pix,4)
    out=[]
    for c in range(3):
        a=sparse.coo_matrix((val[:,c],(pix,col)),shape=(nrow,dim)).tocsr()
        a.eliminate_zeros()
        out.append(a)
    return out

def block(raw,gt,X,e,kind):
    """One region of one frame and one response seed. Raw and target have shape [pixels,3].
    Returns augmented normal forms and an empirical foreground response per channel.
    """
    e=np.asarray(e,float)
    m=4*len(e)
    x0=e.repeat(4,0)
    a,y=np.asarray(raw,float),np.asarray(gt,float)
    need(a.shape==y.shape==(len(a),3) and len(a)>0 and len(X)==3,'empty/malformed region')
    need(kind in ('fg','core','ring15') and np.isfinite(a).all() and np.isfinite(y).all(),'region')
    grad=(1.055/2.4)*np.clip(y,.01,1.)**(1/2.4-1) if kind=='fg' else np.ones_like(y)
    scale=max(np.square((a-y)*grad).sum(),1e-6*np.square(y*grad).sum(),3e-12*len(a))
    M=np.empty((3,m+1,m+1))
    Q=np.zeros((3,m))
    for c,A in enumerate(X):
        need(sparse.issparse(A) and A.shape==(len(a),m) and np.isfinite(A.data).all(),'near response matrix')
        A=A.astype(float).tocsr()
        residual=a[:,c]-y[:,c]-A@x0[:,c]
        D=sparse.hstack([A*e[:,c].max(),sparse.csr_matrix(residual[:,None])],format='csr')
        D=D.multiply(grad[:,c,None]).tocsr()
        M[c]=(D.T@D).toarray()/scale
        if kind=='fg':Q[c]=np.asarray(A.sum(0)).ravel()/len(a)
    return M,Q
def combine(blocks):
    """blocks[(stem,seed,kind)] = block(...) or None for absent light core/ring."""
    out=0.
    allkeys={(f,s,k) for f in CALIB for s in (2001,3001) for k in ('fg','core','ring15')}
    need(set(blocks)==allkeys,'missing frame/response seed/region')
    for kind,wt in [('fg',1.),('core',.05),('ring15',.05)]:
        pairs=[]
        for f in CALIB:
            t=[blocks[f,s,kind] for s in (2001,3001)]
            if t[0] is None:
                need(kind!='fg' and t[1] is None,'missing fg or inconsistent masks')
                continue
            need(t[1] is not None,'inconsistent mask')
            pairs.extend(t)
        if pairs:
            out=out+wt*np.mean([r[0] for r in pairs],0)
        if kind=='fg':
            q=np.mean([r[1] for r in pairs],0)
    return out,q
def fit_near(M,Q,e):
    """§5.9 J analogue with a matched mean response on the actual calibration foreground.
    Equalities are empirical, not an assertion of global radiant power conservation.
    """
    e=np.asarray(e,float)
    n=len(e)
    m=4*n
    need(e.shape==(n,3) and (e>=0).all() and np.isfinite(e).all() and (e.max(0)>0).all(),'base')
    need(M.shape==(3,m+1,m+1) and Q.shape==(3,m) and np.isfinite(M).all() and
         np.isfinite(Q).all() and Q.min()>=-1e-12,'normal forms')
    coeff=np.empty((m,3))
    diag=[]
    for c in range(3):
        top=e[:,c].max()
        x0=e[:,c].repeat(4)/top
        H=(M[c,:m,:m]+M[c,:m,:m].T)*.5
        tr=H.trace()/m
        need(tr>0 and np.linalg.eigvalsh(H).min()>=-tr*1e-7,'response PSD')
        h=M[c,:m,m]/tr-.001*x0
        H=H/tr+.001*np.eye(m)
        q=Q[c].copy()
        mass=q@x0
        need(mass>0,'empty near foreground integral')
        q/=mass
        def fun(x):
            v=H@x
            return .5*x@v+h@x,v+h
        r=minimize(fun,x0,jac=True,method='SLSQP',bounds=[(0,2.)]*m,
           constraints=[dict(type='eq',fun=lambda x:q@x-1,jac=lambda x:q)],
           options=dict(ftol=1e-10,maxiter=1000))
        need(r.success and abs(q@r.x-1)<=1e-7 and r.fun<=fun(x0)[0]+1e-9,('constrained fit',r.message))
        coeff[:,c]=np.maximum(0,r.x)*top
        diag.append(dict(normalized_cost=float(r.fun),base_cost=float(fun(x0)[0]),
            relative_mass_error=float(abs(q@r.x-1)),cap=int((r.x>=2-1e-6).sum()),
            active_columns=int(np.sum(np.diag(H)>.001+1e-12))))
    return coeff.reshape(n,4,3),diag
def bind512(repo,ns):
    """Use original four-stratum selection and SU solver for a new, explicit shell size.
    Invoke only in a dedicated 5.16 adapter process. No module source files are edited.
    """
    import sys
    from pathlib import Path
    root=Path(repo).resolve()/'Head_5_12'
    sys.path.insert(0,str(root))
    import response512,fit512
    need(2<=ns<N and list(response512.TRAIN)==CALIB,'calibration frames')
    for mod in (response512,fit512):
        need(Path(mod.__file__).resolve().parent==root,'shadowed module')
        mod.NS=int(ns)
    response512.N=N
    return response512,fit512

