"""Pure GS reference model and constrained solver. NumPy, SciPy.
No NeRF records or image identifiers enter the model. Evaluation only.
"""
import numpy as np
from scipy.optimize import minimize

WIDTH=0.15
K=52
CAP=2.0

def finite(x,shape):
    y=np.asarray(x,float)
    if y.shape!=shape or not np.isfinite(y).all():
        raise ValueError(('nonfinite or wrong shape',y.shape,shape))
    return y

def angular(d,f1,f2):
    """d is unit canonical GL pointing at the lamp. Outgoing direction is -d."""
    d=finite(d,(len(d),3))
    F=finite([f1,f2],(2,3))
    np.testing.assert_allclose(F@F.T,np.eye(2),atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(d,axis=1),1,atol=2e-6)
    s,t=np.tanh((-d@F.T)/WIDTH).T
    return .25*np.stack([(1-s)*(1-t),(1-s)*(1+t),(1+s)*(1-t),(1+s)*(1+t)],axis=1)

def response(pixel,T,near_id,w,B,n_pixels):
    """CPU reference for a small tile. Inputs share a path index.
    near_id is [n,2] in 0..12 or -1. w is the effective beta*alpha with keep,
    validity and cutoff. T already includes normalized film weights. Sum per pixel
    before forming any normal equations. Use sparse scatter on GPU in production.
    """
    n=len(T)
    T=finite(T,(n,3))
    pixel=np.asarray(pixel)
    ids=np.asarray(near_id)
    w=finite(w,(n,2))
    B=finite(B,(n,4))
    if pixel.shape!=(n,) or pixel.dtype.kind not in 'iu' or (pixel<0).any() or (pixel>=n_pixels).any():
        raise ValueError('pixel index')
    if ids.shape!=(n,2) or ids.dtype.kind!='i' or (ids< -1).any() or (ids>12).any():
        raise ValueError('near ID')
    if (w<0).any() or (B<0).any() or np.any(w.sum(1)>1.000001):
        raise ValueError('weights')
    np.testing.assert_allclose(B.sum(1),1,atol=1e-6)
    X=np.zeros((n_pixels,13,4,3))
    for k in (0,1):
        m=(ids[:,k]>=0)&(w[:,k]>0)
        np.add.at(X,(pixel[m],ids[m,k]),(T[m]*w[m,k,None])[:,None,:]*B[m,:,None])
    return X.reshape(n_pixels,K,3)

def base(e0):
    s=finite(e0,(13,3))
    if np.min(s)<0 or np.any(s.max(0)<=0):
        raise ValueError('invalid A')
    return np.repeat(s[:,None,:],4,axis=1)

def predict(A,X,coeff,e0):
    n=len(A)
    a=finite(A,(n,3))
    x=finite(X,(n,K,3))
    de=finite(coeff,(13,4,3))-base(e0)
    return a+np.einsum('npc,pc->nc',x,de.reshape(K,3))

def block(A,X,target,e0,kind='fg'):
    """One masked region in one frame. X[p,i,c] is response to +1 RGB unit.
    Returns unregularized augmented quadratic forms in normalized coefficients.
    None marks an empty region. Use float64 for the reductions.
    """
    n=len(A)
    if not n:
        return None
    a,y,x=finite(A,(n,3)),finite(target,(n,3)),finite(X,(n,K,3))
    b=base(e0).reshape(K,3)
    ref=b.max(0)
    offset=a-y-np.einsum('npc,pc->nc',x,b)
    if kind=='fg':
        grad=(1.055/2.4)*np.clip(y,.01,1.)**(1/2.4-1.)
    elif kind in ('core','ring15'):
        grad=np.ones_like(y)
    else:
        raise ValueError('region')
    norm=max(np.square((a-y)*grad).sum(),1e-6*np.square(y*grad).sum(),3e-12*n)
    out=np.empty((3,K+1,K+1))
    for c in range(3):
        D=np.column_stack((x[:,:,c]*ref[c],offset[:,c]))*grad[:,c,None]
        out[c]=D.T@D/norm
    return out

def combine(fg,core,ring15):
    """One item per frame per list. Missing lamp masks are None."""
    if not (0<len(fg)==len(core)==len(ring15)) or any(m is None for m in fg):
        raise ValueError('regions')
    def avg(seq):
        rows=[m for m in seq if m is not None]
        return np.mean(rows,axis=0) if rows else np.zeros((3,K+1,K+1))
    return avg(fg)+.05*avg(core)+.05*avg(ring15)

def loss(M,coeff,e0):
    m=finite(M,(3,K+1,K+1))
    c=finite(coeff,(13,4,3))
    b=base(e0).reshape(K,3)
    x=np.vstack((c.reshape(K,3)/b.max(0),np.ones(3)))
    return float(np.einsum('ic,cij,jc->',x,m,x))

def energy(q,C):
    return np.einsum('ij,ijc->c',finite(q,(13,4)),finite(C,(13,4,3)))

def channel(m,x0,q):
    H=.5*(m[:K,:K]+m[:K,:K].T)
    h=m[:K,K].copy()
    tr=np.trace(H)/K
    if tr<=0 or np.min(np.linalg.eigvalsh(H)) < -1.e-7*tr:
        raise ValueError('response matrix')
    # Same regularizer per expanded degree of freedom in every model.
    mat=H/tr+1.e-3*np.eye(K)
    v=h/tr-1.e-3*x0
    a=q.reshape(K)
    mass=a@x0
    if np.min(a)<0 or mass<=0:
        raise ValueError('probe mass')
    a=a/mass
    def f(x):
        y=mat@x
        return .5*x@y+v@x, y+v
    def linear(P,start):
        u=P.T@a
        def obj(z):
            value,g=f(P@z)
            return value,P.T@g
        r=minimize(obj,start,jac=True,method='SLSQP',bounds=[(0,CAP)]*len(start),
            constraints=[dict(type='eq',fun=lambda z:u@z-1,jac=lambda z:u)],
            options={'ftol':1.e-10,'maxiter':1000})
        if not r.success or abs(u@r.x-1)>1e-7:
            raise RuntimeError(('linear solver',r.message,u@r.x))
        return P@r.x
    D=linear(np.repeat(np.eye(13),4,axis=0),x0[::4])
    J=linear(np.eye(K),D)
    # Rank-one shared direction. Set mean angular gain = 1 to fix the gauge.
    def product(z):
        return np.outer(z[:13],z[13:]).ravel()
    def jt(z,g):
        g=g.reshape(13,4)
        return np.r_[g@z[13:],g.T@z[:13]]
    def obj(z):
        value,g=f(product(z))
        return value,jt(z,g)
    def eq(z):
        return np.array([a@product(z)-1,z[13:].sum()-4])
    def eq_jac(z):
        return np.stack((jt(z,a),np.r_[np.zeros(13),np.ones(4)]))
    def cap_jac(z):
        return -np.column_stack((np.kron(np.eye(13),z[13:,None]),
                                np.kron(z[:13,None],np.eye(4))))
    starts=[np.r_[D[::4],np.ones(4)],np.r_[x0[::4],np.ones(4)]]
    u,s,vt=np.linalg.svd(J.reshape(13,4),full_matrices=False)
    ang=np.abs(vt[0])/np.abs(vt[0]).mean()
    dc=np.abs(u[:,0])
    if a@np.outer(dc,ang).ravel()>0:
        starts.append(np.r_[dc/(a@np.outer(dc,ang).ravel()),ang])
    sol=[]
    for z0 in starts:
        r=minimize(obj,z0,jac=True,method='SLSQP',bounds=[(0,CAP)]*13+[(0,4)]*4,
            constraints=[dict(type='eq',fun=eq,jac=eq_jac),
                         dict(type='ineq',fun=lambda z:CAP-product(z),jac=cap_jac)],
            options={'maxiter':1000,'ftol':1.e-10})
        if r.success and np.max(np.abs(eq(r.x)))<1e-7 and product(r.x).max()<=CAP+1e-7:
            sol.append(product(r.x))
    if not sol:
        raise RuntimeError('no converged rank-one fit')
    S=min([D]+sol,key=lambda x:f(x)[0])
    if f(J)[0]>f(S)[0]+1e-5 or f(S)[0]>f(D)[0]+1e-5:
        raise RuntimeError('nested objectives')
    eig=np.linalg.eigvalsh(H)
    diag=dict(rank1_success=len(sol),rank1_objectives=[float(f(x)[0]) for x in sol],
              J_singular=s.tolist(),n_response_sv_gt1pct=int((eig>1.e-4*eig[-1]).sum()),
              objectives=[float(f(x)[0]) for x in (x0,D,S,J)])
    return {'D':D,'S':S,'J':J},diag

def fit(M,e0,q):
    m=finite(M,(3,K+1,K+1))
    q=finite(q,(13,4))
    b=base(e0)
    scale=b.max((0,1))
    models={k:np.zeros_like(b) for k in ['D','S','J']}
    diag=[]
    for c in range(3):
        xs,d=channel(m[c],b[:,:,c].ravel()/scale[c],q)
        for name,x in xs.items():
            models[name][:,:,c]=x.reshape(13,4)*scale[c]
        diag.append(d)
    for name,C in models.items():
        np.testing.assert_allclose(energy(q,C),energy(q,b),rtol=1e-7,atol=1e-11)
        if np.min(C)<0 or np.max(C/scale)>CAP+1e-7:
            raise ValueError(name)
    return models,diag
