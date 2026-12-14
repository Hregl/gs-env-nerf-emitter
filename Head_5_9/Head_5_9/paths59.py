"""CPU reference checks. capture_dr_rgb must run BEFORE original evaluate_light."""
import numpy as np

Y=np.array([.2126,.7152,.0722])

def rgb(x):
    a=np.asarray(x,float)
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all():
        raise ValueError('expected finite array [n,3]')
    return a

def freeze(x):
    a=rgb(x).copy(order='C')
    a.setflags(write=False)
    return a

def capture_dr_rgb(v):
    """All original wavefront indices, before active compression. Diagnostic only.
    Call in the hook before forwarding control. Take ownership on the CPU.
    """
    import drjit as dr
    cols=[]
    for c in (v.x,v.y,v.z):
        cols.append(np.asarray(dr.migrate(dr.detach(c),dr.AllocType.Host),
                               dtype=np.float32).reshape(-1).copy())
    z=np.stack(cols,axis=1)
    if not np.isfinite(z).all():
        raise ValueError('nonfinite T')
    z.setflags(write=False)
    return z

def band_rays(origins,points):
    """points[b,i,k,3]. Return band-major O, P, D, distances, origin_id, band_id."""
    o=rgb(origins)
    p=np.asarray(points,float)
    if p.ndim!=4 or p.shape[1:]!=(len(o),p.shape[2],3) or min(p.shape)==0:
        raise ValueError('point layout')
    bands,n,k,_=p.shape
    ids=np.tile(np.repeat(np.arange(n),k),bands)
    b=np.repeat(np.arange(bands),n*k)
    O=o[ids]
    P=rgb(p.reshape(-1,3))
    t=np.linalg.norm(P-O,axis=1)
    if np.any(t<1.e-12):
        raise ValueError('zero distance')
    D=(P-O)/t[:,None]
    check_rays(O,P,D,t)
    return O,P,D,t,ids,b

def check_rays(O,P,D,t):
    O,P,D=map(rgb,(O,P,D))
    t=np.asarray(t,float)
    if not (O.shape==P.shape==D.shape and t.shape==(len(P),) and np.all(t>0)):
        raise ValueError('inconsistent geometry')
    np.testing.assert_allclose(np.linalg.norm(D,axis=1),1,rtol=0,atol=1e-10)
    np.testing.assert_allclose(O+t[:,None]*D,P,rtol=0,atol=1e-10)

def switch(A,N,domain):
    """O: full domain replacement. Z: only A=0. L: only A!=0. No T condition."""
    A,N=map(rgb,(A,N))
    mask=np.asarray(domain)
    if A.shape!=N.shape or mask.dtype!=bool or mask.shape!=(len(A),):
        raise ValueError('switch alignment')
    zero=np.all(A==0,axis=1)
    out={k:np.where(m[:,None],N,A) for k,m in
         [('O',mask),('Z',mask&zero),('L',mask&~zero)]}
    np.testing.assert_allclose(A+out['O'],out['Z']+out['L'],rtol=0,atol=1e-12)
    return out

def transport(T,A,N):
    """Pass aligned active object / inside rows. Report unnormalized sums first.
    Combine sums across chunks BEFORE computing any shares or ratios.
    """
    T,A,N=map(rgb,(T,A,N))
    if not T.shape==A.shape==N.shape:
        raise ValueError('transport alignment')
    TA=T*A
    TN=T*N
    z=np.all(A==0,axis=1)
    nz=np.any(T!=0,axis=1)
    p=z&np.any(N>0,axis=1)
    ya=np.abs(TA)@Y
    yn=np.abs(TN)@Y
    def rat(a,b):
        return float(a/b) if b>0 else None
    return dict(n=len(T),n_live=int(nz.sum()),zeroA_Npositive=int(p.sum()),
                zeroA_Npositive_live=int((p&nz).sum()),sum_A=TA.sum(0).tolist(),
                sum_N=TN.sum(0).tolist(),abs_Y_A=float(ya.sum()),abs_Y_N=float(yn.sum()),
                abs_Y_N_zero_A=float(yn[z].sum()),zero_share=rat(yn[z].sum(),yn.sum()),
                ratio=rat(TN.sum(0)@Y,TA.sum(0)@Y))

def check_before(pre_A,pre_O,A,N,domain,post_A,post_O,rtol=2e-6,atol=1e-7):
    """Full aligned ACTIVE samples. post_A/O need to be captured after multiply."""
    pre_A,pre_O,A,N,post_A,post_O=map(rgb,(pre_A,pre_O,A,N,post_A,post_O))
    if len({v.shape for v in [pre_A,pre_O,A,N,post_A,post_O]})!=1:
        raise ValueError('shape')
    np.testing.assert_array_equal(pre_A,pre_O)
    O=switch(A,N,domain)['O']
    for got,expected in [(post_A,pre_A*A),(post_O,pre_O*O)]:
        np.testing.assert_allclose(got,expected,rtol=rtol,atol=atol)
    return transport(pre_A[domain],A[domain],N[domain])
