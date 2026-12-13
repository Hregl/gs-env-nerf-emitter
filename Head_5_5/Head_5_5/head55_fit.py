"""§5.5 reference solver for fixed-path linear RGB. Requires numpy + scipy.
Inputs are external renderer outputs, not images downloaded from the web.
Use one frame and one seed per block(). No denoised or sRGB inputs.
"""
import numpy as np
from scipy.optimize import nnls


def checked(x, shape):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError(('shape/finite', a.shape, shape))
    return a


def block(shell, probes, target, baseline, e0, scale):
    """Return the three 14x14 foreground squared error matrices for ONE frame.
    shell: S and probes: I_j (S included) are RAW, not denoised. All have the
    same path sampling and are already masked. probes shape [13,N,3].
    scale[j,c] is the actual reloaded RGB in probe j. Other near rows are 0.
    e0 is [13,3], actual base emission. target and baseline shape [N,3].
    """
    n = len(shell)
    if n == 0:
        raise ValueError('empty foreground')
    s, y, a = (checked(z, (n, 3)) for z in (shell, target, baseline))
    e = checked(e0, (13, 3))
    if np.shape(probes) != (13,n,3):
        raise ValueError('probe axes')
    sc = checked(scale, (13, 3))
    ref = e.max(axis=0)
    if np.min(sc) <= 0 or np.min(ref) <= 0 or np.min(e) < 0:
        raise ValueError('emission or probe scale')
    # x_jc = e_jc / max_j e_Ajc. Columns contain response per one unit of x.
    grad = (1.055/2.4) * np.clip(y, .01, 1.)**(1/2.4 - 1.)
    norm = max(float(np.sum(((a-y)*grad)**2)), 1e-12*n*3)
    mat = np.empty((3,14,14))
    for c in range(3):
        z = np.asarray(probes[:,:,c], dtype=float)
        if not np.isfinite(z).all():
            raise ValueError('probe nonfinite')
        X = (z-s[None,:,c]) * (ref[c]/sc[:,c])[:, None]
        D = np.vstack((X, s[:,c]-y[:,c])) * grad[None,:,c]
        mat[c] = (D @ D.T) / norm
    return mat


def cost(M, e, e0):
    x = checked(e, (13,3)) / np.max(e0, axis=0)
    v = np.vstack((x, np.ones(3)))
    return float(np.einsum('ic,...cij,jc->...', v, M, v).mean())


def fit(blocks, e0, q):
    """One or more equally weighted frame blocks from a single fit fold.
    Returns T,F,P in decoded RGB and a diagnostic dictionary. No validation inputs.
    q must be from the fit split for fold diagnostics. T and F do not depend on q.
    """
    M = np.asarray(blocks, dtype=float)
    if M.ndim != 4 or M.shape[1:] != (3,14,14) or len(M)==0 or not np.isfinite(M).all():
        raise ValueError('expected [frames,3,14,14] finite matrices')
    M = M.mean(0)
    e = checked(e0, (13,3))
    q = checked(q, (13,))
    ref = e.max(axis=0)
    if np.min(e)<0 or np.min(ref)<=0 or np.min(q)<0 or np.min(q@e)<=0:
        raise ValueError('baseline or q invalid')
    x0 = e / ref
    xT, xF = np.zeros_like(e), np.zeros_like(e)
    spec = []
    for c in range(3):
        H, b = M[c,:13,:13], -M[c,:13,13]
        H = .5*(H + H.T)
        lam = 1.e-3*np.trace(H)/13
        if lam<=0:
            raise ValueError('no response')
        K = H + lam*np.eye(13)
        d = b + lam*x0[:,c]
        R = np.linalg.cholesky(K).T
        xF[:,c] = nnls(R, np.linalg.solve(R.T, d), maxiter=500)[0]
        x = x0[:,c]
        xT[:,c] = max(0., (x @ d) / (x @ K @ x)) * x
        eig = np.linalg.eigvalsh(H)
        sv = np.sqrt(np.maximum(eig[::-1], 0.))
        # Algebraic upper bound on recoverable weighted linear SSE only.
        optimistic = M[c,13,13] - b @ np.linalg.pinv(H, rcond=1e-12) @ b
        spec.append(dict(singular=sv.tolist(), n_over_1pct=int((sv>sv[0]*.01).sum()),
                         ridge=float(lam), optimistic_loss=float(optimistic)))
    lamps = dict(T=xT*ref, F=xF*ref)
    lamps['P'] = e * ((q@lamps['F']) / (q@e))
    return lamps, dict(channels=spec, proxy_loss={k:cost(M,v,e) for k,v in dict(A=e,**lamps).items()})


def self_test():
    # Recover dormant rows, check matched integrals and an achromatic gain.
    rng = np.random.default_rng(55)
    e = np.zeros((13,3))
    e[[2,5,6,8,9]] = rng.uniform(.2, 1., (5,3))
    q = rng.uniform(.0001,.0002,13)
    n = 2048
    s = rng.uniform(.03,.12,(n,3))
    X = rng.uniform(0.,.04,(13,n,3))
    sc = np.tile(e.max(0),(13,1))
    probes = s + sc[:,None,:]*X
    def render(emission):
        return s + (X * emission[:,None,:]).sum(0)
    a = render(e)
    for t in [e*.83, rng.uniform(.01,.6,(13,3))]:
        M = block(s,probes,render(t),a,e,sc)
        lamps,diag = fit([M],e,q)
        np.testing.assert_allclose(cost(M,e,e), 1., atol=1.e-10)
        np.testing.assert_allclose(q@lamps['P'],q@lamps['F'],rtol=1.e-12)
        if np.linalg.norm(lamps['F']-t)/np.linalg.norm(t) > .01:
            raise RuntimeError('test failure')
        if t[7,0] == 0:
            np.testing.assert_allclose(lamps['T'],t,atol=1.e-3)
        elif diag['proxy_loss']['F'] >= .001*diag['proxy_loss']['T']:
            raise RuntimeError('shape separation failed')
    print('Synthetic gain and 13-row recovery passed. No native renders performed.')


if __name__=='__main__':
    self_test()
