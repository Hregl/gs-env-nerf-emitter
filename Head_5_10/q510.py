# q510.py. Add Head_5_9/Head_5_9 to sys.path or PYTHONPATH.
import numpy as np
from scipy.optimize import minimize
from fit59 import base, finite, CAP

def sources(tag, inside, obj):
    # Only compressed active samples. Codes 0=A, 1=J, 2=N, 3=Q.
    inside, obj = np.asarray(inside), np.asarray(obj)
    if (inside.dtype != bool or obj.dtype != bool or inside.ndim != 1
            or obj.shape != inside.shape):
        raise ValueError("active labels")
    col = np.where(inside, np.where(obj, 0, 1), np.where(obj, 2, 3))
    rows = dict(A="0000", O="2000", M="2200", ME="2220", MC="2202",
                N="2222", J="1111", JE="1121", JC="1112", JEC="1122", Q="3333")
    return np.array(list(map(int, rows[tag])), dtype=np.uint8)[col]

def matched_q(M, e0, qgroups, S, J):
    # qgroups contains only the training groups of this fold.
    M = finite(M, (3, 53, 53))
    B = base(e0)
    S = finite(S, (13, 4, 3))
    J = finite(J, (13, 4, 3))
    P = np.asarray(qgroups, dtype=np.float64)
    if P.shape not in [(3,13,4), (4,13,4)] or not np.isfinite(P).all() or P.min()<0:
        raise ValueError("training qgroups")
    P = P.reshape(len(P), 52)
    answer = np.empty_like(B)
    stats = []
    for c in range(3):
        scale = B[:,:,c].max()
        if not scale > 0:
            raise ValueError("no baseline mass")
        a, s, j = [x[:,:,c].ravel()/scale for x in (B, S, J)]
        target = P @ s
        if np.min(target)<=0 or s.min() < 0 or s.max() > CAP + 1e-8:
            raise ValueError("infeasible S")
        U = P / target[:, None]
        if np.linalg.matrix_rank(U) != len(U):
            raise ValueError("rank deficient constraints, diagnose before scoring")
        H = M[c,:52,:52]
        H = 0.5*(H+H.T)
        tr = H.trace()/52
        if tr <= 0 or np.linalg.eigvalsh(H).min() < -1e-7*tr:
            raise ValueError("invalid response")
        K = H/tr + 1e-3*np.eye(52)
        v = M[c,:52,52]/tr - 1e-3*a
        def fn(x):
            y = K@x
            return float(0.5*x@y + v@x), y+v
        res = minimize(fn, s.copy(), method="SLSQP", jac=True, bounds=[(0,CAP)]*52,
                       constraints=[dict(type="eq", fun=lambda x: U@x-1, jac=lambda x: U)],
                       options=dict(ftol=1e-10,maxiter=1000))
        x = res.x
        err = float(np.max(np.abs(U@x-1)))
        vals = [fn(t)[0] for t in (j,x,s)]
        tol = 1e-7 * max(1.0, max(map(abs,vals)))
        if (not res.success or not np.isfinite(x).all() or x.min()<0 or
            x.max()>CAP+1e-10 or err>1e-7 or vals[0]>vals[1]+tol or vals[1]>vals[2]+tol):
            raise RuntimeError((res.message, err, vals))
        answer[:,:,c] = scale*x.reshape(13,4)
        stats.append(dict(channel=c, rel=err, objectives_J_Q_S=vals, cond=float(np.linalg.cond(U)),
                          sv=np.linalg.svd(U,compute_uv=False).tolist(), nit=int(res.nit)))
    return answer, stats

def smoke():
    x=np.array([True,True,False,False])
    b=np.array([True,False,True,False])
    for t,expected in dict(O="2000",ME="2220",MC="2202",JE="1121",JC="1112",
                           JEC="1122",Q="3333").items():
        np.testing.assert_array_equal(sources(t,x,b),list(map(int,expected)))
    for t in ("ME","JC","JEC"):
        assert not len(sources(t,x[:0],b[:0]))
    rng=np.random.default_rng(510)
    e=rng.uniform(.3,1,(13,3))
    s=base(e)
    g=rng.uniform(.1,1,(4,13,4))
    m=np.repeat(np.eye(53)[None],3,axis=0)
    m[:,:52,52]=m[:,52,:52]=-s.reshape(52,3).T/e.max(0)[:,None]
    m[:,52,52]=100.
    q,_=matched_q(m,e,g,s,s)
    np.testing.assert_allclose(q,s,rtol=1e-7,atol=1e-8)
    try:
        matched_q(m,e,np.repeat(g[:1],4,axis=0),s,s)
    except ValueError:
        pass
    else:
        raise AssertionError("dependent groups")
    print("q510 smoke OK")
if __name__=="__main__":
    smoke()
