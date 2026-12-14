"""Diagnostic accumulators for actual emitter calls. Use only after alignment checks."""
import numpy as np
from audit58 import need

Y = np.array([0.2126,0.7152,0.0722])


def _rgb(x):
    a = np.asarray(x,dtype=np.float64)
    need(a.ndim==2 and a.shape[1]==3 and np.isfinite(a).all(),"expected finite (n,3)")
    return a


def ratio(num,den):
    return [float(x/y) if y>0 else None for x,y in zip(num,den)]


def along(centers,d,t,factor):
    p,d = map(_rgb,(centers,d))
    t = np.asarray(t,float)
    need(t.shape==(len(p),) and d.shape==p.shape and np.isfinite(t).all() and
         np.all(t>0) and np.isfinite(factor) and factor>0, "positive distance")
    np.testing.assert_allclose(np.linalg.norm(d,axis=-1),1.,rtol=0,atol=2e-6)
    return p - (t*factor)[:,None]*d


class Ledger:
    """Reuse across disjoint chunks of one frame. Never average chunk ratios.
    A and N are post-scale linear RGB evaluated on the same rows.
    T is pre-emitter var_dict['rgb'] or the actual complete linear factor.
    Provide active, ellipse and object masks on the identical index domain.
    """
    def __init__(self):
        self.n = self.nz = 0
        self.mass = np.zeros((2,2,3),np.float64)
        self.abs_mass = np.zeros_like(self.mass)
        self.weight = np.zeros(3,np.float64)

    def add(self,A,N,T,active,inside,obj):
        a,n,t = map(_rgb,(A,N,T))
        need(a.shape == n.shape == t.shape,"misaligned RGB")
        checks = [np.asarray(m) for m in (active,inside,obj)]
        need(all(m.shape==(len(t),) and m.dtype==bool for m in checks),"boolean masks")
        use = checks[0] & checks[1] & checks[2]
        self.n += int(use.sum())
        t = t[use]
        self.nz += int(np.any(t!=0,axis=1).sum())
        self.weight += t.sum(0)
        for i,x in enumerate((a[use],n[use])):
            for j,r in enumerate((x,x*t)):
                self.mass[j,i] += r.sum(0)
                self.abs_mass[j,i] += np.abs(r).sum(0)

    def report(self):
        ans = {"n":self.n,"n_nonzero_T":self.nz,"sum_T":self.weight.tolist()}
        for i,k in enumerate(("count","transport")):
            a,n = self.mass[i]
            ans[k] = dict(sum_A=a.tolist(),sum_N=n.tolist(),
                          abs_sum_A=self.abs_mass[i,0].tolist(),abs_sum_N=self.abs_mass[i,1].tolist(),
                          N_over_A=ratio(n,a),Y_N_over_A=ratio([n@Y],[a@Y])[0])
        return ans


def rel_l1(ref,alt,weight=None):
    a,b = map(_rgb,(ref,alt))
    need(len(a)>0 and a.shape==b.shape,"reference and alternate")
    w = np.ones_like(a) if weight is None else np.asarray(weight,float)
    need(w.shape in [(len(a),),(len(a),1),a.shape] and np.isfinite(w).all() and np.all(w>=0),"weights")
    w = w.reshape(len(a),-1)
    den = (w*np.abs(a)).sum(0)
    num = (w*np.abs(a-b)).sum(0)
    return dict(rgb=ratio(num,den),all=ratio([num.sum()],[den.sum()])[0],
                abs_error=num.tolist(),mass=den.tolist())
