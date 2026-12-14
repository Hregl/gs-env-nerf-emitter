"""Paired scorer for native Head 5.8 score JSONs. Requires only NumPy.
Quality scores come from Mitsuba + the existing official evaluator.
The wall_s column is comparable only if the renderer used matching timers.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from audit58 import HOSTS, FRAMES, METRICS, load_scores, need

SPP = {"A256":256, "O256":256, "A1024":1024, "O1024":1024, "A4096":4096,"N256":256}
COLUMNS = METRICS + ["wall_s"]
LIT = np.isin(FRAMES, "0016 0041 0054 0078 0091 0116 0128 0178".split())


def two_seed(a,b,truth,mask):
    """Raw linear RGB. Treat the chosen mask as fixed across all arms."""
    a,b,t = (np.asarray(x,dtype=np.float64) for x in (a,b,truth))
    m = np.asarray(mask)
    need(a.shape == b.shape == t.shape and a.ndim == 3 and a.shape[-1]==3, "RGB shapes")
    need(m.dtype==bool and m.shape==a.shape[:2] and m.any(), "foreground mask")
    need(all(np.isfinite(x).all() for x in (a,b,t)),"finite RGB")
    r,s = a[m]-t[m], b[m]-t[m]
    v = np.mean((r-s)**2)*0.5
    c = np.mean(r*s)
    mse = 0.5*np.mean(r*r+s*s)
    np.testing.assert_allclose(c+v,mse,rtol=1e-10,atol=1e-12)
    return {"mean_single_seed_mse":float(mse), "variance":float(v),
            "cross_residual":float(c), "pixels":int(m.sum())}


def index_matrix():
    rng = np.random.default_rng(58)
    return (rng.integers(0,4,(10000,4,4))+np.arange(4)[None,:,None]*4).reshape(-1,16)


def delta(q,idx):
    need(q.shape==(16,2,len(COLUMNS)) and np.isfinite(q).all(),"metric array")
    frames = q.mean(1)
    ps = frames[:,0]
    return dict(mean=dict(zip(COLUMNS,frames.mean(0).tolist())),
                median_db=float(np.median(ps)),wins=int((ps>0).sum()),
                ci_db=np.percentile(ps[idx].mean(1),[2.5,97.5]).tolist(),
                seed_db=q[:,:,0].mean(0).tolist(), group_db=ps.reshape(4,4).mean(1).tolist(),
                group_seed_db=q[:,:,0].reshape(4,4,2).mean(1).tolist(),
                L20_nonempty_db=float(ps[LIT].mean()),L20_empty_db=float(ps[~LIT].mean()),
                frame_db=dict(zip(FRAMES,ps.tolist())))


def analyze(z):
    idx = index_matrix()
    diffs = {b+"-"+a: z[b]-z[a] for b,a in [
        ("O256","A256"),("O1024","A1024"),("A1024","A256"),("O1024","O256"),
        ("A4096","A1024"),("A4096","A256"),("A256","N256"),("A1024","N256"),("A4096","N256")]}
    diffs["gap_shrink"] = diffs["O256-A256"]-diffs["O1024-A1024"]
    np.testing.assert_allclose(diffs["gap_shrink"],diffs["A1024-A256"]-diffs["O1024-O256"],atol=1e-9)
    result = {k:delta(d,idx) for k,d in diffs.items()}
    d0 = result["O256-A256"]["mean"]["psnr"]
    result["shrink_fraction"] = result["gap_shrink"]["mean"]["psnr"]/d0 if d0>0 else None
    times = {k:v[:,:,-1] for k,v in z.items()}
    result["absolute_mean"] = {k:dict(zip(COLUMNS,v.mean((0,1)).tolist())) for k,v in z.items()}
    result["times_s"] = {k:dict(mean=float(v.mean()),median=float(np.median(v)),
                                  p90=float(np.percentile(v,90))) for k,v in times.items()}
    result["N256_over_A_time"] = {k:float(times["N256"].sum()/times[k].sum())
                                  for k in ("A256","A1024","A4096")}
    return result


def score(root):
    out = {}
    for h in HOSTS:
        z = {t:load_scores(Path(root)/(h+"_"+t+".json"),h,t,n) for t,n in SPP.items()}
        out[h] = analyze(z)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out",required=True)
    args = p.parse_args()
    ans = score(args.eval_dir)
    Path(args.out).write_text(json.dumps(ans,allow_nan=False,indent=2)+"\n",encoding="utf8")
    for h,x in ans.items():
        print(h,{k:round(x[k]["mean"]["psnr"],5) for k in
              ("O256-A256","O1024-A1024","gap_shrink","A256-N256","A4096-N256")})
        print("N256/A time",x["N256_over_A_time"])
