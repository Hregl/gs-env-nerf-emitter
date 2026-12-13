"""§5.3.6 fair benchmark: V3 (PyTorch) vs the fused shell CUDA query.

Timed regions include every step of a complete forward query for each entry
(candidate selection, boundary, packing, kernel, decoding).  Forward and
forward+backward are measured directly; kernel-only time is reported
separately and never used as a speedup denominator.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, boundary_tensors, load_sets, stress_rays, take
from gs_env.shell_cuda import ShellCuda, load_extension

OUT = r"D:/projPaperNew/results/shell_query_53"
SIZES = [8192, 32768, 65536, 200000, 1000000]


def ev():
    return torch.cuda.Event(True)


def timed(fn, warm=5, iters=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = ev(), ev()
        torch.cuda.synchronize()
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    a = np.array(ts)
    return {"median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "n": int(len(a))}


def main():
    os.makedirs(OUT, exist_ok=True)
    light, gs, ix, fe, cfg, q2mod = build()
    B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
    sc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
    sc_d32 = ShellCuda(gs, B, 1.5, 0.6, 64, 32, mode="exit")
    sc_dir = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="direction")
    load_extension()
    sets = {"obj": load_sets()["obj"], "stress": stress_rays(200000, seed=11),
            "cam": load_sets()["cam"]}
    rep = {"sizes": SIZES, "sets": {}, "index": {}}
    for key, s in (("128x64", sc), ("64x32", sc_d32), ("dir128x64", sc_dir)):
        rep["index"][key] = {"k_bin": int(s.ix.k_bin),
                             "count_mean": float(s.ix.counts.double().mean()),
                             "count_max": int(s.ix.counts.max())}
    for sname, (O, D) in sets.items():
        rep["sets"][sname] = {}
        for n in SIZES:
            if n > 1000000:
                continue
            oc, dc = take(O, D, n)
            row = {}
            row["v3"] = timed(lambda: fe.forward(oc, dc, cfg, mode="v3"),
                              iters=10 if n <= 200000 else 3)
            row["cuda"] = timed(lambda: sc.forward(oc, dc, cfg),
                                iters=10 if n <= 200000 else 3)
            row["cuda_64x32"] = timed(lambda: sc_d32.forward(oc, dc, cfg),
                                      iters=10 if n <= 200000 else 3)
            row["cuda_dir"] = timed(lambda: sc_dir.forward(oc, dc, cfg),
                                    iters=10 if n <= 200000 else 3)
            # complete forward + backward (measured directly)
            go = torch.randn(n, 3, dtype=torch.float64, device="cuda")

            def fwd_bwd_v3():
                o = oc.clone().requires_grad_(True)
                d = dc.clone().requires_grad_(True)
                L = fe.forward(o, d, cfg, mode="v3")[0]
                torch.autograd.grad(L, (o, d), go)

            def fwd_bwd_cuda():
                L, aux = sc.forward(oc, dc, cfg)
                o = oc.clone().requires_grad_(True)
                d = dc.clone().requires_grad_(True)
                g = sc.bf.backward_hits(o, d, go, aux, cfg)
                return g

            def fwd_bwd_c4():
                L, aux = sc.forward(oc, dc, cfg)
                return sc.backward(oc, dc, go, aux, cfg)

            if n <= 200000:
                row["v3_fb"] = timed(fwd_bwd_v3, iters=7)
                row["cuda_fb"] = timed(fwd_bwd_cuda, iters=7)
                row["cuda_fb_c4"] = timed(fwd_bwd_c4, iters=7)
            sc.n_calls = 0; sc.n_fallback_calls = 0; sc.fallback_rays = 0
            sc.forward(oc[:min(n, 200000)], dc[:min(n, 200000)], cfg)
            row["fallback_rays"] = sc.fallback_rays
            rep["sets"][sname][str(n)] = row
            print(sname, n, {k: (round(v["median"], 3) if isinstance(v, dict) else v)
                             for k, v in row.items()}, flush=True)
    json.dump(rep, open(os.path.join(OUT, "benchmark.json"), "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
