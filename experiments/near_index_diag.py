"""Diagnose the near-field angular-index fallback (why 89% of rays fall back).

Uses real rays from the §2.86 dumps (surface + background), builds the index
exactly as the pipeline does for this checkpoint (radius from meta, bound 0.6),
and reports: origin distance b vs the bound, candidate counts per ray, the
fallback split by reason, and the timing of select vs indexed vs brute query.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
from gs_env import GaussianEnv, QueryConfig
from gs_env.angular import AngularIndex
from gs_env.query import query, query_indexed

SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
DUMPS = r"D:/projPaperNew/results/teapot_surface_vs_centre"
SCENE_S = 1.0 / 3.0
M = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
SUB = 20000


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(SHELL, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to(dev) for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    radius = float((ck.get("meta") or {}).get("radius", 1.5))
    idx = AngularIndex(gs, (0.0, 0.0, 0.0), radius, 0.6, support="sigma3")
    print(f"shell n={len(gs)} radius={radius} theta_max={idx.theta_max:.4f} k_bin={idx.k_bin}")

    P, W = [], []
    for v in (19, 89, 179):
        zs = [np.load(os.path.join(DUMPS, f)) for f in sorted(os.listdir(DUMPS))
              if f.startswith(f"v{v}_dump_") and f.endswith(".npz")]
        P.append(np.concatenate([z["p"] for z in zs], 0))
        W.append(np.concatenate([z["wi"] for z in zs], 0))
    P = np.concatenate(P).astype(np.float64); W = np.concatenate(W).astype(np.float64)
    inside = ((P >= 0) & (P <= 1)).all(1)
    rng = np.random.default_rng(0)
    sel = rng.choice(len(P), min(SUB, len(P)), replace=False)
    P, W, inside = P[sel], W[sel], inside[sel]
    # the emitter's GS branch: canonical p -> GL scaled, direction permutation
    pg = ((P * 2 - 1) * SCENE_S) @ M.T
    dg = (-W) @ M.T
    dg /= np.linalg.norm(dg, axis=1, keepdims=True)
    o = torch.tensor(pg, dtype=torch.float64, device=dev)
    d = torch.tensor(dg, dtype=torch.float64, device=dev)
    b = o.norm(dim=1)
    print(f"rays {len(o)}; origin |p|: surface mean {b[torch.tensor(inside, device=dev)].mean():.3f}, "
          f"background mean {b[~torch.tensor(inside, device=dev)].mean():.3f}, "
          f"max {b.max():.3f}; bound 0.6; over-bound {int((b > 0.6).sum())}")

    cfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                      fast_topk=True, candidate_k=64)
    import time
    for k in (64, 128, 192, 256, 512):
        t0 = time.time()
        ix, mask, cnt, fall = idx.select(o, d, k)
        t_sel = time.time() - t0
        fb = fall.cpu().numpy()
        c = cnt.cpu().numpy()
        print(f"k={k:4d}: fallback {fb.mean()*100:5.1f}% "
              f"(over-bound {int((b > 0.6).sum())}, cnt>k {int((c > k).sum())}); "
              f"cnt mean {c.mean():.1f} p90 {np.percentile(c,90):.0f} p99 {np.percentile(c,99):.0f} "
              f"max {c.max()}; select {t_sel*1000:.0f} ms")
        if k in (64, 192):
            print("   fallback split: surface %.1f%% background %.1f%%" %
                  (100*fb[inside].mean(), 100*fb[~inside].mean()))

    # timing: indexed vs brute on this ray set
    for k in (64, 192):
        cfgk = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                           fast_topk=True, candidate_k=k)
        torch.cuda.synchronize() if dev == "cuda" else None
        t0 = time.time()
        with torch.no_grad():
            L = query_indexed(gs, o, d, idx, cfg=cfgk)
        torch.cuda.synchronize() if dev == "cuda" else None
        print(f"indexed k={k}: {time.time()-t0:.2f} s for {len(o)} rays "
              f"({(time.time()-t0)/len(o)*1e6:.2f} us/ray)")
    t0 = time.time()
    with torch.no_grad():
        Lb = query(gs, o, d, cfg=QueryConfig(max_depth=2, support="sigma3", chunk_size=8192))
    torch.cuda.synchronize() if dev == "cuda" else None
    print(f"brute: {time.time()-t0:.2f} s ({ (time.time()-t0)/len(o)*1e6:.2f} us/ray)")
    # accuracy of indexed vs brute (only where not fallback, and overall)
    cfg64 = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                        fast_topk=True, candidate_k=64)
    Li = query_indexed(gs, o, d, idx, cfg=cfg64)
    rel = ((Li - Lb).abs().mean() / Lb.abs().mean().clamp_min(1e-9)).item()
    print(f"indexed(k=64) vs brute relL1 {rel:.5f}; fallback inside query_indexed recomputed")


if __name__ == "__main__":
    main()
