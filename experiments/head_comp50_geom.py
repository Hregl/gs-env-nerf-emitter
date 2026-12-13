"""§5.0.1 independent geometry diagnosis of near-lamp compositing depth.

Equal-area samples of the locked lamp ellipse (rays from the GL origin), the
deployed compositing rules re-implemented in NumPy, and the K = 1, 2, 4, 8,
13 profile.  Checks the external reference numbers and the sampling noise.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew")
from gs_env.nearfield_50 import (W_LUM, composite, ellipse_rays, load_light,
                                 summarize)

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"
REF = {2: (41.743, 508.295), 4: (8.050, 533.521),
       8: (0.806, 540.764), 13: (0.806, 540.825)}


def main():
    os.makedirs(OUT, exist_ok=True)
    light = load_light(LIGHT)
    n = 100000
    rep = {"n_rays": n, "reference": {str(k): v for k, v in REF.items()},
           "seeds": {}}
    # ---- near-only, five seeds: the reference protocol
    for seed in range(5):
        o, d, X, Y = ellipse_rays(light, n=n, seed=seed)
        rows = {}
        for K in (1, 2, 3, 4, 6, 8, 10, 13):
            L, aux = composite(o, d, light, K=K, near_only=True, want_aux=True)
            s = summarize(L, tag=f"near K={K}")
            lum = L @ W_LUM
            rows[K] = {
                "zero_frac": s["zero_frac"], "mean": s["mean"],
                "p50": s["median_nonzero"], "p90": s["p90_nonzero"],
                "sum": s["sum"],
                "first_zero": float(np.mean(aux["first_e"] <= 0)),
                "first2_zero": float(np.mean((aux["first_e"] <= 0)
                                             & (aux["second_e"] <= 0))),
                "depth_mean": float(aux["depth"].mean()),
                "beta_mean": float(aux["beta"].mean()),
                "n_valid_mean": float(aux["n_valid"].mean()),
            }
        rep["seeds"][str(seed)] = {"K": {str(k): v for k, v in rows.items()}}
        if seed == 0:
            # per-ray dump for heatmaps and the class analysis
            lum0 = L @ W_LUM
            np.savez_compressed(
                os.path.join(OUT, "ellipse_rays.npz"),
                X=X, Y=Y, **{f"lum_K{k}": (composite(o, d, light, K=k,
                                                     near_only=True) @ W_LUM)
                             for k in (2, 4, 8, 13)})
            # truncation classes at K=2
            L2 = composite(o, d, light, K=2, near_only=True)
            L13 = composite(o, d, light, K=13, near_only=True)
            l2, l13 = L2 @ W_LUM, L13 @ W_LUM
            rep["classes_seed0"] = {
                "zero2_not13": float(np.mean((l2 <= 0) & (l13 > 0))),
                "zero2_and13": float(np.mean((l2 <= 0) & (l13 <= 0))),
                "partial2_vs_13": float(np.mean((l2 > 0) & (l13 > l2 * 1.01))),
                "truncated_energy_frac": float((l13 - l2).sum() / max(l13.sum(), 1e-12)),
            }
            # per-K residual against the full K=13 radiance
            rep["residual_vs_K13"] = {
                str(k): float(np.abs(composite(o, d, light, K=k, near_only=True)
                                     @ W_LUM - l13).mean())
                for k in (1, 2, 3, 4, 6, 8, 10)}
        print(f"[seed {seed}] " + " ".join(
            f"K{k}:{rows[k]['zero_frac']*100:.3f}%/{rows[k]['mean']:.2f}"
            for k in (2, 4, 8, 13)), flush=True)

    # ---- all-Gaussian composite on a 10k subset (shell contribution)
    o, d, X, Y = ellipse_rays(light, n=10000, seed=0)
    for K in (2, 4, 8, 13):
        L = composite(o, d, light, K=K, near_only=False)
        s = summarize(L)
        rep.setdefault("all_K", {})[str(K)] = {
            "zero_frac": s["zero_frac"], "mean": s["mean"]}
        print(f"[all gaussians] K{K} zero {s['zero_frac']*100:.3f}% mean {s['mean']:.2f}",
              flush=True)
    # shell-only (no local) for the background reference
    L = composite(o, d, light, K=13, near_only=False)
    rep["all_K_note"] = "all-Gaussian numbers include the shell; near-only is the reference"
    json.dump(rep, open(os.path.join(OUT, "geom.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
