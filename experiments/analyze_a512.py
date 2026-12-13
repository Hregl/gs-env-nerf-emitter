"""§2.66: paired per-frame comparison of the A/512 arm at u48.

Compares a512_u48 against gs_u48 (A/128) and nerf_u48 on the three official
env maps, using the per-image relight dumps, and reports the held-out
foreground PSNR.

Usage: python experiments/analyze_a512.py
Writes results/a512_vs_a.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew/experiments")
ROOT = r"D:/projPaperNew/results/nerf_vs_gs"
ENVS = ("ballroom", "cathedral_prerotate", "lythwood")


def load(tag, env):
    d = json.load(open(os.path.join(ROOT, f"{tag}_{env}_perimage.json")))
    return {int(r["image_idx"]): float(r["psnr"]) for r in d}


def main():
    out = {}
    fa_all, fn_all, an_all = [], [], []
    for env in ENVS:
        A, N, X = load("gs_u48", env), load("nerf_u48", env), load("a512_u48", env)
        idx = sorted(set(A) & set(N) & set(X))
        fa = np.array([X[i] - A[i] for i in idx])
        fn = np.array([X[i] - N[i] for i in idx])
        an = np.array([A[i] - N[i] for i in idx])
        out[env] = {"mean_psnr": {"A128": float(np.mean(list(A.values()))),
                                  "A512": float(np.mean(list(X.values()))),
                                  "NeRF": float(np.mean(list(N.values())))},
                    "A512_minus_A128": [float(fa.mean()), float(fa.std(ddof=1)), len(fa),
                                        int((fa > 0).sum())],
                    "A512_minus_NeRF": [float(fn.mean()), float(fn.std(ddof=1)), len(fn),
                                        int((fn > 0).sum())],
                    "A128_minus_NeRF": [float(an.mean()), float(an.std(ddof=1)), len(an)]}
        fa_all.extend(fa); fn_all.extend(fn); an_all.extend(an)
    fa, fn, an = np.array(fa_all), np.array(fn_all), np.array(an_all)
    out["all"] = {"A512_minus_A128": [float(fa.mean()), float(fa.std(ddof=1)), len(fa), int((fa > 0).sum())],
                  "A512_minus_NeRF": [float(fn.mean()), float(fn.std(ddof=1)), len(fn), int((fn > 0).sum())],
                  "A128_minus_NeRF": [float(an.mean()), float(an.std(ddof=1)), len(an)]}
    json.dump(out, open(r"D:/projPaperNew/results/a512_vs_a.json", "w"), indent=2)
    for env in ENVS:
        r = out[env]
        print(f"{env}: A128 {r['mean_psnr']['A128']:.2f} A512 {r['mean_psnr']['A512']:.2f} "
              f"NeRF {r['mean_psnr']['NeRF']:.2f} | 512-128 {r['A512_minus_A128'][0]:+.2f}"
              f"+-{r['A512_minus_A128'][1]:.2f} ({r['A512_minus_A128'][3]}/{r['A512_minus_A128'][2]})"
              f" 512-NeRF {r['A512_minus_NeRF'][0]:+.2f}+-{r['A512_minus_NeRF'][1]:.2f}")
    print(f"all: 512-128 {fa.mean():+.2f}+-{fa.std(ddof=1):.2f} ({int((fa>0).sum())}/{len(fa)} better) "
          f"512-NeRF {fn.mean():+.2f}+-{fn.std(ddof=1):.2f} | A128-NeRF {an.mean():+.2f}")


if __name__ == "__main__":
    main()
