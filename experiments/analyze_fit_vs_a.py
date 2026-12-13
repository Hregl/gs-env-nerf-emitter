"""§2.64: paired per-frame comparison of the fitted-lamp arm (F) at u48.

Reads the per-image relight dumps written by the F evals
(results/nerf_vs_gs/fit_u48_{env}_perimage.json) together with the existing
A and NeRF u48 dumps, pairs by image_idx, and reports mean +- std of
F - A and F - NeRF per environment and overall, plus the fraction of the
GS-NeRF gap changed.

Writes results/fit_vs_a.json.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results/nerf_vs_gs"
ENVS = ("ballroom", "cathedral_prerotate", "lythwood")


def load(tag, env):
    p = os.path.join(ROOT, f"{tag}_{env}_perimage.json")
    d = json.load(open(p))
    return {int(r["image_idx"]): float(r["psnr"]) for r in d}


def paired(a, b):
    idx = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in idx])
    return float(d.mean()), float(d.std(ddof=1)), len(d), d


def main():
    out = {}
    all_fa, all_fn = [], []
    for env in ENVS:
        A, N, F = load("gs_u48", env), load("nerf_u48", env), load("fit_u48", env)
        fa = paired(F, A)
        fn = paired(F, N)
        an = paired(A, N)
        out[env] = {"F_minus_A": fa[:3], "F_minus_NeRF": fn[:3],
                    "A_minus_NeRF": an[:3],
                    "mean_psnr": {"A": float(np.mean(list(A.values()))),
                                  "F": float(np.mean(list(F.values()))),
                                  "NeRF": float(np.mean(list(N.values())))}}
        all_fa.extend([F[i] - A[i] for i in sorted(set(F) & set(A))])
        all_fn.extend([F[i] - N[i] for i in sorted(set(F) & set(N))])
    all_fa = np.array(all_fa)
    all_fn = np.array(all_fn)
    out["all"] = {"F_minus_A": [float(all_fa.mean()), float(all_fa.std(ddof=1)), len(all_fa)],
                  "F_minus_NeRF": [float(all_fn.mean()), float(all_fn.std(ddof=1)), len(all_fn)],
                  "gap_closed": float(1.0 - abs(all_fn.mean()) / 1.81)}
    json.dump(out, open(r"D:/projPaperNew/results/fit_vs_a.json", "w"), indent=2)
    for env in ENVS:
        r = out[env]
        print(f"{env}: A {r['mean_psnr']['A']:.2f} F {r['mean_psnr']['F']:.2f} "
              f"NeRF {r['mean_psnr']['NeRF']:.2f} | F-A {r['F_minus_A'][0]:+.2f}"
              f"+-{r['F_minus_A'][1]:.2f} F-NeRF {r['F_minus_NeRF'][0]:+.2f}"
              f"+-{r['F_minus_NeRF'][1]:.2f}")
    print(f"all: F-A {all_fa.mean():+.2f}+-{all_fa.std(ddof=1):.2f} n={len(all_fa)} "
          f"F-NeRF {all_fn.mean():+.2f}+-{all_fn.std(ddof=1):.2f} n={len(all_fn)} "
          f"gap closed vs 1.81 dB: {out['all']['gap_closed']*100:.0f}%")


if __name__ == "__main__":
    main()
