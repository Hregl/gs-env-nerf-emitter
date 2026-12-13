"""§2.68: paired per-frame comparison of the trainable-light arm at u48.

Compares light_u48 against gs_u48 (frozen-light control, both from the same
u24 state) and nerf_u48 on the three official env maps, and reports the
held-out foreground.

Writes results/light_vs_a.json.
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
    fa_all, fn_all = [], []
    for env in ENVS:
        A, N, X = load("gs_u48", env), load("nerf_u48", env), load("light_u48", env)
        idx = sorted(set(A) & set(N) & set(X))
        fa = np.array([X[i] - A[i] for i in idx])
        fn = np.array([X[i] - N[i] for i in idx])
        out[env] = {"mean_psnr": {"frozen": float(np.mean(list(A.values()))),
                                  "light": float(np.mean(list(X.values()))),
                                  "NeRF": float(np.mean(list(N.values())))},
                    "light_minus_frozen": [float(fa.mean()), float(fa.std(ddof=1)),
                                           len(fa), int((fa > 0).sum())],
                    "light_minus_NeRF": [float(fn.mean()), float(fn.std(ddof=1)),
                                         len(fn), int((fn > 0).sum())]}
        fa_all.extend(fa); fn_all.extend(fn)
    fa, fn = np.array(fa_all), np.array(fn_all)
    out["all"] = {"light_minus_frozen": [float(fa.mean()), float(fa.std(ddof=1)),
                                         len(fa), int((fa > 0).sum())],
                  "light_minus_NeRF": [float(fn.mean()), float(fn.std(ddof=1)),
                                       len(fn), int((fn > 0).sum())]}
    json.dump(out, open(r"D:/projPaperNew/results/light_vs_a.json", "w"), indent=2)
    for env in ENVS:
        r = out[env]
        print(f"{env}: frozen {r['mean_psnr']['frozen']:.2f} light {r['mean_psnr']['light']:.2f} "
              f"NeRF {r['mean_psnr']['NeRF']:.2f} | light-frozen "
              f"{r['light_minus_frozen'][0]:+.2f}+-{r['light_minus_frozen'][1]:.2f} "
              f"({r['light_minus_frozen'][3]}/{r['light_minus_frozen'][2]}) | light-NeRF "
              f"{r['light_minus_NeRF'][0]:+.2f}+-{r['light_minus_NeRF'][1]:.2f}")
    print(f"all: light-frozen {fa.mean():+.2f}+-{fa.std(ddof=1):.2f} "
          f"({int((fa>0).sum())}/{len(fa)} better); light-NeRF {fn.mean():+.2f}+-{fn.std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
