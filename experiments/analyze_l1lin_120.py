"""§2.51: linear-L1 arm at u72 / u96 / u120.

Reports per state: surface albedo mean RGB, held-out foreground PSNR, relight
per official env map and mean, with the per-frame standard error; and the
u120 vs u48 paired difference.  References: relative-L1 u120 20.75, linear-L1
u48 22.95 (held-out 22.45), true init 22.50 (held-out 21.55), bar 23.50.
"""
import glob
import json
import os

import cv2
import numpy as np
import torch
from scipy.ndimage import zoom

ROOT = r"D:/projPaperNew/results"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
ENVS = ("ballroom", "cathedral_prerotate", "lythwood")
STATES = {"u48": 47, "u72": 71, "u96": 95, "u120": 119}
BAND = 0.02


def heldout(tag):
    ps = []
    for f in sorted(glob.glob(os.path.join(ROOT, "k24_eval", tag, "*.exr"))):
        n = os.path.basename(f)
        a = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        b = cv2.imread(os.path.join(DATA, "images", n), cv2.IMREAD_UNCHANGED)
        m = cv2.imread(os.path.join(DATA, "masks", n.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)
        if a is None or b is None or m is None:
            continue
        a = a[..., ::-1].astype(np.float64)
        b = b[..., ::-1].astype(np.float64)
        m = cv2.resize(m[..., 0], (64, 64), interpolation=cv2.INTER_NEAREST) > 128
        a = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA)
        ta = a / (1 + a); tb = b / (1 + b)
        if m.any():
            ps.append(10 * np.log10(1 / max(float(((ta[m] - tb[m]) ** 2).mean()), 1e-12)))
    return float(np.mean(ps)), float(np.std(ps) / np.sqrt(len(ps)))


def relight(tag):
    out = {}
    for e in ENVS:
        p = os.path.join(ROOT, "k24_eval", f"{tag}_{e}", "metric.json")
        r = json.load(open(p))["results"]
        out[e] = {"psnr": r["psnr"], "se": r["psnr_std"] / np.sqrt(20)}
    out["mean"] = float(np.mean([out[e]["psnr"] for e in ENVS]))
    out["mean_se"] = float(np.sqrt(sum(out[e]["se"] ** 2 for e in ENVS)) / 9)
    return out


def albedo(step):
    p = (REPO + "/outputs/synthetic/pair_gs_k16_l1lin/sdf-nerfacto/pair_k16_l1lin"
         f"/nerfstudio_models/step-{step:09d}.ckpt")
    ck = torch.load(p, map_location="cpu", weights_only=False)["pipeline"]
    s = ck["SamplingIntegrator.sdf.data"].numpy()[..., 0]
    a = ck["diffuse-bsdf.reflectance.volume.data"].numpy()[..., :3]
    sdf0 = torch.load(REPO + "/outputs/synthetic/pair_init_exact/sdf-nerfacto"
                      "/pair_anneal/nerfstudio_models/step-000000000.ckpt",
                      map_location="cpu", weights_only=False)["pipeline"]["SamplingIntegrator.sdf.data"].numpy()[..., 0]
    if s.shape != sdf0.shape:
        sdf0 = zoom(sdf0, [t / x for t, x in zip(sdf0.shape, s.shape)], order=1)
    band = np.abs(sdf0) < BAND
    return [float(x) for x in a[band].mean(0)]


def main():
    out = {}
    for tag, step in STATES.items():
        if tag == "u48":
            h, hse = 22.45, 1.12
            rel = {"ballroom": {"psnr": 24.43}, "cathedral_prerotate": {"psnr": 23.43},
                   "lythwood": {"psnr": 20.98}}
            rel["mean"] = float(np.mean([rel[e]["psnr"] for e in ENVS]))
        else:
            h, hse = heldout(f"l1lin_{tag}")
            rel = relight(f"l1lin_{tag}")
        out[tag] = {"heldout_fg": h, "heldout_se": hse,
                    "relight": {e: rel[e]["psnr"] for e in ENVS},
                    "relight_mean": rel["mean"],
                    "albedo": albedo(step)}
    u48, u120 = out["u48"], out["u120"]
    pair = {e: u120["relight"][e] - u48["relight"][e] for e in ENVS}
    pair["mean"] = u120["relight_mean"] - u48["relight_mean"]
    out["u120_minus_u48"] = {"per_env": pair, "heldout": u120["heldout_fg"] - u48["heldout_fg"]}
    json.dump(out, open(os.path.join(ROOT, "l1lin_120_summary.json"), "w"), indent=2)
    for tag in ("u48", "u72", "u96", "u120"):
        r = out[tag]
        print(f"{tag}: albedo {np.round(r['albedo'],3)} heldout {r['heldout_fg']:.2f}±{r['heldout_se']:.2f} "
              f"relight {np.round([r['relight'][e] for e in ENVS],2)} mean {r['relight_mean']:.2f}")
    print("u120-u48: relight", {e: round(pair[e], 2) for e in ENVS},
          "mean", round(pair["mean"], 2), "heldout", round(out['u120_minus_u48']['heldout'], 2))


if __name__ == "__main__":
    main()
