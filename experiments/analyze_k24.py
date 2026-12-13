"""§2.47: K=1 vs K=16 over the first 24 updates of the original schedule.

Reads the eval artefacts (results/k24_eval/) and the checkpoints, and reports:
  * surface albedo mean RGB (vs 0.50) per state;
  * held-out foreground PSNR (20 frames, 64x64, tonemap, GT mask);
  * relight PSNR per official env map and mean, with the mean's standard error;
  * the paired K16 - K1 difference at update 24.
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
STATES = ("init", "k1_u8", "k1_u24", "k16_u8", "k16_u24")
CKPT = {
    "init": REPO + "/outputs/synthetic/pair_init_exact/sdf-nerfacto/pair_anneal/nerfstudio_models/step-000000000.ckpt",
    "k1_u8": REPO + "/outputs/synthetic/pair_gs_k1_24/sdf-nerfacto/pair_k1_24/nerfstudio_models/step-000000007.ckpt",
    "k1_u24": REPO + "/outputs/synthetic/pair_gs_k1_24/sdf-nerfacto/pair_k1_24/nerfstudio_models/step-000000023.ckpt",
    "k16_u8": REPO + "/outputs/synthetic/pair_gs_k16_24/sdf-nerfacto/pair_k16_24/nerfstudio_models/step-000000007.ckpt",
    "k16_u24": REPO + "/outputs/synthetic/pair_gs_k16_24/sdf-nerfacto/pair_k16_24/nerfstudio_models/step-000000023.ckpt",
}
KS = "SamplingIntegrator.sdf.data"
KA = "diffuse-bsdf.reflectance.volume.data"
BAND = 0.02


def heldout_fg(tag):
    files = sorted(glob.glob(os.path.join(ROOT, "k24_eval", tag, "*.exr")))
    ps = []
    for f in files:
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
    return float(np.mean(ps)), float(np.std(ps) / np.sqrt(max(len(ps), 1))), len(ps)


def relight(tag):
    out = {}
    for e in ENVS:
        p = os.path.join(ROOT, "k24_eval", f"{tag}_{e}", "metric.json")
        if os.path.exists(p):
            r = json.load(open(p))["results"]
            out[e] = {"psnr": r["psnr"],
                      "se": r["psnr_std"] / np.sqrt(20)}
    out["mean"] = float(np.mean([out[e]["psnr"] for e in ENVS])) if out else None
    out["mean_se"] = float(np.sqrt(sum(out[e]["se"] ** 2 for e in ENVS)) / 9) if out else None
    return out


def albedo(tag):
    ck = torch.load(CKPT[tag], map_location="cpu", weights_only=False)["pipeline"]
    s = ck[KS].numpy()[..., 0]
    a = ck[KA].numpy()[..., :3]
    sdf0 = torch.load(CKPT["init"], map_location="cpu", weights_only=False)["pipeline"][KS].numpy()[..., 0]
    if s.shape != sdf0.shape:
        f = [t / x for t, x in zip(sdf0.shape, s.shape)]
        sdf0 = zoom(sdf0, f, order=1)
    band = np.abs(sdf0) < BAND
    return [float(x) for x in a[band].mean(0)], [float(x) for x in (a[band] - 0.5).mean(0)]


def main():
    out = {}
    for t in STATES:
        h, hse, n = heldout_fg(t)
        rel = relight(t)
        alb, d = albedo(t)
        out[t] = {"heldout_fg": h, "heldout_se": hse, "n": n,
                  "albedo": alb, "albedo_minus_050": d, "relight": rel}
    k1, k16 = out["k1_u24"], out["k16_u24"]
    pair = {e: k16["relight"][e]["psnr"] - k1["relight"][e]["psnr"] for e in ENVS}
    pair["mean"] = k16["relight"]["mean"] - k1["relight"]["mean"]
    pair["noise"] = float(np.sqrt(k16["relight"]["mean_se"] ** 2
                                  + k1["relight"]["mean_se"] ** 2))
    out["paired_k16_minus_k1_u24"] = {
        "relight_per_env": {e: pair[e] for e in ENVS},
        "relight_mean": pair["mean"],
        "relight_mean_noise": pair["noise"],
        "heldout_fg": k16["heldout_fg"] - k1["heldout_fg"]}
    json.dump(out, open(os.path.join(ROOT, "k24_summary.json"), "w"), indent=2)
    for t in STATES:
        r = out[t]
        print(f"{t}: albedo {np.round(r['albedo'],3)} (d0.5 {np.round(r['albedo_minus_050'],3)}) "
              f"heldout fg {r['heldout_fg']:.2f}±{r['heldout_se']:.2f} "
              f"relight {np.round([r['relight'][e]['psnr'] for e in ENVS],2)} "
              f"mean {r['relight']['mean']:.2f}")
    p = out["paired_k16_minus_k1_u24"]
    print("K16-K1 u24: relight", {e: round(p["relight_per_env"][e], 2) for e in ENVS},
          "mean", round(p["relight_mean"], 2), "±", round(p["relight_mean_noise"], 2),
          "heldout", round(p["heldout_fg"], 2))


if __name__ == "__main__":
    main()
