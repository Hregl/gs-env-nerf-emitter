"""Print the Teapot NeRF baseline numbers from the command line.

Reads:
  outputs/.../v1/config.yml timestamps from the training log (wall time)
  results/.../v1/{lythwood,ballroom,cathedral_prerotate}/metric.json  (relight)
  results/.../v1/novel_view/*.exr vs the scene images (novel view, sRGB +
  foreground-mask PSNR/SSIM, the convention of nerfstudio's eval with
  hdr=True and eval_use_mask=True)

Usage: python experiments/report_teapot_baseline.py
"""
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
BASE = (REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2/"
        "sdf-nerfacto/v1")
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")


def linear_to_srgb(x):
    x = np.maximum(x, 0.0)
    return np.where(x <= 0.0031308, 12.92 * x,
                    1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def main():
    lines = []
    # ---- relight
    ps = []
    for env in ENVS:
        d = json.load(open(os.path.join(BASE, env, "metric.json")))["results"]
        ps.append(d["psnr"])
        lines.append(f"relight {env:20s} psnr {d['psnr']:.3f}  ssim {d['ssim']:.4f}  "
                     f"lpips {d['lpips']:.4f}  mape {d['mape']:.4f}")
    lines.append(f"relight MEAN          psnr {np.mean(ps):.3f}")
    # ---- novel view: official eval.py metric if present, else the EXRs
    nm = os.path.join(BASE, "novel_metric.json")
    if os.path.exists(nm):
        d = json.load(open(nm))["results"]
        lines.append(f"novel_view (official eval.py, spp default)  psnr {d['psnr']:.3f} "
                     f"+- {d['psnr_std']:.3f}  ssim {d['ssim']:.4f}  lpips {d['lpips']:.4f}")
    pred_files = sorted(glob.glob(os.path.join(BASE, "novel_view", "*.exr")))
    psnrs, ssims = [], []
    for f in pred_files:
        name = os.path.basename(f)
        pred = cv2.imread(f, cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        gt = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        mask = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[..., 0]
        fg = mask > 128
        if not fg.any():
            continue
        p = linear_to_srgb(pred[fg]); g = np.clip(linear_to_srgb(gt[fg]), 0, 1)
        mse = float(((p - g) ** 2).mean())
        psnrs.append(10 * np.log10(1.0 / max(mse, 1e-12)))
        # simple global SSIM on the masked pixels (per-channel mean)
        x = p.reshape(-1, 3); y = g.reshape(-1, 3)
        mx, my = x.mean(0), y.mean(0)
        vx, vy = x.var(0), y.var(0)
        cov = ((x - mx) * (y - my)).mean(0)
        ssims.append(float((((2 * mx * my + 0.01 ** 2) * (2 * cov + 0.03 ** 2)) /
                            ((mx ** 2 + my ** 2 + 0.01 ** 2) * (vx + vy + 0.03 ** 2))).mean()))
    if psnrs:
        lines.append(f"render.py EXR (reference only)     psnr {np.mean(psnrs):.3f}  "
                     f"(spp256 render, unclamped; not the eval.py convention)")
    else:
        lines.append("novel_view: no rendered EXRs")
    # ---- wall time from the training log
    ts = []
    for line in open(r"D:/projPaperNew/tools/teapot_nerf_train.log", encoding="utf-8", errors="ignore"):
        m = re.match(r"\[(\d\d):(\d\d):(\d\d)\]", line)
        if m:
            ts.append(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)))
    if len(ts) >= 2:
        # handle midnight wrap
        dur = ts[-1] - ts[0]
        if dur < 0:
            dur += 24 * 3600
        lines.append(f"train wall            {dur/3600:.2f} h  (2320 steps, 1 GPU)")
    # ---- artifacts
    mesh = os.path.join(BASE, "sdf_marching_cubes_mesh.ply")
    if os.path.exists(mesh):
        lines.append(f"mesh                  {os.path.getsize(mesh)/1e6:.1f} MB "
                     f"{os.path.basename(mesh)} (simplification skipped: pymeshlab missing)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
