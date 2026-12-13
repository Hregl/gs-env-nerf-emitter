"""§2.70: multi-view measurement of the near lamp (observed vs model A).

For every training camera that sees the chandelier (the fit's inlier frames)
and every held-out eval frame that sees it, a region around the full lamp
image (bright bbox + 30 px) is integrated after subtracting a local annular
background; the luminance centroid, the apparent angular size (geometric mean
of the background-subtracted second moments) and the linear RGB integral
(radiance * sr) are recorded.  The model side projects the 86 near-lamp
Gaussians analytically (flux_i = L_i * opacity_i * 2 pi (s_i/d_i)^2, ignoring
compositing overlap) and produces the same three quantities.

Writes results/lamp_region_measure.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

import head_depth_phase1 as H
import head_phase2b_lamp as P2

ROOT = r"D:/projPaperNew/results"
DATA = (r"D:/projPaperNew/third_party/nerf-emitter-main/data/"
        "instant-ngp/head_in_staircase_v2_rotated")
MARGIN = 30
RING = 60
SH_C0 = 0.28209479177387814


def measure_image(img, st, mask_img):
    x0, x1, y0, y1 = st["bbox"]
    x0 = max(0, x0 - MARGIN); x1 = min(H.W - 1, x1 + MARGIN)
    y0 = max(0, y0 - MARGIN); y1 = min(H.H - 1, y1 + MARGIN)
    reg = img[y0:y1 + 1, x0:x1 + 1]
    # annulus: the bbox expanded by RING, minus the region
    ax0 = max(0, x0 - RING); ax1 = min(H.W - 1, x1 + RING)
    ay0 = max(0, y0 - RING); ay1 = min(H.H - 1, y1 + RING)
    ann = img[ay0:ay1 + 1, ax0:ax1 + 1].copy()
    ann_mask = np.zeros(ann.shape[:2], bool)
    ann_mask[(y0 - ay0):(y1 - ay0 + 1), (x0 - ax0):(x1 - ax0 + 1)] = True
    ann_ok = (~ann_mask) & (~mask_img[ay0:ay1 + 1, ax0:ax1 + 1])
    bkg = np.median(ann[ann_ok], axis=0) if ann_ok.any() else np.median(
        ann.reshape(-1, 3), axis=0)
    sub = reg - bkg[None, None, :]
    lum = sub.mean(-1)
    om = 1.0 / (H.F ** 2)
    I = (sub.sum((0, 1)) * om).tolist()
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    w = np.clip(lum, 0, None)
    if w.sum() <= 0:
        return None
    cu = float((w * xs).sum() / w.sum()); cv = float((w * ys).sum() / w.sum())
    du = xs - cu; dv = ys - cv
    suu = float((w * du * du).sum() / w.sum()); svv = float((w * dv * dv).sum() / w.sum())
    suv = float((w * du * dv).sum() / w.sum())
    det = max(suu * svv - suv * suv, 0.0)
    sigma_px = math.sqrt(math.sqrt(det))
    alpha = sigma_px / H.F
    return {"region": [int(x0), int(x1), int(y0), int(y1)],
            "centroid_uv": [cu, cv], "alpha_rad": alpha,
            "integral_rgb": I, "bkg": bkg.tolist(), "n_px": int(reg.shape[0] * reg.shape[1])}


def main():
    H.DATA = DATA
    P2.DATA = DATA
    Ms, _ = H.load_frames()
    d = torch.load(os.path.join(ROOT, "head_env_final_near.pt"), map_location="cpu",
                   weights_only=False)
    n_far = int(d["meta"]["n_far"])
    lamp_c = d["centers"][n_far:].double().numpy() / P2.SCENE_SCALE  # world
    lamp_s = d["scales"][n_far:].double().numpy() / P2.SCENE_SCALE
    lamp_op = d["opacities"][n_far:].double().numpy()
    lamp_rad = (0.5 + SH_C0 * d["sh"][n_far:, 0, :].double().numpy())
    s_mean = lamp_s.mean(1)

    fit = d["meta"]["fit"]
    train_frames = [int(i) for i in fit["frames"]]
    hold_frames = []
    for i in P2.EVAL_FRAMES:
        st = H.bright_stats(i)
        if st is not None and st["n"] >= H.MIN_BRIGHT:
            hold_frames.append(int(i))

    out = {"margin_px": MARGIN, "ring_px": RING, "train": {}, "heldout": {}}
    for name, frames in (("train", train_frames), ("heldout", hold_frames)):
        for i in frames:
            img, m = H.load_image(i)
            st = H.bright_stats(i)
            if st is None:
                continue
            obs = measure_image(img, st, m)
            if obs is None:
                continue
            # model A: analytic projection of the lamp Gaussians
            R, C = H.cam(Ms[i])
            pc = lamp_c - C[None]
            dist = np.linalg.norm(pc, axis=1)
            proj, ok = [], np.zeros(len(pc), bool)
            for k in range(len(pc)):
                p = H.project(Ms[i], lamp_c[k])
                if p is not None:
                    proj.append(p); ok[k] = True
                else:
                    proj.append([np.nan, np.nan])
            proj = np.array(proj)
            flux = lamp_rad * lamp_op[:, None] * (2 * np.pi * (s_mean / dist) ** 2)[:, None]
            flux = flux[ok]; pp = proj[ok]
            w = flux.mean(-1)
            cen = (pp * w[:, None]).sum(0) / w.sum()
            du = pp[:, 0] - cen[0]; dv = pp[:, 1] - cen[1]
            suu = (w * du * du).sum() / w.sum(); svv = (w * dv * dv).sum() / w.sum()
            suv = (w * du * dv).sum() / w.sum()
            det_m = max(suu * svv - suv * suv, 0.0)
            sig_dot = det_m ** 0.25 / H.F
            model = {"centroid_uv": cen.tolist(),
                     "alpha_rad": sig_dot,
                     "integral_rgb": flux.sum(0).tolist()}
            out[name][str(i)] = {"observed": obs, "modelA": model}
            if name == "train":
                e_c = math.hypot(obs["centroid_uv"][0] - cen[0],
                                 obs["centroid_uv"][1] - cen[1])
                r_int = np.array(model["integral_rgb"]) / np.maximum(np.array(obs["integral_rgb"]), 1e-12)
                print(f"cam {i}: centroid err {e_c:.1f}px, alpha obs {math.degrees(obs['alpha_rad']):.2f} "
                      f"model {math.degrees(sig_dot):.2f} deg, int ratio {np.round(r_int, 2)}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "lamp_region_measure.json"), "w"), indent=2)
    # summary
    for name in ("train", "heldout"):
        rows = out[name].values()
        e = [math.hypot(r["observed"]["centroid_uv"][0] - r["modelA"]["centroid_uv"][0],
                        r["observed"]["centroid_uv"][1] - r["modelA"]["centroid_uv"][1])
             for r in rows]
        ratio = [np.mean(np.array(r["modelA"]["integral_rgb"]) /
                         np.maximum(np.array(r["observed"]["integral_rgb"]), 1e-12))
                 for r in rows]
        al = [r["observed"]["alpha_rad"] / max(r["modelA"]["alpha_rad"], 1e-12) for r in rows]
        print(f"{name}: n={len(e)} centroid median {np.median(e):.1f}px | "
              f"integral ratio (model/obs) median {np.median(ratio):.3f} | "
              f"alpha ratio (obs/model) median {np.median(al):.2f}")


if __name__ == "__main__":
    main()
