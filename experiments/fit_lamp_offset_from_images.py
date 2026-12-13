"""§2.63: estimate the near lamp's rotation offset from the training background.

Independent of env.exr: for the training cameras that see the chandelier, the
observed bright-pixel centroid (H.bright_stats, the same detector that placed
the lamp) is compared with the emission-weighted image centroid of the 86
near-lamp Gaussians.  The only free parameter is a small rotation of the lamp
group about the world origin (the GL origin maps to it); lamp width, radiance
and the background shell are fixed.  A 2D tangent grid (+-6 deg, 0.5 deg) is
fitted on half the cameras and evaluated on the held-out half; the fitted
offset is then compared with the HDR-a-to-B rotation (4.076 deg).

Writes results/lamp_offset_from_images.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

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
ENV_PT = ROOT + "/head_env_final_near.pt"
SH_C0 = 0.28209479177387814
GRID = np.arange(-6.0, 6.01, 0.5)


def rodrigues(axis, deg):
    axis = np.asarray(axis, np.float64)
    axis = axis / np.linalg.norm(axis)
    th = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]], np.float64)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def main():
    H.DATA = DATA
    P2.DATA = DATA
    Ms, rots = H.load_frames()
    d = torch.load(ENV_PT, map_location="cpu", weights_only=False)
    n_far = int(d["meta"]["n_far"])
    lamp_c = d["centers"][n_far:].double().numpy() / P2.SCENE_SCALE  # GL -> world
    rad = (SH_C0 * d["sh"][n_far:, 0, :].double().numpy() + 0.5).mean(-1)
    opac = d["opacities"][n_far:].double().numpy()
    w = rad * opac
    P = np.array(d["meta"]["fit"]["P"], np.float64)
    u_true = P / np.linalg.norm(P)

    # observed centroids on the same cameras that placed the lamp
    frames = []
    for i in range(len(Ms)):
        if i in set(P2.EVAL_FRAMES):
            continue
        st = H.bright_stats(i)
        if st is None or st["n"] < H.MIN_BRIGHT:
            continue
        x0, x1, y0, y1 = st["bbox"]
        if x0 <= 1 or y0 <= 1 or x1 >= H.W - 2 or y1 >= H.H - 2:
            continue
        frames.append({"i": i, "u": st["u"], "v": st["v"], "n": st["n"],
                       "lum_sum": st["lum_sum"], "bbox": st["bbox"]})
    print(f"{len(frames)} cameras see the chandelier", flush=True)

    z = np.array([0.0, 0.0, 1.0])
    t1 = np.cross(z, u_true)
    if np.linalg.norm(t1) < 1e-6:
        t1 = np.cross(np.array([1.0, 0.0, 0.0]), u_true)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(u_true, t1)

    # HDR a->B rotation, expressed in the same tangent basis
    j = json.load(open(os.path.join(ROOT, "lamp_variants_center.json")))
    a_dir = np.array(j["sources"]["A_lamp"]["lamp_stats"]["center"])
    ref_dir = np.array(j["sources"]["env"]["lamp_stats"]["center"])
    R_B = _rot_between(a_dir, ref_dir)
    b_shift = math.degrees(math.acos(np.clip(a_dir @ ref_dir, -1, 1)))
    b_t = _tangent_deg(R_B @ u_true, u_true, t1, t2)
    print(f"HDR a->B shift {b_shift:.3f} deg, tangent (t1,t2) ~ {np.round(b_t,2)}", flush=True)

    obs = np.array([[f["u"], f["v"]] for f in frames], np.float64)
    Mv = [Ms[f["i"]] for f in frames]

    def predict(R, idx):
        out = np.zeros((len(idx), 2))
        c = lamp_c @ R.T
        for k, fi in enumerate(idx):
            p = []
            for ci in c:
                pr = H.project(Mv[fi], ci)
                p.append((np.nan, np.nan) if pr is None else pr)
            p = np.array(p)
            ok = np.isfinite(p[:, 0])
            ww = w[ok]
            out[k] = (p[ok] * ww[:, None]).sum(0) / ww.sum()
        return out

    def loss(R, idx):
        pr = predict(R, idx)
        e = np.linalg.norm(pr - obs[idx], axis=1)
        return float(np.median(e)), e

    # grid fit on the even-index cameras, evaluated on the odd ones
    fit_idx = list(range(0, len(frames), 2))
    hold_idx = list(range(1, len(frames), 2))
    best = None
    for d1 in GRID:
        R1 = rodrigues(t1, d1)
        for d2 in GRID:
            R = R1 @ rodrigues(t2, d2)
            med, _ = loss(R, fit_idx)
            if best is None or med < best[0]:
                best = (med, d1, d2)
    med_fit, d1b, d2b = best
    R_star = rodrigues(t1, d1b) @ rodrigues(t2, d2b)
    med_hold, e_hold = loss(R_star, hold_idx)
    med0_fit, e0_fit = loss(np.eye(3), fit_idx)
    med0_hold, e0_hold = loss(np.eye(3), hold_idx)
    medB_fit, _ = loss(R_B, fit_idx)
    medB_hold, eB_hold = loss(R_B, hold_idx)
    mag = math.degrees(math.acos(np.clip((R_star @ u_true) @ u_true, -1, 1)))
    cos_dir = float((R_star @ u_true) @ (R_B @ u_true))
    print(f"fit: delta1 {d1b:+.1f} delta2 {d2b:+.1f} deg (|delta| {mag:.2f} deg) "
          f"median px fit {med_fit:.2f} (A {med0_fit:.2f}, B {medB_fit:.2f})", flush=True)
    print(f"held-out: median px at fitted {med_hold:.2f} (A {med0_hold:.2f}, B {medB_hold:.2f})", flush=True)
    print(f"direction cosine vs HDR correction {cos_dir:.3f}", flush=True)
    print(f"B per-camera median shift {np.median(eB_hold - e0_hold):+.1f} px", flush=True)

    out = {"n_cameras": len(frames), "frames": [f["i"] for f in frames],
           "grid_deg": [float(GRID[0]), float(GRID[-1]), 0.5],
           "fit_frames": [frames[k]["i"] for k in fit_idx],
           "holdout_frames": [frames[k]["i"] for k in hold_idx],
           "fitted": {"delta_t1_deg": float(d1b), "delta_t2_deg": float(d2b),
                      "magnitude_deg": float(mag),
                      "median_px_fit": float(med_fit),
                      "median_px_holdout": float(med_hold)},
           "A_no_rotation": {"median_px_fit": float(med0_fit),
                             "median_px_holdout": float(med0_hold)},
           "HDR_B": {"magnitude_deg": float(b_shift),
                     "tangent_deg": b_t.tolist(),
                     "median_px_fit": float(medB_fit),
                     "median_px_holdout": float(medB_hold),
                     "cos_dir_vs_fit": cos_dir},
           "per_camera": []}
    for k, f in enumerate(frames):
        pp = {"A": predict(np.eye(3), [k])[0], "B": predict(R_B, [k])[0],
              "fit": predict(R_star, [k])[0]}
        out["per_camera"].append({
            "i": f["i"], "obs_uv": [f["u"], f["v"]],
            "pred_A": pp["A"].tolist(), "pred_B": pp["B"].tolist(),
            "pred_fit": pp["fit"].tolist(),
            "err_A_px": float(np.linalg.norm(pp["A"] - obs[k])),
            "err_B_px": float(np.linalg.norm(pp["B"] - obs[k])),
            "err_fit_px": float(np.linalg.norm(pp["fit"] - obs[k]))})
    json.dump(out, open(os.path.join(ROOT, "lamp_offset_from_images.json"), "w"), indent=2)
    print("wrote results/lamp_offset_from_images.json")


def _rot_between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    s = np.linalg.norm(v)
    axis = v / s
    return rodrigues(axis, math.degrees(math.atan2(s, c)))


def _tangent_deg(v, u, t1, t2):
    v = v / np.linalg.norm(v)
    v = v - (v @ u) * u
    return np.array([np.degrees(math.atan2(v @ t1, 1.0)),
                     np.degrees(math.atan2(v @ t2, 1.0))])


if __name__ == "__main__":
    main()
