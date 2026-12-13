"""§2.63b: verify the image-fitted lamp rotation through the actual query.

The centroid fit of §2.63 used analytic projections of the Gaussian centres;
here the held-out cameras are re-measured with `gs_env.query` along the rays
of the observed bright pixels (the function the training emitter wraps, §2.54),
for A, the HDR-aligned B and the image-fitted rotation.  Predicted centroid =
luminance-weighted mean pixel of the queried radiance; the observed centroid is
the same bright-pixel detector used to place the lamp.

Writes results/lamp_offset_query_check.json.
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
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAX_PIX = 700


def rodrigues(axis, deg):
    axis = np.asarray(axis, np.float64)
    axis = axis / np.linalg.norm(axis)
    th = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]], np.float64)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz], -1)


def load_env(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    from gs_env import GaussianEnv
    env = GaussianEnv(d["centers"].double(), d["scales"].double(),
                      d["quats"].double(), d["opacities"].double(),
                      d["sh"].double())
    return d, env


def rotated_lamp(d, R, n_far):
    out = dict(d)
    c = d["centers"].double().clone()
    q = d["quats"].double().clone()
    Rt = torch.tensor(R, dtype=torch.float64)
    c[n_far:] = c[n_far:] @ Rt.T
    # quats of the lamp: identity in this light, composition keeps the
    # isotropic scales valid; rotate about the same axis
    ang = math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang > 1e-9:
        ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        ax = ax / np.linalg.norm(ax)
        qr = torch.tensor([*(ax * math.sin(ang / 2)), math.cos(ang / 2)],
                          dtype=torch.float64)
        q[n_far:] = qmul(qr.unsqueeze(0).repeat(len(q) - n_far, 1), q[n_far:])
    out["centers"] = c
    out["quats"] = q
    return out


def centroid(env, o, d):
    from gs_env import QueryConfig, query
    cfg = QueryConfig(max_depth=16, support="icosphere", chunk_size=64)
    L = []
    with torch.no_grad():
        for s in range(0, len(o), 512):
            L.append(query(env, o[s:s + 512], d[s:s + 512], cfg=cfg))
    L = torch.cat(L, 0).cpu().numpy()
    w = L.mean(-1)
    if w.sum() <= 0:
        return None, L
    return (w[:, None] * np.c_[d_uv]).sum(0) / w.sum(), L


def main():
    H.DATA = DATA
    Ms, rots = H.load_frames()
    fitj = json.load(open(os.path.join(ROOT, "lamp_offset_from_images.json")))
    hold = [int(i) for i in fitj["holdout_frames"]]
    d1 = fitj["fitted"]["delta_t1_deg"]
    d2 = fitj["fitted"]["delta_t2_deg"]

    dA, envA = load_env(os.path.join(ROOT, "head_env_final_near.pt"))
    dB, envB = load_env(os.path.join(ROOT, "head_env_final_near_B.pt"))
    n_far = int(dA["meta"]["n_far"])
    P = np.array(dA["meta"]["fit"]["P"], np.float64)
    u_true = P / np.linalg.norm(P)
    z = np.array([0.0, 0.0, 1.0])
    t1 = np.cross(z, u_true); t1 /= np.linalg.norm(t1)
    t2 = np.cross(u_true, t1)
    R_fit = rodrigues(t1, d1) @ rodrigues(t2, d2)
    dF = rotated_lamp(dA, R_fit, n_far)
    torch.save(dF, os.path.join(ROOT, "head_env_final_near_fit.pt"))
    _, envF = load_env(os.path.join(ROOT, "head_env_final_near_fit.pt"))

    global d_uv
    errs = {"A": [], "B": [], "fit": []}
    rows = []
    for i in hold:
        st = H.bright_stats(i)
        if st is None:
            continue
        xs, ys, wobs = st["xs"], st["ys"], st["w"]
        if len(xs) > MAX_PIX:
            pick = np.linspace(0, len(xs) - 1, MAX_PIX).astype(int)
            xs, ys, wobs = xs[pick], ys[pick], wobs[pick]
        obs = np.array([st["u"], st["v"]])
        C, dirs = [], []
        for x, y in zip(xs, ys):
            c, dd = H.ray(Ms[i], x + 0.5, y + 0.5)
            C.append(c); dirs.append(dd)
        C = np.array(C, np.float64) * P2.SCENE_SCALE
        dirs = np.array(dirs, np.float64)
        o = torch.tensor(C, dtype=torch.float64, device=DEV)
        dd = torch.tensor(dirs, dtype=torch.float64, device=DEV)
        d_uv = np.stack([xs + 0.5, ys + 0.5], -1)
        row = {"i": int(i), "n_pix": int(len(xs)), "obs_uv": obs.tolist()}
        for name, env in (("A", envA), ("B", envB), ("fit", envF)):
            c, L = centroid(env, o, dd)
            row[name + "_uv"] = None if c is None else c.tolist()
            e = None if c is None else float(np.linalg.norm(c - obs))
            errs[name].append(e)
            row[name + "_err_px"] = e
        rows.append(row)
        print(i, {k: None if row[k + "_err_px"] is None else round(row[k + "_err_px"], 1)
                  for k in ("A", "B", "fit")}, flush=True)

    out = {"holdout_frames": hold, "n_used": len(rows),
           "delta_fit_deg": [d1, d2],
           "median_px": {k: (float(np.nanmedian(v)) if v else None) for k, v in errs.items()},
           "mean_px": {k: (float(np.nanmean(v)) if v else None) for k, v in errs.items()},
           "per_camera": rows}
    json.dump(out, open(os.path.join(ROOT, "lamp_offset_query_check.json"), "w"), indent=2)
    print("median px", out["median_px"])


if __name__ == "__main__":
    main()
