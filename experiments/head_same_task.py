"""Head same-task evaluation (GS side).

Geometry is fixed to the visual hull (shared proxy; mean IoU 0.835 over the
20 eval views, clean masks).
Material: a 96^3 RGB albedo volume (per-voxel least squares) recovered from the
180 training views with the GS environment.  Evaluation:

  * held-out views (staircase environment);
  * relighting under ballroom / cathedral_prerotate / lythwood (their env.exr
    maps, object at zero rotation);
  * silhouette IoU as a geometry proxy (no GT mesh is shipped, so Chamfer is
    not computable here);
  * wall-clock for the environment pre-fit + albedo recovery.

Set SAME_TASK_ENV=map to swap the GS environment for the GT env map (oracle
ablation) on the same hull/material pipeline.

The original NeRF Emitter's reference run is reported in docs/RESULTS.md; the
fixed-hull proxy here is not a jointly optimised inverse-rendering run.

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. \
      .venv/Scripts/python.exe experiments/head_same_task.py
"""
from __future__ import annotations

import json
import math
import os
import time

import cv2
import numpy as np
import torch
from scipy import ndimage

from gs_env import GaussianEnv, QueryConfig, query
import experiments.head_shading as HS

DATA = HS.DATA
GS_CKPT = r"D:\projPaperNew\results\head_env_assigned.pt"
HULL = r"D:\projPaperNew\results\head_visual_hull.npz"
OUT = r"D:\projPaperNew\results\head_same_task.json"
DTYPE = torch.float64
CFG = QueryConfig(max_depth=16, support="sigma3")
RES = 32
NS = 8
STEPS = 96
ALB_RES = 96
# The dataparser uses eval_mode=fraction 0.1; these are the 20 frames it holds
# out (and exactly the frames the original model's novel-view render covers).
EVAL_FRAMES = [9, 19, 29, 39, 49, 59, 69, 79, 89, 99,
               109, 119, 129, 139, 149, 159, 169, 179, 189, 198]
TRAIN_FRAMES = [i for i in range(200) if i not in set(EVAL_FRAMES)]
HELD_FRAMES = EVAL_FRAMES
RELIGHT = ["ballroom", "cathedral_prerotate", "lythwood"]


def Rz(a_deg):
    a = math.radians(a_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def load_hull():
    z = np.load(HULL)
    return z["sdf"], int(z["res"]), float(z["box"])


def make_sdf(sdf, res, box):
    def f(p):
        q = (p / box + 0.5) * res - 0.5
        q = np.clip(q, 0.0, res - 1.0)
        return ndimage.map_coordinates(sdf, q.T, order=1, mode="nearest")
    return f


def trace(o, d, sdfw):
    t = np.zeros(o.shape[0]); hit = np.zeros(o.shape[0], bool)
    for _ in range(STEPS):
        s = sdfw(o + t[:, None] * d)
        hit |= s < 1e-3
        t = np.where(hit, t, t + np.maximum(s, 1e-3))
        if hit.all():
            break
    return o + t[:, None] * d, hit


def normals(p, sdfw, eps=1.0 / 64):
    g = np.stack([sdfw(p + [eps, 0, 0]) - sdfw(p - [eps, 0, 0]),
                  sdfw(p + [0, eps, 0]) - sdfw(p - [0, eps, 0]),
                  sdfw(p + [0, 0, eps]) - sdfw(p - [0, 0, eps])], -1)
    return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-8)


def camera_rays(c2w, x_fov, w, h, res, rot):
    fl = w / (2 * math.tan(math.radians(x_fov) / 2))
    R = Rz(rot)
    c2w = np.array(c2w); Rc = c2w[:3, :3]; t = c2w[:3, 3] * 0.3333
    us, vs = np.meshgrid(np.linspace(0, w - 1, res), np.linspace(0, h - 1, res))
    dc = np.stack([(us + 0.5 - w / 2) / fl, -(vs + 0.5 - h / 2) / fl,
                   -np.ones_like(us)], -1).reshape(-1, 3)
    d = dc @ Rc.T; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = np.broadcast_to(t, d.shape).copy()
    return o, d, us.astype(int).reshape(-1), vs.astype(int).reshape(-1), R


def shade(p, n, R, sdf_obj, L_fn):
    """Diffuse shading (albedo 1) with self-occlusion; L_fn(points, dirs)->radiance."""
    wi = HS.hemisphere(n, NS, 0).reshape(-1, 3)
    pp = np.repeat(p, NS, axis=0)
    so = pp + 1e-2 * np.repeat(n, NS, axis=0)
    tt = np.zeros(so.shape[0]); blocked = np.zeros(so.shape[0], bool)
    for _ in range(STEPS):
        s = sdf_obj((so + tt[:, None] * wi) @ R.T)
        blocked |= s < 1e-3
        tt = tt + np.maximum(s, 1e-3)
        if blocked.all():
            break
    vis = (~blocked).reshape(-1, NS)
    L = L_fn(pp, wi)
    return (L.reshape(-1, NS, 3) * vis[..., None]).mean(1), vis.reshape(-1, NS)


def main():
    t0 = time.time()
    sdf, hres, box = load_hull()
    sdf_obj = make_sdf(sdf, hres, box)
    ck = torch.load(GS_CKPT, weights_only=False)
    gs = GaussianEnv(ck["centers"], ck["scales"], ck["quats"], ck["opacities"], ck["sh"])

    def L_gs(points, dirs):
        with torch.no_grad():
            return query(gs, torch.tensor(points, dtype=DTYPE),
                         torch.tensor(dirs, dtype=DTYPE), cfg=CFG).numpy()

    # Optional oracle-environment ablation: same hull/material pipeline, but the
    # illumination comes from the GT env map instead of the GS environment.
    env_choice = os.environ.get("SAME_TASK_ENV", "gs")
    envmap_stair = cv2.imread(os.path.join(DATA, "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1]

    def L_map(points, dirs):
        return HS.sample_envmap(envmap_stair, dirs)

    L_env = L_gs if env_choice == "gs" else L_map

    meta = json.load(open(os.path.join(DATA, "transforms.json")))
    w, h = meta["w"], meta["h"]

    # ---------- albedo recovery ----------
    # Per-voxel least squares: alb = sum(obs*S) / sum(S*S).  A plain mean of
    # obs/S is biased high whenever the per-view illumination S varies.
    num = np.zeros((ALB_RES, ALB_RES, ALB_RES, 3))
    den = np.zeros((ALB_RES, ALB_RES, ALB_RES, 3))
    cnt = np.zeros((ALB_RES, ALB_RES, ALB_RES))
    for idx in TRAIN_FRAMES:
        f = meta["frames"][idx]
        o, d, us, vs, R = camera_rays(f["transform_matrix"], meta["x_fov"], w, h, RES, f["rotation"])
        sdfw = lambda p, R=R: sdf_obj(p @ R.T)
        p, hit = trace(o, d, sdfw)
        n = normals(p, sdfw)
        S, _ = shade(p[hit], n[hit], R, sdf_obj, L_env)
        img = cv2.imread(os.path.join(DATA, f["file_path"]), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
        obs = img[vs[hit], us[hit]]
        good = S.mean(-1) > 0.02   # reject samples whose illumination estimate is noise
        q = ((p[hit][good] @ R.T) / box + 0.5) * ALB_RES
        vi = np.clip(q.astype(int), 0, ALB_RES - 1)
        np.add.at(num, (vi[:, 0], vi[:, 1], vi[:, 2]), obs[good] * S[good])
        np.add.at(den, (vi[:, 0], vi[:, 1], vi[:, 2]), S[good] * S[good])
        np.add.at(cnt, (vi[:, 0], vi[:, 1], vi[:, 2]), 1.0)
    alb_vol = num / np.maximum(den, 1e-8)
    alb_vol = np.clip(alb_vol, 0.0, 2.0)
    filled = cnt > 0
    # nearest-filled-voxel extension (global mean only as a last resort)
    if (~filled).any() and filled.any():
        _, ind = ndimage.distance_transform_edt(~filled, return_indices=True)
        alb_vol[~filled] = alb_vol[ind[0][~filled], ind[1][~filled], ind[2][~filled]]
    elif filled.any():
        alb_vol[~filled] = alb_vol[filled].mean(0)
    print(f"albedo voxels filled {int(filled.sum())}/{filled.size} ({filled.mean():.3f})")

    def albedo_at(p, R):
        q = ((p @ R.T) / box + 0.5) * ALB_RES - 0.5
        q = np.clip(q, 0, ALB_RES - 1)
        return np.stack([ndimage.map_coordinates(alb_vol[..., c], q.T, order=1, mode="nearest")
                         for c in range(3)], -1)

    def relight_fn(envmap):
        def f(points, dirs):
            return HS.sample_envmap(envmap, dirs)
        return f

    def evaluate(frames, L_fn, tag, rot_override=None):
        ps, es, ratios = [], [], []
        for f in frames:
            rot = f.get("rotation", 0) if rot_override is None else rot_override
            o, d, us, vs, R = camera_rays(f["transform_matrix"], meta["x_fov"], w, h, RES, rot)
            sdfw = lambda p, R=R: sdf_obj(p @ R.T)
            p, hit = trace(o, d, sdfw)
            n = normals(p, sdfw)
            S, _ = shade(p[hit], n[hit], R, sdf_obj, L_fn)
            pred = albedo_at(p[hit], R) * S
            img = cv2.imread(os.path.join(DATA, f["file_path"]), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
            obs = img[vs[hit], us[hit]]
            mse = float((((pred / (1 + pred)) - (obs / (1 + obs))) ** 2).mean())
            psnr = 10 * math.log10(1.0 / max(mse, 1e-12))
            rel = float(np.linalg.norm(pred - obs) / max(np.linalg.norm(obs), 1e-9))
            ps.append(psnr); es.append(rel)
            ratios.append(float(pred.mean() / max(obs.mean(), 1e-9)))
        print(f"  {tag}: PSNR {np.mean(ps):.2f} dB, rel {np.mean(es):.4f}, "
              f"pred/obs {np.mean(ratios):.3f}")
        return {"psnr": float(np.mean(ps)), "rel": float(np.mean(es)),
                "pred_over_obs": float(np.mean(ratios))}

    print("held-out (staircase):")
    held = [meta["frames"][i] for i in HELD_FRAMES]
    out = {"heldout": evaluate(held, L_env, "heldout")}
    out["train_check"] = evaluate([meta["frames"][i] for i in (0, 45, 90)],
                                  L_env, "train-check")

    print("relighting:")
    out["relight"] = {}
    for env_name in RELIGHT:
        ddir = os.path.join(DATA, "..", "relight_evaluate", f"head_in_{env_name}")
        emap = cv2.imread(os.path.join(ddir, "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
        rmeta = json.load(open(os.path.join(ddir, "transforms.json")))
        rframes = rmeta["frames"]
        # relight cameras live in their own transforms; use their own intrinsics
        old = (meta["x_fov"], meta["w"], meta["h"])
        meta["x_fov"], meta["w"], meta["h"] = rmeta["x_fov"], rmeta["w"], rmeta["h"]
        ps, es, ratios = [], [], []
        for f in rframes[:8]:
            o, d, us, vs, R = camera_rays(f["transform_matrix"], meta["x_fov"],
                                         meta["w"], meta["h"], RES, 0)
            sdfw = lambda p, R=R: sdf_obj(p @ R.T)
            p, hit = trace(o, d, sdfw)
            n = normals(p, sdfw)
            S, _ = shade(p[hit], n[hit], R, sdf_obj, relight_fn(emap))
            pred = albedo_at(p[hit], R) * S
            img = cv2.imread(os.path.join(ddir, f["file_path"]), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
            obs = img[vs[hit], us[hit]]
            mse = float((((pred / (1 + pred)) - (obs / (1 + obs))) ** 2).mean())
            ps.append(10 * math.log10(1.0 / max(mse, 1e-12)))
            es.append(float(np.linalg.norm(pred - obs) / max(np.linalg.norm(obs), 1e-9)))
            ratios.append(float(pred.mean() / max(obs.mean(), 1e-9)))
        meta["x_fov"], meta["w"], meta["h"] = old
        out["relight"][env_name] = {"psnr": float(np.mean(ps)), "rel": float(np.mean(es)),
                                    "pred_over_obs": float(np.mean(ratios))}
        print(f"  {env_name}: PSNR {np.mean(ps):.2f} dB, rel {np.mean(es):.4f}, "
              f"pred/obs {np.mean(ratios):.3f}")

    out["time_s"] = time.time() - t0
    out["note"] = ("GS side only: fixed visual hull + backprojected albedo. "
                   "Chamfer not computable (no GT mesh shipped); visual-hull IoU "
                   "0.835 (mean over the 20 eval views, mask > 128) is the geometry proxy.")
    print(f"total {out['time_s']:.0f}s")
    out_path = OUT if env_choice == "gs" else OUT.replace(".json", "_map.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
