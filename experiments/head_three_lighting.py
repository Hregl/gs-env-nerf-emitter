"""Head scene: three-lighting comparison on one shared geometry.

Same shading points, BSDF, self-occlusion and sampling directions; only the
environment query changes:

  map        L_map(omega)                far-field environment map
  gs_center  L_GS(x_center, omega)       GS queried from the object centre
  gs_surface L_GS(x_surface, omega)      GS queried from the true shading point

Geometry: the visual hull carved from the 200 masks (`head_visual_hull.npz`),
shared by all three.  Albedo: constant.  Shadow rays start at the surface.

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. \
      .venv/Scripts/python.exe experiments/head_three_lighting.py
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np
import torch
from scipy import ndimage

from gs_env import GaussianEnv, QueryConfig, query
import experiments.head_shading as HS

DATA = HS.DATA
GS_CKPT = r"D:\projPaperNew\results\head_env_assigned.pt"
HULL = r"D:\projPaperNew\results\head_visual_hull.npz"
DTYPE = torch.float64
CFG = QueryConfig(max_depth=16, support="sigma3")
RES = 32
NS = 16
STEPS = 96
FRAMES = [40, 90, 140, 190]


def load_hull():
    z = np.load(HULL)
    return z["sdf"], int(z["res"]), float(z["box"])


def sdf_obj_factory(sdf, res, box):
    def sdf_obj(p):
        q = (p / box + 0.5) * res - 0.5
        q = np.clip(q, 0.0, res - 1.0)
        return ndimage.map_coordinates(sdf, q.T, order=1, mode="nearest")
    return sdf_obj


def Rz(a_deg):
    a = math.radians(a_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def trace_rot(o, d, sdf_obj, R):
    t = np.zeros(o.shape[0]); hit = np.zeros(o.shape[0], bool)
    for _ in range(STEPS):
        p = o + t[:, None] * d
        s = sdf_obj(p @ R.T)
        hit |= s < 1e-3
        t = np.where(hit, t, t + np.maximum(s, 1e-3))
        if hit.all():
            break
    return o + t[:, None] * d, hit


def normals_rot(p, sdf_obj, R, eps=1.0 / 64):
    def f(x):
        return sdf_obj(x @ R.T)
    g = np.stack([f(p + [eps, 0, 0]) - f(p - [eps, 0, 0]),
                  f(p + [0, eps, 0]) - f(p - [0, eps, 0]),
                  f(p + [0, 0, eps]) - f(p - [0, 0, eps])], -1)
    return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-8)


def main():
    sdf, res, box = load_hull()
    sdf_obj = sdf_obj_factory(sdf, res, box)
    ck = torch.load(GS_CKPT, weights_only=False)
    gs = GaussianEnv(ck["centers"], ck["scales"], ck["quats"], ck["opacities"], ck["sh"])
    envmap = cv2.imread(os.path.join(DATA, "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
    meta = json.load(open(os.path.join(DATA, "transforms.json")))
    w, h = meta["w"], meta["h"]
    fl = w / (2 * math.tan(math.radians(meta["x_fov"]) / 2))

    rows = []
    for idx in FRAMES:
        f = meta["frames"][idx]
        rot = f["rotation"]
        R = Rz(rot)
        c2w = np.array(f["transform_matrix"]); Rc = c2w[:3, :3]; t = c2w[:3, 3] * 0.3333
        us, vs = np.meshgrid(np.linspace(0, w - 1, RES), np.linspace(0, h - 1, RES))
        dc = np.stack([(us + 0.5 - w / 2) / fl, -(vs + 0.5 - h / 2) / fl,
                       -np.ones_like(us)], -1).reshape(-1, 3)
        d = dc @ Rc.T; d /= np.linalg.norm(d, axis=-1, keepdims=True)
        o = np.broadcast_to(t, d.shape).copy()
        p, hit = trace_rot(o, d, sdf_obj, R)
        n = normals_rot(p, sdf_obj, R)
        wi = HS.hemisphere(n[hit], NS, 0).reshape(-1, 3)
        pp = np.repeat(p[hit], NS, axis=0)
        so = pp + 1e-2 * np.repeat(n[hit], NS, axis=0)
        tt = np.zeros(so.shape[0]); blocked = np.zeros(so.shape[0], bool)
        for _ in range(STEPS):
            q = so + tt[:, None] * wi
            s = sdf_obj(q @ R.T)
            blocked |= s < 1e-3
            tt = tt + np.maximum(s, 1e-3)
            if blocked.all():
                break
        vis = (~blocked).reshape(-1, NS)

        L_map = HS.sample_envmap(envmap, wi)
        ww = torch.tensor(wi, dtype=DTYPE)
        with torch.no_grad():
            L_c = query(gs, torch.zeros((wi.shape[0], 3), dtype=DTYPE), ww, cfg=CFG).numpy()
            L_s = query(gs, torch.tensor(pp, dtype=DTYPE), ww, cfg=CFG).numpy()
        E_map = (L_map.reshape(-1, NS, 3) * vis[..., None]).mean(1)
        E_c = (L_c.reshape(-1, NS, 3) * vis[..., None]).mean(1)
        E_s = (L_s.reshape(-1, NS, 3) * vis[..., None]).mean(1)

        img = cv2.imread(os.path.join(DATA, f["file_path"]), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
        us_i = us.astype(int).reshape(-1); vs_i = vs.astype(int).reshape(-1)
        obs = img[vs_i[hit], us_i[hit]]

        def fit_scale(E):
            num = (E * obs).sum(0); den = (E * E).sum(0)
            return num / np.maximum(den, 1e-9)

        def rel(E):
            s = fit_scale(E)
            return float(np.linalg.norm(E * s - obs) / max(np.linalg.norm(obs), 1e-9))

        zc = p[hit][:, 2]
        chest = zc < np.quantile(zc, 0.3)
        res_row = {
            "frame": idx, "rotation": rot, "hit": int(hit.sum()),
            "rel_map": rel(E_map), "rel_gs_center": rel(E_c), "rel_gs_surface": rel(E_s),
            "chest_map": float(np.abs(E_map * fit_scale(E_map) - obs)[chest].mean()),
            "chest_gs_center": float(np.abs(E_c * fit_scale(E_c) - obs)[chest].mean()),
            "chest_gs_surface": float(np.abs(E_s * fit_scale(E_s) - obs)[chest].mean()),
            "diff_center_surface": float(np.linalg.norm(E_c - E_s) / max(np.linalg.norm(E_c), 1e-9)),
        }
        rows.append(res_row)
        print(json.dumps(res_row))

    agg = {k: float(np.mean([r[k] for r in rows])) for k in
           ("rel_map", "rel_gs_center", "rel_gs_surface",
            "chest_map", "chest_gs_center", "chest_gs_surface",
            "diff_center_surface")}
    print("AGG", json.dumps(agg, indent=2))
    with open(r"D:\projPaperNew\results\head_three_lighting.json", "w") as fh:
        json.dump({"frames": rows, "aggregate": agg}, fh, indent=2)


if __name__ == "__main__":
    main()
