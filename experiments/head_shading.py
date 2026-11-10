"""Head scene: fixed-geometry held-out shading with the GS environment.

Geometry: the initial SDF volume shipped with the data (`sdf-data-.vol`,
64^3 over world [-0.5, 0.5]^3).  Material: constant albedo (the task only
checks the illumination pattern, not the albedo).  For each held-out camera:

  * sphere-trace the SDF for the primary hit and the normal;
  * cosine-sample the hemisphere, sphere-trace a shadow ray per sample
    (self-occlusion of the head on the shoulders/chest);
  * query the GS environment (and the GT env map as the oracle).

Metrics: the normalized shading correlation with the observed image, and the
relative error of the GS shading against the GT-env-map shading on the bright
side / dark side / shadow region.

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. \
      .venv/Scripts/python.exe experiments/head_shading.py
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np
import torch

from gs_env import GaussianEnv, QueryConfig, query

DATA = r"D:\projPaperNew\data\head\data\instant-ngp\head_in_staircase_v2_rotated"
CKPT = r"D:\projPaperNew\results\head_env_assigned.pt"
DTYPE = torch.float64
CFG = QueryConfig(max_depth=16, support="sigma3")
RES = 48          # pixels per side (stride 512/RES)
NS = 12           # hemisphere samples
STEPS = 96


def load_sdf():
    raw = np.fromfile(os.path.join(DATA, "..", "..", "..", "scenes", "init_voxels",
                                   "head", "sdf-data-.vol"), dtype=np.uint8)
    g = np.frombuffer(raw[48:48 + 64 ** 3 * 4], dtype=np.float32).reshape(64, 64, 64)
    return g


def make_sdf(g):
    def sdf(p):
        q = (p + 0.5) * 64.0 - 0.5
        q = np.clip(q, 0.0, 63.0)
        i0 = np.floor(q).astype(np.int32)
        i1 = np.minimum(i0 + 1, 63)
        f = q - i0
        z0, y0, x0 = i0[..., 0], i0[..., 1], i0[..., 2]
        z1, y1, x1 = i1[..., 0], i1[..., 1], i1[..., 2]
        c00 = g[z0, y0, x0] * (1 - f[..., 2]) + g[z0, y0, x1] * f[..., 2]
        c01 = g[z0, y1, x0] * (1 - f[..., 2]) + g[z0, y1, x1] * f[..., 2]
        c10 = g[z1, y0, x0] * (1 - f[..., 2]) + g[z1, y0, x1] * f[..., 2]
        c11 = g[z1, y1, x0] * (1 - f[..., 2]) + g[z1, y1, x1] * f[..., 2]
        c0 = c00 * (1 - f[..., 1]) + c01 * f[..., 1]
        c1 = c10 * (1 - f[..., 1]) + c11 * f[..., 1]
        return c0 * (1 - f[..., 0]) + c1 * f[..., 0]
    return sdf


def trace(o, d, sdf, steps=STEPS):
    t = np.zeros(o.shape[0])
    hit = np.zeros(o.shape[0], bool)
    for _ in range(steps):
        p = o + t[:, None] * d
        s = sdf(p)
        hit |= s < 1e-3
        t = np.where(hit, t, t + np.maximum(s, 1e-4))
        if hit.all():
            break
    return o + t[:, None] * d, hit


def normals(p, sdf, eps=1.0 / 64):
    g = np.stack([
        sdf(p + [eps, 0, 0]) - sdf(p - [eps, 0, 0]),
        sdf(p + [0, eps, 0]) - sdf(p - [0, eps, 0]),
        sdf(p + [0, 0, eps]) - sdf(p - [0, 0, eps]),
    ], -1)
    return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-8)


def frame_rays(meta, frame, res):
    w, h = meta["w"], meta["h"]
    fl = w / (2 * math.tan(math.radians(meta["x_fov"]) / 2))
    c2w = np.array(frame["transform_matrix"])
    R = c2w[:3, :3]; t = c2w[:3, 3] * 0.3333
    us, vs = np.meshgrid(np.linspace(0, w - 1, res), np.linspace(0, h - 1, res))
    dc = np.stack([(us + 0.5 - w / 2) / fl, -(vs + 0.5 - h / 2) / fl,
                   -np.ones_like(us)], -1).reshape(-1, 3)
    d = dc @ R.T; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return (np.broadcast_to(t, d.shape).copy(), d,
            us.astype(int).reshape(-1), vs.astype(int).reshape(-1))


def hemisphere(n, ns, seed):
    g = np.random.default_rng(seed)
    u1 = g.random((n.shape[0], ns)); u2 = g.random((n.shape[0], ns))
    r = np.sqrt(u1); a = 2 * np.pi * u2
    loc = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - u1)], -1)
    up = np.where(np.abs(n[:, 2:3]) < 0.999, np.array([0., 0., 1.]), np.array([1., 0., 0.]))
    t = np.cross(up, n); t /= np.linalg.norm(t, axis=-1, keepdims=True)
    b = np.cross(n, t)
    return (loc[..., 0:1] * t[:, None] + loc[..., 1:2] * b[:, None]
            + loc[..., 2:3] * n[:, None])


def sample_envmap(envmap, d):
    u = (np.arctan2(d[..., 1], -d[..., 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d[..., 2], -1, 1)) / np.pi
    eh, ew = envmap.shape[:2]
    return envmap[np.clip((v * eh).astype(int), 0, eh - 1),
                  np.clip((u * ew).astype(int), 0, ew - 1)]


def shade(env, p, n, sdf, envmap):
    wi = hemisphere(n, NS, 0).reshape(-1, 3)
    pp = np.repeat(p, NS, axis=0)
    # shadow rays
    o = pp + 1e-2 * np.repeat(n, NS, axis=0)
    t = np.zeros(o.shape[0]); blocked = np.zeros(o.shape[0], bool)
    for _ in range(STEPS):
        q = o + t[:, None] * wi
        s = sdf(q)
        blocked |= s < 1e-3
        t = t + np.maximum(s, 1e-3)
        if blocked.all():
            break
    vis = ~blocked
    L_gt = sample_envmap(envmap, wi)
    with torch.no_grad():
        L_gs = query(env, torch.zeros((wi.shape[0], 3), dtype=DTYPE),
                     torch.tensor(wi, dtype=DTYPE), cfg=CFG).numpy()
    L_gt = L_gt * vis[:, None]
    L_gs = L_gs * vis[:, None]
    return (L_gt.reshape(-1, NS, 3).mean(1), L_gs.reshape(-1, NS, 3).mean(1), vis)


def main():
    ck = torch.load(CKPT, weights_only=False)
    env = GaussianEnv(ck["centers"], ck["scales"], ck["quats"],
                      ck["opacities"], ck["sh"])
    meta = json.load(open(os.path.join(DATA, "transforms.json")))
    envmap = cv2.imread(os.path.join(DATA, "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
    g = load_sdf(); sdf = make_sdf(g)

    frame = meta["frames"][180]
    o, d, us, vs = frame_rays(meta, frame, RES)
    p, hit = trace(o, d, sdf)
    n = normals(p, sdf)
    print(f"hit {hit.sum()}/{len(hit)}")
    Egt, Egs, vis = shade(env, p[hit], n[hit], sdf, envmap)

    Egt_l = Egt.mean(-1)
    bright = Egt_l > np.quantile(Egt_l, 0.8)
    dark = Egt_l < np.quantile(Egt_l, 0.2)
    vis_mean = vis.reshape(-1, NS).mean(1)
    shadow = vis_mean < 0.5
    rel = np.abs(Egs - Egt).mean(-1) / np.maximum(Egt.mean(-1), 1e-6)
    scale = float(Egs.mean() / max(Egt.mean(), 1e-9))
    rel_n = np.abs(Egs / scale - Egt).mean(-1) / np.maximum(Egt.mean(-1), 1e-6)
    out = {
        "hit": int(hit.sum()), "total": int(len(hit)),
        "rel_mean": float(rel.mean()), "rel_median": float(np.median(rel)),
        "rel_bright": float(rel[bright].mean()) if bright.any() else None,
        "rel_dark": float(rel[dark].mean()) if dark.any() else None,
        "rel_shadow": float(rel[shadow].mean()) if shadow.any() else None,
        "n_shadow": int(shadow.sum()),
        "Egs_over_Egt": scale,
        "rel_norm_mean": float(rel_n.mean()),
        "rel_norm_median": float(np.median(rel_n)),
        "rel_norm_bright": float(rel_n[bright].mean()) if bright.any() else None,
        "rel_norm_dark": float(rel_n[dark].mean()) if dark.any() else None,
        "rel_norm_shadow": float(rel_n[shadow].mean()) if shadow.any() else None,
    }
    # observed image at the same pixels
    img = cv2.imread(os.path.join(DATA, frame["file_path"]), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
    obs = img[vs[hit], us[hit]]
    def corr(a, b):
        a = a - a.mean(0); b = b - b.mean(0)
        return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))
    out["corr_gt_obs"] = corr(Egt, obs)
    out["corr_gs_obs"] = corr(Egs, obs)
    out["corr_gs_gt"] = corr(Egs, Egt)
    print(json.dumps(out, indent=2))

    # 3-panel preview: observed / GT shading / GS shading (tonemapped)
    def tm(x):
        return np.clip((x / (1 + x)) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
    panels = []
    for arr in (obs, Egt, Egs):
        panel = np.zeros((RES, RES, 3), np.uint8)
        panel[vs[hit] * RES // meta["h"], us[hit] * RES // meta["w"]] = tm(arr)
        panels.append(cv2.resize(panel, (256, 256), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(r"D:/projPaperNew/results/head_shading.png",
                np.concatenate(panels, axis=1))
    with open(r"D:\projPaperNew\results\head_shading.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
