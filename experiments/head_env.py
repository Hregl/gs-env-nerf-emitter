"""Head scene: environment GS from the training images' background pixels.

Data: the official nerf-emitter `head.zip` (instant-ngp format).  Cameras are
OpenGL (x right, y up, looking -Z), x_fov = 90 deg, 512x512.  The environment
map `env.exr` is equirectangular with a **Z-up** convention:
`u = atan2(d.y, -d.x) / 2pi`, `v = acos(d.z) / pi` (validated at correlation
0.896 against the background pixels of view 0).

Pipeline:
  1. background rays from a subset of training views (mask == 0);
  2. a shell of Gaussians at radius R, one per (az, el) bin, radiance = mean
     observed pixel value; empty bins get a dim prior;
  3. radiance re-solve on the same rays (ridge + prior), as in round 8;
  4. validation against the held-out background pixels and the GT env map.

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. \
      .venv/Scripts/python.exe experiments/head_env.py
"""
from __future__ import annotations

import json
import math
import os
import time

import cv2
import numpy as np
import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.gaussians import quat_to_matrix
from gs_env.shading import camera_rays
from gs_env.support import SupportSurface

DATA = r"D:\projPaperNew\data\head\data\instant-ngp\head_in_staircase_v2_rotated"
OUT = r"D:\projPaperNew\results\head_env.pt"
DTYPE = torch.float64
CFG = QueryConfig(max_depth=16, support="sigma3")

R_SHELL = 10.0
N_AZ, N_EL = 96, 48
SCALE_FACTOR = 0.6          # Gaussian scale = SCALE_FACTOR * bin arc length
OPACITY = 0.95
SH_C0 = 0.28209479177387814
DIM_QUANTILE = 5.0


def load_meta():
    with open(os.path.join(DATA, "transforms.json")) as f:
        return json.load(f)


def camera_rays_for(meta, frame, stride):
    w, h = meta["w"], meta["h"]
    fl = w / (2 * math.tan(math.radians(meta["x_fov"]) / 2))
    c2w = np.array(frame["transform_matrix"], dtype=np.float64)
    R = c2w[:3, :3]
    t = c2w[:3, 3] * 0.3333          # dataparser scene_scale

    us, vs = np.meshgrid(np.arange(0, w, stride), np.arange(0, h, stride))
    dc = np.stack([(us + 0.5 - w / 2) / fl,
                   -(vs + 0.5 - h / 2) / fl,
                   -np.ones_like(us)], -1).reshape(-1, 3)
    d = dc @ R.T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = np.broadcast_to(t, d.shape).copy()
    return o, d, us.reshape(-1), vs.reshape(-1)


def load_view(meta, frame, stride):
    w, h = meta["w"], meta["h"]
    img = cv2.imread(os.path.join(DATA, frame["file_path"]), cv2.IMREAD_UNCHANGED)
    img = img[:, :, ::-1].astype(np.float64)               # BGR -> RGB
    mask = cv2.imread(os.path.join(DATA, frame["mask_path"]), cv2.IMREAD_UNCHANGED)
    mask = mask[:, :, 0]
    o, d, us, vs = camera_rays_for(meta, frame, stride)
    rad = img[vs, us]
    fg = mask[vs, us] > 0
    return o[~fg], d[~fg], rad[~fg]


def env_map_sample(env, d):
    """Sample env.exr along directions (Z-up equirect)."""
    u = (np.arctan2(d[:, 1], -d[:, 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d[:, 2], -1.0, 1.0)) / np.pi
    eh, ew = env.shape[:2]
    px = np.clip((u * ew).astype(int), 0, ew - 1)
    py = np.clip((v * eh).astype(int), 0, eh - 1)
    return env[py, px]


def shell_init(dirs, rad, n_az=N_AZ, n_el=N_EL, radius=R_SHELL):
    az = np.arctan2(dirs[:, 1], dirs[:, 0]) % (2 * np.pi)
    el = np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0))
    ia = np.clip((az / (2 * np.pi) * n_az).astype(int), 0, n_az - 1)
    ie = np.clip(((el + np.pi / 2) / np.pi * n_el).astype(int), 0, n_el - 1)
    prior = np.quantile(rad, DIM_QUANTILE / 100.0, axis=0)

    centers, radiances, filled = [], [], []
    for a in range(n_az):
        for e in range(n_el):
            sel = (ia == a) & (ie == e)
            az_c = (a + 0.5) * 2 * np.pi / n_az
            el_c = (e + 0.5) * np.pi / n_el - np.pi / 2
            dir_c = np.array([math.cos(el_c) * math.cos(az_c),
                              math.cos(el_c) * math.sin(az_c),
                              math.sin(el_c)])
            centers.append(dir_c * radius)
            if sel.sum() > 0:
                radiances.append(rad[sel].mean(0)); filled.append(True)
            else:
                radiances.append(prior); filled.append(False)
    centers = torch.tensor(np.stack(centers), dtype=DTYPE)
    radiances = torch.tensor(np.stack(radiances), dtype=DTYPE)
    arc = max(2 * np.pi / n_az, np.pi / n_el) * radius
    scale = SCALE_FACTOR * arc
    n = centers.shape[0]
    sh = torch.zeros(n, 1, 3, dtype=DTYPE)
    sh[:, 0, :] = (radiances - 0.5) / SH_C0
    env = GaussianEnv(centers, torch.full((n, 3), scale, dtype=DTYPE),
                      torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=DTYPE).expand(n, 4).contiguous(),
                      torch.full((n,), OPACITY, dtype=DTYPE), sh)
    return env, {"n_bins": n, "n_filled": int(sum(filled)),
                 "n_prior": int(n - sum(filled)), "scale": scale,
                 "radius": radius, "prior": prior.tolist()}


def ray_weights(env, o, d, cfg=CFG, chunk=4096):
    """(M, N) compositing weights, chunked over rays."""
    dtype = o.dtype
    centers = env.centers.to(dtype); scales = env.scales.to(dtype)
    rot = quat_to_matrix(env.quats.to(dtype))
    opacities = env.opacities.to(dtype)
    N = len(env)
    out = torch.zeros(o.shape[0], N, dtype=dtype)
    for s in range(0, o.shape[0], chunk):
        e = min(s + chunk, o.shape[0])
        oo, dd = o[s:e], d[s:e]
        o_l = torch.einsum("mnj,nji->mni", oo[:, None, :] - centers[None], rot) / scales
        d_l = torch.einsum("mj,nji->mni", dd, rot) / scales
        t_hit, valid = SupportSurface(cfg.support, dtype=dtype).hit(o_l, d_l)
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        t_peak = -b / torch.clamp(a, min=1e-30)
        p_l = o_l + t_peak[..., None] * d_l
        density = torch.exp(-0.5 * (p_l * p_l).sum(-1))
        alpha = torch.clamp(opacities[None, :] * density, max=cfg.alpha_clamp)
        alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        order = torch.argsort(t_hit, dim=1, stable=True)
        n_valid = valid.sum(dim=1)
        beta = torch.ones(e - s, dtype=dtype)
        alive = n_valid > 0
        for k in range(min(max(1, cfg.max_depth), N)):
            idx = order[:, k]
            step_alive = alive & (k < n_valid)
            if not bool(step_alive.any()):
                break
            alpha_k = alpha.gather(1, idx[:, None]).squeeze(1)
            w = torch.where(step_alive, beta * alpha_k, torch.zeros_like(beta))
            out[s:e].scatter_add_(1, idx[:, None], w[:, None])
            beta = torch.where(step_alive, beta * (1.0 - alpha_k), beta)
            alive = step_alive & (beta > cfg.transmittance_cutoff)
    return out


def resolve_radiance(env, o, d, obs, prior, chunk=4096):
    """Chunked ridge least squares; never materialises the full (M, N) matrix."""
    N = len(env)
    M = o.shape[0]
    obs_np = np.asarray(obs, dtype=np.float64)

    colsum = np.zeros(N)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        Wc = ray_weights(env, o[s:e], d[s:e]).numpy().astype(np.float64)
        colsum += Wc.sum(0)
    observed = colsum > 1e-6 * colsum.max()
    K = int(observed.sum())
    gram = np.zeros((K, K)); atb = np.zeros((K, 3))
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        Wc = ray_weights(env, o[s:e], d[s:e]).numpy().astype(np.float64)
        A = SH_C0 * Wc[:, observed]
        gram += A.T @ A
        atb += A.T @ (obs_np[s:e] - 0.5 * Wc.sum(1, keepdims=True))

    prior_dc = (prior - 0.5) / SH_C0
    lam = 1e-2 * float(np.trace(gram)) / max(K, 1)
    sh = torch.zeros_like(env.sh)
    sh[~torch.tensor(observed)] = torch.tensor(prior_dc, dtype=DTYPE)
    for ch in range(3):
        sol = np.linalg.solve(gram + lam * np.eye(K), atb[:, ch] + lam * prior_dc[ch])
        sh[torch.tensor(observed), 0, ch] = torch.tensor(
            np.maximum(sol, -0.5 / SH_C0), dtype=DTYPE)
    return GaussianEnv(env.centers, env.scales, env.quats, env.opacities, sh), K


def main():
    meta = load_meta()
    frames = meta["frames"]
    stride = 8
    n_fit, n_test = 16, 4
    fit_frames = frames[:n_fit]
    test_frames = frames[-n_test:]

    print(f"views: fit {len(fit_frames)} test {len(test_frames)} stride {stride}")
    os_, ds_, rs_ = [], [], []
    t0 = time.time()
    for f in fit_frames:
        o, d, r = load_view(meta, f, stride)
        os_.append(o); ds_.append(d); rs_.append(r)
    o = torch.tensor(np.concatenate(os_), dtype=DTYPE)
    d = torch.tensor(np.concatenate(ds_), dtype=DTYPE)
    r = torch.tensor(np.concatenate(rs_), dtype=DTYPE)
    print(f"fit rays {o.shape[0]} ({time.time()-t0:.0f}s)")

    env0, meta0 = shell_init(d.numpy(), r.numpy())
    print(f"shell: {meta0['n_bins']} bins, {meta0['n_filled']} filled, "
          f"{meta0['n_prior']} prior, scale {meta0['scale']:.3f}")

    prior = np.asarray(meta0["prior"])
    env1, n_obs = resolve_radiance(env0, o, d, r, prior)
    print(f"radiance re-solved: {n_obs}/{len(env1)} observed")

    # validation on held-out background pixels
    def rel(a, b):
        return float(np.abs(a - b).mean() / np.abs(b).mean())

    for name, env in (("shell assigned", env0), ("radiance re-solved", env1)):
        with torch.no_grad():
            pred = query(env, o, d, cfg=CFG).numpy()
        print(f"  {name}: train background rel {rel(pred, r.numpy()):.4f}")

    o_t, d_t, r_t = [], [], []
    for f in test_frames:
        oo, dd, rr = load_view(meta, f, stride)
        o_t.append(oo); d_t.append(dd); r_t.append(rr)
    o_t = torch.tensor(np.concatenate(o_t), dtype=DTYPE)
    d_t = torch.tensor(np.concatenate(d_t), dtype=DTYPE)
    r_t = torch.tensor(np.concatenate(r_t), dtype=DTYPE)
    for name, env in (("shell assigned", env0), ("radiance re-solved", env1)):
        with torch.no_grad():
            pred = query(env, o_t, d_t, cfg=CFG).numpy()
        print(f"  {name}: test background rel {rel(pred, r_t.numpy()):.4f}")

    # GT env map oracle on the same test rays
    envmap = cv2.imread(os.path.join(DATA, "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
    gt = env_map_sample(envmap, d_t.numpy().astype(np.float64))
    print(f"  GT env map vs observed test pixels rel {rel(gt, r_t.numpy()):.4f}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({"centers": env1.centers, "scales": env1.scales, "quats": env1.quats,
                "opacities": env1.opacities, "sh": env1.sh,
                "meta": meta0, "n_observed": n_obs,
                "camera": {"x_fov": meta["x_fov"], "w": meta["w"], "h": meta["h"],
                           "scene_scale": 0.3333,
                           "convention": "opengl c2w; env Z-up equirect"},
                "fit_views": n_fit, "test_views": n_test, "stride": stride},
               OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
