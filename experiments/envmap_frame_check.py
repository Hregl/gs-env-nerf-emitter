"""Check the equirectangular convention of (a) Mitsuba's envmap emitter and
(b) the GS shell builder, on the same directions.

Directions are generated in the shell/GL frame.  The map emitter is probed with
the mi-frame direction obtained by inverting the pipeline's mi2gl permutation
(gl = (mi_z, mi_x, mi_y)  =>  mi = (gl_y, gl_z, gl_x)).  The builder's own
numpy sampler uses u = atan2(d.y, -d.x), v = acos(d.z) in the GL frame.
Reports the direct agreement and the best of 4 yaw rotations x 2 flips, so a
convention mismatch is visible immediately.

Usage: python experiments/envmap_frame_check.py
"""
import itertools
import json
import os

import cv2
import numpy as np
import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
EXR = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated/env.exr"
GS_EXR = r"D:/projPaperNew/results/teapot_env_gs.pt"
OUT = r"D:/projPaperNew/results/teapot_envmap_vs_gs"


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


def sample_env(env, d):
    u = (np.arctan2(d[:, 1], -d[:, 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d[:, 2], -1.0, 1.0)) / np.pi
    eh, ew = env.shape[:2]
    px = np.clip((u * ew).astype(int), 0, ew - 1)
    py = np.clip((v * eh).astype(int), 0, eh - 1)
    return env[py, px]


def rot_y(d, deg):
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return d @ R.T


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    env = cv2.imread(EXR, cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    d_gl = fib(4000)

    em = mi.load_dict({"type": "envmap", "filename": EXR})
    d_mi = np.stack([d_gl[:, 1], d_gl[:, 2], d_gl[:, 0]], 1)  # inverse of gl=(z,x,y)
    si = mi.SurfaceInteraction3f()
    si.wi = mi.Vector3f(*[d_mi[:, k].astype(np.float32) for k in range(3)])
    si.p = mi.Point3f(0.0)
    import drjit as dr
    with torch.no_grad():
        L_em = np.array(dr.migrate(dr.detach(em.eval(si)), dr.AllocType.Host)).reshape(-1, 3).astype(np.float64)
    L_np = sample_env(env, d_gl)
    print("map emitter mean", L_em.mean(0).round(3), "max", L_em.max(0).round(2))
    print("numpy builder mean", L_np.mean(0).round(3), "max", L_np.max(0).round(2))

    # GS shell from the same EXR, queried from the origin along d_gl
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.query import query
    ck = torch.load(GS_EXR, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shell = GaussianEnv(*(ck[k].double().to(dev) for k in ("centers", "scales", "quats", "opacities", "sh")))
    oo = torch.zeros((len(d_gl), 3), dtype=torch.float64, device=dev)
    dd = torch.tensor(d_gl, dtype=torch.float64, device=dev)
    with torch.no_grad():
        L_gs = query(shell, oo, dd, cfg=QueryConfig(max_depth=8, support="icosphere", chunk_size=256)).cpu().numpy()
    print("gs shell mean", L_gs.mean(0).round(3), "max", L_gs.max(0).round(2))

    def stat(a, b, tag):
        m = a.mean(1); n = b.mean(1)
        print(f"  {tag}: corr {np.corrcoef(m, n)[0,1]: .3f} relL1 {np.abs(a-b).mean()/max(np.abs(a).mean(),1e-12): .3f} "
              f"means {a.mean():.3f}/{b.mean():.3f}")

    print("emitter vs numpy (same GL direction):")
    stat(L_em, L_np, "direct")
    # search yaw rotations and flips of d_gl fed to the numpy sampler
    best = None
    for yaw in (0, 90, 180, 270):
        for flip in (1, -1):
            d2 = rot_y(d_gl, yaw).copy()
            d2[:, 0] *= flip
            L = sample_env(env, d2)
            c = np.corrcoef(L_em.mean(1), L.mean(1))[0, 1]
            if best is None or c > best[0]:
                best = (c, yaw, flip)
            print(f"  numpy yaw {yaw} flip {flip}: corr {c: .3f}")
    print("best numpy pose:", best)
    print("gs shell vs numpy (same GL direction):")
    stat(L_gs, L_np, "direct")
    best2 = None
    for yaw in (0, 90, 180, 270):
        for flip in (1, -1):
            d2 = rot_y(d_gl, yaw).copy()
            d2[:, 0] *= flip
            L = sample_env(env, d2)
            c = np.corrcoef(L_gs.mean(1), L.mean(1))[0, 1]
            if best2 is None or c > best2[0]:
                best2 = (c, yaw, flip)
            print(f"  gs yaw {yaw} flip {flip}: corr {c: .3f}")
    print("best gs pose:", best2)
    json.dump({"emitter_mean": L_em.mean(0).tolist(), "numpy_mean": L_np.mean(0).tolist(),
               "gs_mean": L_gs.mean(0).tolist(), "best_numpy_pose": best, "best_gs_pose": best2,
               "corr_direct": float(np.corrcoef(L_em.mean(1), L_np.mean(1))[0, 1]),
               "corr_gs": float(np.corrcoef(L_gs.mean(1), L_np.mean(1))[0, 1])},
              open(os.path.join(OUT, "frame_check.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
