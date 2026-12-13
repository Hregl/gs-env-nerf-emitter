"""Build a Gaussian-splat environment shell from an equirectangular HDR map.

The Teapot/bedroom_v2 scene's light is an HDR environment (no near lamp), so
the GS arm uses a shell of Gaussians sampled on the sphere at a fixed radius,
each carrying the map's radiance in its direction.  The result is saved in the
same checkpoint format as the Head lights (`centers, scales, quats,
opacities, sh, meta`) so the Mitsuba pipeline can load it directly as
`gs_env_checkpoint`.

Usage:
    python experiments/build_gs_env_from_exr.py <env.exr> <out.pt> [n] [radius]

`n` is the number of Gaussians (default 192*96) and `radius` the shell radius
in GL units (default 10, matching the Head shell).  The script also reports
the query-vs-map error on a dense grid.
"""
import math
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
SH_C0 = 0.28209479177387814


def sample_env(env, d):
    u = (np.arctan2(d[:, 1], -d[:, 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d[:, 2], -1.0, 1.0)) / np.pi
    eh, ew = env.shape[:2]
    px = np.clip((u * ew).astype(int), 0, ew - 1)
    py = np.clip((v * eh).astype(int), 0, eh - 1)
    return env[py, px]


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta),
                     np.cos(phi)], 1)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 192 * 96
    radius = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
    env = cv2.imread(src, cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    dirs = fib_sphere(n)
    L = sample_env(env, dirs)
    # per-Gaussian angular size from the mean cell area 4 pi / n
    half = math.sqrt(4 * math.pi / n) / 2
    scale = radius * math.tan(half) * 1.1
    c = torch.tensor(dirs * radius, dtype=torch.float32)
    s = torch.full((n, 3), scale, dtype=torch.float32)
    q = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32).repeat(n, 1)
    o = torch.full((n,), 0.95, dtype=torch.float32)
    sh = torch.zeros((n, 1, 3), dtype=torch.float32)
    sh[:, 0, :] = torch.tensor((L - 0.5) / SH_C0 / 0.95, dtype=torch.float32)
    out = {"centers": c, "scales": s, "quats": q, "opacities": o, "sh": sh,
           "meta": {"n_far": int(n), "n_near": 0, "source": os.path.abspath(src),
                    "radius": radius, "n": n, "scale": scale}}
    torch.save(out, dst)
    print(f"wrote {dst}: n={n} radius={radius} scale={scale:.4f} "
          f"radiance mean {L.mean(0).round(2)} max {L.max(0).round(1)}")
    # validation through the query
    from gs_env import GaussianEnv, QueryConfig, query
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gs = GaussianEnv(*(out[k].double().to(dev) for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    g = np.random.default_rng(0)
    dv = fib_sphere(5000)
    oo = torch.zeros((len(dv), 3), dtype=torch.float64, device=dev)
    dd = torch.tensor(dv, dtype=torch.float64, device=dev)
    with torch.no_grad():
        Lq = query(gs, oo, dd, cfg=QueryConfig(max_depth=8, support="icosphere",
                                              chunk_size=256)).cpu().numpy()
    Lr = sample_env(env, dv)
    num = np.abs(Lq - Lr).sum(0); den = np.abs(Lr).sum(0) + 1e-12
    print("query vs map: relative L1", (num / den).round(3),
          "| corr", np.round([np.corrcoef(Lq[:, k], Lr[:, k])[0, 1] for k in range(3)], 4))


if __name__ == "__main__":
    main()
