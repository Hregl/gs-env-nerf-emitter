"""§2.58: the near lamp against the released HDR environment (env.exr).

The Head release ships an equirectangular, Z-up environment map
(`env.exr`, with env_90/180/270 for the other rotations) that is the original
capture light at the object centre.  We sample it and the light candidates on
a dense sphere at the SAME origin (scene centre) and world directions:

  * GS full / shell-only / near-lamp-only via gs_env.query (origin 0);
  * the frozen NeRF emitter via the Mitsuba vMF emitter at the scene centre.

For each source we report the lamp-region centre direction (radiance-weighted
centroid), angular size (radius containing 90% of the lamp flux), the
solid-angle-integrated linear RGB, and the residual outside the lamp region
against env.exr.  The GS "actual emitter" path is the same query wrapped by
the emitter; its per-ray consistency with the reference was checked in §2.54.

Writes results/lamp_vs_env.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

import cv2
import torch

ROOT = r"D:/projPaperNew/results"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
NU, NV = 384, 192
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def dirs_from_uv(nu, nv):
    u = (np.arange(nu) + 0.5) / nu
    v = (np.arange(nv) + 0.5) / nv
    U, V = np.meshgrid(u, v, indexing="xy")
    phi = 2 * np.pi * U
    theta = np.pi * V
    r = np.sin(theta)
    d = np.stack([-r * np.cos(phi), r * np.sin(phi), np.cos(theta)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dw = np.sin(theta) * (np.pi / nv) * (2 * np.pi / nu)
    return d.reshape(-1, 3), dw.reshape(-1)


def sample_env(env, d):
    """env_map_sample convention from head_env.py (Z-up equirect)."""
    u = (np.arctan2(d[:, 1], -d[:, 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d[:, 2], -1.0, 1.0)) / np.pi
    eh, ew = env.shape[:2]
    px = np.clip((u * ew).astype(int), 0, ew - 1)
    py = np.clip((v * eh).astype(int), 0, eh - 1)
    return env[py, px]


def lamp_stats(L, d, dw, region):
    """Centroid, 90%-flux radius, integrated RGB inside `region`."""
    Lr = L.mean(-1)
    m = region & (Lr > 0)
    w = Lr * dw
    if not m.any():
        return None
    c = (d[m] * w[m, None]).sum(0)
    c /= max(np.linalg.norm(c), 1e-12)
    ang = np.degrees(np.arccos(np.clip(d[m] @ c, -1, 1)))
    order = np.argsort(ang)
    cum = np.cumsum(w[m][order])
    r90 = float(ang[order][np.searchsorted(cum, 0.9 * cum[-1])]) if cum[-1] > 0 else None
    omega = float(2 * np.pi * (1 - np.cos(np.radians(r90)))) if r90 else None
    integ = [float((L[m, ch] * dw[m]).sum()) for ch in range(3)]
    return {"center_az": float(np.degrees(np.arctan2(c[1], c[0])) % 360.0),
            "center_el": float(np.degrees(np.arcsin(np.clip(c[2], -1, 1)))),
            "center": c.tolist(), "r90_deg": r90, "solid_angle_sr": omega,
            "integrated_rgb": integ, "n_pixels": int(m.sum())}


def main():
    env = cv2.imread(os.path.join(DATA, "env.exr"), cv2.IMREAD_UNCHANGED)
    env = env[:, :, ::-1].astype(np.float64)
    d, dw = dirs_from_uv(NU, NV)
    L_env = sample_env(env, d)

    dd = torch.load(os.path.join(ROOT, "head_env_final_near.pt"),
                    map_location="cpu", weights_only=False)
    from gs_env import GaussianEnv, QueryConfig, query
    n_far = int(dd["meta"]["n_far"])
    SH_C0 = 0.28209479177387814
    env_full = GaussianEnv(dd["centers"], dd["scales"], dd["quats"],
                           dd["opacities"], dd["sh"])

    def zeroed(sl):
        sh = dd["sh"].clone()
        sh[sl] = 0.0
        sh[sl, 0, :] = -0.5 / SH_C0
        return GaussianEnv(dd["centers"], dd["scales"], dd["quats"],
                           dd["opacities"], sh)

    qcfg = QueryConfig(max_depth=16, support="icosphere", chunk_size=48)
    o = torch.zeros((len(d), 3), dtype=torch.float64, device=DEV)
    dt = torch.tensor(d, dtype=torch.float64, device=DEV)
    L_gs = query(env_full, o, dt, cfg=qcfg).cpu().numpy()
    L_shell = query(zeroed(slice(n_far, None)), o, dt, cfg=qcfg).cpu().numpy()
    L_lamp = query(zeroed(slice(0, n_far)), o, dt, cfg=qcfg).cpu().numpy()

    # frozen NeRF vMF emitter at the scene centre (pipeline frame)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    config, pipeline, ckpt, step = eval_setup(
        Path(r"D:/projPaperNew/configs/config_nerf_ctrl_u48_eval.yml"), test_mode="test")
    nerf_env = pipeline.sdf_scene.environment()
    out = {"nu": NU, "nv": NV, "note": "env.exr = released original HDR light; "
           "env_90/180/270 are the other rotations; the three relight eval maps are other lighting"}
    # compact lamp region from env.exr: above 1% of the peak radiance
    # (the map's lamp is a tiny source with a peak ~1300 against a ~0.1
    # surround; the 99.9th percentile is far below the peak)
    peak = float(L_env.mean(-1).max())
    thr = 0.01 * peak
    region = L_env.mean(-1) > thr
    out["env_peak"] = peak
    out["region"] = {"threshold": thr, "n_dirs": int(region.sum())}
    out["env_threshold"] = thr
    out["sources"] = {}
    for name, L in (("env", L_env), ("gs_full", L_gs), ("gs_shell", L_shell),
                    ("gs_lamp", L_lamp)):
        own_thr = 0.01 * float(L.mean(-1).max())
        out["sources"][name] = {
            "lamp": lamp_stats(L, d, dw, region),
            "own": {"threshold": own_thr,
                    "lamp": lamp_stats(L, d, dw, L.mean(-1) > own_thr)},
            "outside": _outside(L, L_env, region, dw)}
    # NeRF vMF: batch evaluate at the centre for the same directions
    N = len(d)
    sie = mi.SurfaceInteraction3f()
    sie.p = mi.Point3f(*[np.full(N, 0.5) for _ in range(3)])
    sie.wi = mi.Vector3f(*[-d[:, i].astype(np.float32) for i in range(3)])
    nerf_env.set_guiding_weight(mi.Float(np.ones(N, np.float32)))
    with torch.no_grad():
        L_nerf = np.asarray(nerf_env.eval(sie)).reshape(-1, 3).astype(np.float64)
    out["sources"]["nerf"] = {"lamp": lamp_stats(L_nerf, d, dw, region),
                              "outside": _outside(L_nerf, L_env, region, dw)}
    # the NeRF lamp's own region too
    thr_n = 0.10 * float(np.percentile(L_nerf.mean(-1), 99.9))
    reg_n = L_nerf.mean(-1) > thr_n
    out["nerf_own_region"] = {"threshold": thr_n,
                              "lamp": lamp_stats(L_nerf, d, dw, reg_n)}
    json.dump(out, open(os.path.join(ROOT, "lamp_vs_env.json"), "w"), indent=2)
    for name, s in out["sources"].items():
        l = s["lamp"]
        if l:
            print(f"{name}: center az {l['center_az']:.1f} el {l['center_el']:.1f} "
                  f"r90 {l['r90_deg']:.1f} deg ({l['solid_angle_sr']:.3f} sr) "
                  f"integrated {np.round(l['integrated_rgb'], 3)} | outside rel {s['outside']['rel_l2']:.2f} "
                  f"ratio {s['outside']['mean_ratio']:.2f}")


def _outside(L, L_ref, region, dw):
    m = ~region
    a, b = L[m], L_ref[m]
    return {"rel_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)),
            "mean_ratio": float(a.sum(0).sum() / max(b.sum(0).sum(), 1e-12)),
            "mean_abs": float(np.abs(a - b).mean())}


if __name__ == "__main__":
    main()
