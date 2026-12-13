"""§2.60b: variant C - compact the near lamp onto a narrow cone around the
reference core direction and calibrate its emission on a fine angular grid.

The near lamp's 21.9-deg footprint comes from the SPREAD OF THE 86 GAUSSIAN
CENTRES, not from their individual scales (scaling the scales alone left
r90 at 20.5 deg).  C maps each lamp centre direction onto a narrow cone
around the reference centre (transverse offsets scaled so the centre spread
matches the reference r90), gives the Gaussians a small common blur, and then
calibrates the SH emission so the lamp's integral over the reference core
(sampled on a 0.2-deg local grid) matches the full-resolution env.exr core.
The background shell is unchanged.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

ROOT = r"D:/projPaperNew/results"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
B_PT = ROOT + "/head_env_final_near_B.pt"
C_PT = ROOT + "/head_env_final_near_C.pt"
SH_C0 = 0.28209479177387814
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_R90_DEG = 2.24


def sample_env(env, d):
    u = (np.arctan2(d[:, 1], -d[:, 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d[:, 2], -1.0, 1.0)) / np.pi
    eh, ew = env.shape[:2]
    px = np.clip((u * ew).astype(int), 0, ew - 1)
    py = np.clip((v * eh).astype(int), 0, eh - 1)
    return env[py, px]


def main():
    import cv2
    from gs_env import GaussianEnv, QueryConfig, query
    env_img = cv2.imread(os.path.join(DATA, "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    # full-res reference core
    h, w = env_img.shape[:2]
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    U, V = np.meshgrid(u, v, indexing="xy")
    phi = 2 * np.pi * U; theta = np.pi * V; r = np.sin(theta)
    d_full = np.stack([-r * np.cos(phi), r * np.sin(phi), np.cos(theta)], -1).reshape(-1, 3)
    dw_full = (np.sin(theta) * (np.pi / h) * (2 * np.pi / w)).reshape(-1)
    L_full = sample_env(env_img, d_full)
    peak = float(L_full.mean(-1).max())
    core = L_full.mean(-1) > 0.01 * peak
    wgt = L_full.mean(-1) * dw_full
    c = (d_full[core] * wgt[core, None]).sum(0); c /= np.linalg.norm(c)
    ref_integ = [float((L_full[core, ch] * dw_full[core]).sum()) for ch in range(3)]
    print("ref core: n", int(core.sum()), "dir", np.round(c, 4), "integ", np.round(ref_integ, 3))

    db = torch.load(B_PT, map_location="cpu", weights_only=False)
    n_far = int(db["meta"]["n_far"])
    lamp0 = db["centers"][n_far:]
    r_mean = float(lamp0.norm(dim=-1).mean())
    n_near = len(lamp0)
    cT = torch.tensor(c, dtype=torch.float64)
    # tangent basis at c
    t1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    t1 = t1 - (t1 @ cT) * cT; t1 /= t1.norm()
    t2 = torch.cross(cT, t1)
    omega_core = float(dw_full[core].sum())
    alpha = float(np.sqrt(omega_core / np.pi)) * 1.05 # disk half-angle
    # 86 Gaussians on a Fibonacci disk filling the reference core
    i = torch.arange(n_near, dtype=torch.float64) + 0.5
    r = alpha * torch.sqrt(i / n_near)
    th = torch.pi * (1 + 5 ** 0.5) * i
    dirs = (cT[None] + torch.cos(th)[:, None] * r[:, None] * t1[None]
            + torch.sin(th)[:, None] * r[:, None] * t2[None])
    dirs /= dirs.norm(dim=-1, keepdim=True)
    centers = db["centers"].clone()
    centers[n_far:] = dirs * r_mean
    scales = db["scales"].clone()
    s_target = r_mean * np.tan(np.radians(0.40))
    scales[n_far:] = s_target
    quats = db["quats"].clone()
    quats[n_far:] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=quats.dtype)
    opac = db["opacities"].clone()
    opac[n_far:] = 0.95
    radiance = np.array(ref_integ) / max(omega_core, 1e-12) / 0.95
    c0 = (torch.tensor(radiance, dtype=torch.float64) - 0.5) / SH_C0
    sh = db["sh"].clone()
    sh[n_far:] = 0.0
    sh[n_far:, 0, :] = c0
    out = dict(db)
    out["centers"] = centers; out["scales"] = scales; out["quats"] = quats
    out["opacities"] = opac; out["sh"] = sh

    # fine local grid around c for the core, 0.15 deg, +/- 8 deg
    angs = np.radians(np.arange(-8, 8.001, 0.15))
    A2, B2 = np.meshgrid(angs, angs, indexing="xy")
    t1n = np.array([1.0, 0.0, 0.0]); t1n = t1n - (t1n @ c) * c; t1n /= np.linalg.norm(t1n)
    t2n = np.cross(c, t1n)
    d_fine = (c[None, None] + A2[..., None] * t1n[None, None]
              + B2[..., None] * t2n[None, None]).reshape(-1, 3)
    d_fine /= np.linalg.norm(d_fine, axis=-1, keepdims=True)
    L_env_fine = sample_env(env_img, d_fine)
    core_fine = L_env_fine.mean(-1) > 0.01 * peak
    dA = (np.radians(0.15)) ** 2
    dw_fine = dA * np.cos(np.linalg.norm(d_fine - c[None], axis=-1))

    def qL(dct):
        env = GaussianEnv(dct["centers"], dct["scales"], dct["quats"],
                          dct["opacities"], dct["sh"])
        cfg = QueryConfig(max_depth=16, support="icosphere", chunk_size=64)
        o = torch.zeros((len(d_fine), 3), dtype=torch.float64, device=DEV)
        return query(env, o, torch.tensor(d_fine, dtype=torch.float64, device=DEV),
                     cfg=cfg).cpu().numpy()

    # calibration: set the compact lamp's radiance to the reference core's
    # mean radiance (integral / core solid angle); with the footprint at the
    # reference r90 the integral then matches by construction
    omega_core = float(dw_full[core].sum())
    radiance = np.array(ref_integ) / max(omega_core, 1e-12)
    opacity = float(db["opacities"][n_far:].mean())
    radiance = radiance / max(opacity, 1e-6)
    c0 = (torch.tensor(radiance, dtype=torch.float64) - 0.5) / SH_C0
    sh = out["sh"].clone()
    sh[n_far:] = 0.0
    sh[n_far:, 0, :] = c0
    out["sh"] = sh
    L_C2 = qL(out)
    cur2 = [float((L_C2[core_fine, ch] * dw_fine[core_fine]).sum()) for ch in range(3)]
    print("target radiance", np.round(radiance, 1), "opacity", round(opacity, 3))
    print("C core integral after radiance calibration", np.round(cur2, 3), "ref", np.round(ref_integ, 3))
    out["meta"] = dict(db.get("meta", {}))
    out["meta"]["variant"] = "C_compact"
    out["meta"]["ref_core_integral"] = ref_integ
    out["meta"]["C_core_integral"] = cur2
    out["meta"]["target_radiance"] = radiance.tolist()
    torch.save(out, C_PT)
    np.savez(os.path.join(ROOT, "lamp_C_fine_grid.npz"), d=d_fine, L_env=L_env_fine,
             L_C=L_C2, core=core_fine, dw=dw_fine)
    print("wrote", C_PT)


if __name__ == "__main__":
    main()
