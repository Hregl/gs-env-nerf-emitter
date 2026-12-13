"""§2.60: near-lamp variants B (centre aligned) and C (B + narrowed,
integral-calibrated) and the common-domain integrals at the object centre.

A = the current final light (shell + near lamp).
B = A with the lamp group rotated about the object centre so its radiance
    centroid at the centre matches the HDR reference core (env.exr); angular
    width unchanged.
C = B with the lamp scales shrunk toward the reference r90 and the lamp
    emission calibrated so the integral over the reference core matches
    env.exr.

The reference core is recomputed at the EXR's native resolution; the lamp
statistics are measured on a 384x192 grid at the centre through gs_env.query
(the same function the training emitter wraps).  Domains reported for every
source: the reference core, the periphery, and the whole sphere, with the
same solid-angle weighting; full = lamp + shell is checked in each domain.

Writes results/lamp_variants_center.json and results/head_env_final_near_{B,C}.pt.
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
ENV_PT = ROOT + "/head_env_final_near.pt"
NU, NV = 384, 192
SH_C0 = 0.28209479177387814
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


def env_dirs_full(h, w):
    d, dw = None, None
    return dirs_from_uv(w, h)


def sample_env(env, d):
    u = (np.arctan2(d[:, 1], -d[:, 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d[:, 2], -1.0, 1.0)) / np.pi
    eh, ew = env.shape[:2]
    px = np.clip((u * ew).astype(int), 0, ew - 1)
    py = np.clip((v * eh).astype(int), 0, eh - 1)
    return env[py, px]


def centroid_radius(L, d, dw, mask):
    Lr = L.mean(-1)
    m = mask & (Lr > 0)
    if not m.any():
        return None
    w = Lr * dw
    c = (d[m] * w[m, None]).sum(0)
    c /= np.linalg.norm(c)
    ang = np.degrees(np.arccos(np.clip(d[m] @ c, -1, 1)))
    order = np.argsort(ang)
    cum = np.cumsum(w[m][order])
    r90 = float(ang[order][np.searchsorted(cum, 0.9 * cum[-1])])
    return {"center": c.tolist(), "az": float(np.degrees(np.arctan2(c[1], c[0])) % 360),
            "el": float(np.degrees(np.arcsin(np.clip(c[2], -1, 1)))),
            "r90_deg": r90, "solid_angle": float(2 * np.pi * (1 - np.cos(np.radians(r90)))),
            "n": int(m.sum())}


def integrals(L, dw, domains):
    return {k: [float((L[mask, ch] * dw[mask]).sum()) for ch in range(3)]
            for k, mask in domains.items()}


def make_gs(d):
    from gs_env import GaussianEnv
    return GaussianEnv(d["centers"], d["scales"], d["quats"], d["opacities"], d["sh"])


def qmul(a, b):
    # (x, y, z, w) composition a * b, batched
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz], -1)


def rot_between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return torch.tensor([0., 0., 0., 1.])
    s = np.linalg.norm(v)
    ang = np.arctan2(s, c)
    axis = v / s
    return torch.tensor([*(axis * np.sin(ang / 2)), np.cos(ang / 2)])


def apply_rot(env_d, q_R, n_far):
    out = dict(env_d)
    q = q_R.to(torch.float64)
    c = env_d["centers"].clone(); s = env_d["scales"].clone(); qq = env_d["quats"].clone()
    # rotate centres about the origin with the rotation matrix of q_R
    from gs_env.gaussians import quat_to_matrix
    R = quat_to_matrix(q_R.unsqueeze(0))[0]
    c[n_far:] = c[n_far:] @ R.T
    qq[n_far:] = qmul(q.unsqueeze(0).repeat(len(qq) - n_far, 1), qq[n_far:])
    out["centers"] = c; out["scales"] = s; out["quats"] = qq
    return out


def query_center(d, dirs):
    from gs_env import QueryConfig, query
    env = make_gs(d)
    cfg = QueryConfig(max_depth=16, support="icosphere", chunk_size=48)
    o = torch.zeros((len(dirs), 3), dtype=torch.float64, device=DEV)
    return query(env, o, torch.tensor(dirs, dtype=torch.float64, device=DEV), cfg=cfg).cpu().numpy()


def main():
    env_img = __import__("cv2").imread(os.path.join(DATA, "env.exr"), __import__("cv2").IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    d_full, dw_full = dirs_from_uv(env_img.shape[1], env_img.shape[0])
    L_env_full = sample_env(env_img, d_full)
    peak = float(L_env_full.mean(-1).max())
    core_full = L_env_full.mean(-1) > 0.01 * peak
    ref = centroid_radius(L_env_full, d_full, dw_full, core_full)
    ref_integ = [float((L_env_full[core_full, c] * dw_full[core_full]).sum()) for c in range(3)]
    d, dw = dirs_from_uv(NU, NV)
    L_env = sample_env(env_img, d)
    core = L_env.mean(-1) > 0.01 * peak
    domains = {"core": core, "periphery": ~core, "sphere": np.ones_like(core)}
    dd = torch.load(ENV_PT, map_location="cpu", weights_only=False)
    n_far = int(dd["meta"]["n_far"])
    L_lamp = query_center(zeroed(dd, n_far, shell=True), d)       # lamp only
    L_shell = query_center(zeroed(dd, n_far, lamp=True), d)       # shell only
    obs = centroid_radius(L_lamp, d, dw, L_lamp.mean(-1) > 0.01 * L_lamp.mean(-1).max())
    q_R = rot_between(np.array(obs["center"]), np.array(ref["center"]))
    dB = apply_rot(dd, q_R, n_far)
    L_lamp_B = query_center(zeroed(dB, n_far, shell=True), d)
    obs_B = centroid_radius(L_lamp_B, d, dw, L_lamp_B.mean(-1) > 0.01 * L_lamp_B.mean(-1).max())
    k = ref["r90_deg"] / obs_B["r90_deg"]
    dC = dict(dB)
    sC = dB["scales"].clone(); sC[n_far:] *= k
    dC["scales"] = sC
    L_lamp_C = query_center(zeroed(dC, n_far, shell=True), d)
    # calibrate the emission so the core integral matches the reference
    cur = [float((L_lamp_C[core, c] * dw[core]).sum()) for c in range(3)]
    g = np.array(ref_integ) / np.maximum(np.array(cur), 1e-12)
    sh = dC["sh"].clone()
    gt = torch.tensor(g, dtype=sh.dtype)
    sh[n_far:, 0, :] = sh[n_far:, 0, :] * gt + 0.5 * (gt - 1.0) / SH_C0
    sh[n_far:, 1:, :] = sh[n_far:, 1:, :] * gt
    dC["sh"] = sh
    L_lamp_C2 = query_center(zeroed(dC, n_far, shell=True), d)
    obs_C = centroid_radius(L_lamp_C2, d, dw, L_lamp_C2.mean(-1) > 0.01 * L_lamp_C2.mean(-1).max())
    out = {"env_peak_fullres": peak, "ref_fullres": {"center_az": ref["az"], "center_el": ref["el"],
                                                     "r90_deg": ref["r90_deg"], "n": ref["n"],
                                                     "integrated_rgb": ref_integ},
           "grid": [NU, NV], "domains": {k: int(v.sum()) for k, v in domains.items()},
           "sources": {}}
    for name, L in (("env", L_env), ("A_full", L_lamp + L_shell),
                    ("A_lamp", L_lamp), ("A_shell", L_shell),
                    ("B_lamp", L_lamp_B), ("C_lamp", L_lamp_C2)):
        out["sources"][name] = {"integrals": integrals(L, dw, domains),
                                "lamp_stats": centroid_radius(L, d, dw, L.mean(-1) > 0.01 * L.mean(-1).max())}
    out["B_shift_deg"] = float(np.degrees(np.arccos(np.clip(np.array(obs["center"]) @ np.array(obs_B["center"]), -1, 1))))
    out["k_scale"] = float(k); out["C_emission_gain"] = g.tolist()
    json.dump(out, open(os.path.join(ROOT, "lamp_variants_center.json"), "w"), indent=2)
    for tag, dct in (("B", dB), ("C", dC)):
        p = os.path.join(ROOT, f"head_env_final_near_{tag}.pt")
        torch.save(dct, p); print("wrote", p)
    print("ref", out["ref_fullres"])
    for name, s in out["sources"].items():
        print(name, "core integral", np.round(s["integrals"]["core"], 3),
              "| stats", None if not s["lamp_stats"] else (round(s["lamp_stats"]["az"], 1), round(s["lamp_stats"]["el"], 1), round(s["lamp_stats"]["r90_deg"], 2)))
    for dm in domains:
        full = out["sources"]["A_full"]["integrals"][dm]
        parts = [out["sources"]["A_lamp"]["integrals"][dm][c] + out["sources"]["A_shell"]["integrals"][dm][c] for c in range(3)]
        print(f"A full=lamp+shell in {dm}: max diff {np.max(np.abs(np.array(full)-np.array(parts))):.2e}")


def zeroed(env_d, n_far, shell=False, lamp=False):
    d = dict(env_d)
    sh = env_d["sh"].clone()
    if shell:
        sh[0:n_far] = 0.0; sh[0:n_far, 0, :] = -0.5 / SH_C0
    if lamp:
        sh[n_far:] = 0.0; sh[n_far:, 0, :] = -0.5 / SH_C0
    d["sh"] = sh
    return d


if __name__ == "__main__":
    main()
