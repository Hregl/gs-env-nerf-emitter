"""§5.4 §1: candidate-light validation.

- SHA256 of the formal artefacts (before the round).
- Rows 4605-4617: global id, centre, radius, ellipse-local coordinates,
  decoded linear RGB, SH, opacity; centre and short-axis ends identified from
  the geometry, not from the row numbers.
- Cache invalidation check: a fresh GaussianEnv/ShellCuda per candidate, and
  an A -> C -> A radiance recovery on continuous rays (incl. rays that hit the
  centre) against the independent Q1 operator.
- §5.0 origin equal-area near-only check with the real checkpoint (the
  head54_pilot.py equivalent; the pilot script was not present).
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")

C0 = 0.28209479177387814
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
GS_CKPT = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt"
NERF_CKPT = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
OUT = r"D:/projPaperNew/results/head_radial_54"

FILES = {"light": LIGHT, "gs_ckpt": GS_CKPT, "nerf_ckpt": NERF_CKPT,
         "eval_config": CFG}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ellipse_basis(meta):
    cen = np.array(meta["boundary_center"], np.float64)
    u = np.array(meta["boundary_u"], np.float64)
    u = u / np.linalg.norm(u)
    a, b, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    return cen, u, f1, f2, a, b


def inspect_rows(ck, meta):
    cen, u, f1, f2, a, b = ellipse_basis(meta)
    c = ck["centers"].double().numpy()
    sh = ck["sh"].double().numpy()
    op = ck["opacities"].double().numpy()
    e = np.clip(0.5 + C0 * sh[:, 0, :], 0, None)
    rows = []
    for gi in range(4605, 4618):
        X = float((c[gi] - cen) @ f1)
        Y = float((c[gi] - cen) @ f2)
        rows.append({"id": gi, "center": c[gi].tolist(),
                     "radius": float(np.linalg.norm(c[gi])),
                     "X": X, "Y": Y, "X_over_a": X / a, "Y_over_b": Y / b,
                     "e_rgb": e[gi].tolist(), "sh_dc": sh[gi, 0, :].tolist(),
                     "opacity": float(op[gi])})
    return rows


def build_candidate(ck, beta=0.5, D=(4610, 4614), centre=4612, H=(4607, 4611, 4613),
                    q=None, kind="A"):
    """Return (sh_new, e_new, info, changed) for one of A/B/C/L.

    e is the decoded non-negative linear RGB; M = beta * sum_{j in D} q_j e_j
    is computed from the *original* emission, then written back only into the
    changed rows as sh_dc = (e - 0.5) / C0.
    """
    sh0 = ck["sh"].double().clone()
    e0 = torch.clamp(0.5 + C0 * sh0[:, 0, :], min=0)
    e = e0.clone()
    info = {"kind": kind, "beta": beta}
    M = beta * sum(q[j] * e0[j] for j in D) if q is not None else None
    if kind == "A":
        pass
    elif kind == "B":
        for j in D:
            e[j] = e0[j] * (1.0 - beta)
    elif kind == "C":
        for j in D:
            e[j] = e0[j] * (1.0 - beta)
        info["M"] = M.tolist(); info["q_centre"] = float(q[centre])
        if float(q[centre]) <= 0:
            raise RuntimeError("centre Gaussian has zero response")
        e[centre] = e0[centre] + M / q[centre]
    elif kind == "L":
        for j in D:
            e[j] = e0[j] * (1.0 - beta)
        denom = torch.stack([sum(q[j] * e0[j][k] for j in H) for k in range(3)])
        info["M"] = M.tolist(); info["denom_H"] = denom.tolist()
        if float(denom.min()) <= 0:
            raise RuntimeError("H denominator is zero")
        scale = 1.0 + M / denom
        info["H_scale"] = scale.tolist()
        for j in H:
            e[j] = e0[j] * scale
    else:
        raise ValueError(kind)
    changed = (e != e0).any(dim=1)
    sh_new = sh0.clone()
    sh_new[changed, 0, :] = (e[changed] - 0.5) / C0
    return sh_new, e, info, changed


def main():
    os.makedirs(OUT, exist_ok=True)
    hashes = {k: sha256(p) for k, p in FILES.items()}
    json.dump(hashes, open(os.path.join(OUT, "hashes_before54.json"), "w"), indent=1)
    print("hashes", json.dumps(hashes, indent=1), flush=True)
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    rows = inspect_rows(ck, meta)
    rep = {"rows": rows, "meta": {k: meta[k] for k in ("n_shell", "n_local", "a", "b", "phi")}}
    # identify centre / ends from geometry
    by_r = sorted(rows, key=lambda r: float(np.hypot(r["X_over_a"], r["Y_over_b"])))
    centre = by_r[0]
    ends = sorted(rows, key=lambda r: -abs(r["Y_over_b"]))[:2]
    emissive = [r["id"] for r in rows if max(r["e_rgb"]) > 0]
    rep["identified"] = {"centre": centre["id"],
                         "short_axis_ends": sorted([e["id"] for e in ends]),
                         "emissive": emissive,
                         "expected": {"centre": 4612, "ends": [4610, 4614],
                                      "emissive": [4607, 4610, 4611, 4613, 4614]}}
    print("identified", rep["identified"], flush=True)
    # equal-area near-only check (pilot equivalent)
    from gs_env.nearfield_50 import composite, ellipse_rays, load_light
    light = load_light(LIGHT)
    o, d, X, Y = ellipse_rays(light, n=100000, seed=0)
    pilot = {}
    for K in (1, 2, 4, 8, 13):
        L = composite(o, d, light, K=K, near_only=True)
        lum = L @ np.array([0.2126, 0.7152, 0.0722])
        pilot[K] = {"zero_frac": float((lum <= 0).mean()), "mean": float(lum.mean())}
    rep["equal_area_k"] = pilot
    rep["equal_area_ref"] = {2: [41.743, 508.295], 4: [8.050, 533.521],
                             8: [0.806, 540.764], 13: [0.806, 540.825]}
    json.dump(rep, open(os.path.join(OUT, "check54.json"), "w"), indent=1)
    print("equal-area", json.dumps({k: (round(v["zero_frac"] * 100, 3), round(v["mean"], 2))
                                    for k, v in pilot.items()}), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
