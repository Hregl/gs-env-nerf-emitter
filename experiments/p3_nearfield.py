"""P3: three controlled near-field scenes.

For each scene we compare, at the same probe points and with the same
directional samples:

* ``physical``  -- the analytic/mostly-analytic reference (area-light integral
  with an explicit visibility test),
* ``gs``        -- the 3DGS environment queried through :func:`gs_env.query`.

The estimator is identical for both, so the difference is the representation +
query error, not Monte Carlo noise:

    E(p) = (A/N) * sum_k L(p, w_k) * cos_r * cos_e / r^2

with ``q_k`` a deterministic grid on the emitter, ``w_k = normalize(q_k - p)``.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/p3_nearfield.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

from gs_env import GaussianEnv, QueryConfig, query

DTYPE = torch.float64
SH_C0 = 0.28209479177387814


# --------------------------------------------------------------------- utils
def emission_to_dc(L_e: float) -> float:
    """SH DC coefficient that yields a constant emission of ``L_e``."""
    return (L_e - 0.5) / SH_C0


def grid_layer(x0, x1, y0, y1, z, nx, ny, scale, opacity, L_e, dtype=DTYPE):
    xs = torch.linspace(x0, x1, nx, dtype=dtype)
    ys = torch.linspace(y0, y1, ny, dtype=dtype)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    n = gx.numel()
    centers = torch.stack([gx.reshape(-1), gy.reshape(-1),
                           torch.full((n,), z, dtype=dtype)], dim=-1)
    scales = torch.full((n, 3), scale, dtype=dtype)
    quats = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=dtype).expand(n, 4).contiguous()
    opacities = torch.full((n,), opacity, dtype=dtype)
    sh = torch.zeros(n, 1, 3, dtype=dtype)
    sh[:, 0, :] = emission_to_dc(L_e)
    return GaussianEnv(centers, scales, quats, opacities, sh)


def concat_envs(envs) -> GaussianEnv:
    return GaussianEnv(
        centers=torch.cat([e.centers for e in envs]),
        scales=torch.cat([e.scales for e in envs]),
        quats=torch.cat([e.quats for e in envs]),
        opacities=torch.cat([e.opacities for e in envs]),
        sh=torch.cat([e.sh for e in envs]),
    )


def emitter_samples(x0, x1, y0, y1, z, n):
    xs = torch.linspace(x0, x1, n, dtype=DTYPE)
    ys = torch.linspace(y0, y1, n, dtype=DTYPE)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1),
                        torch.full((gx.numel(),), z, dtype=DTYPE)], dim=-1)


def irradiance(p, q, n_r, n_e, L_fn, area):
    """E = (A/N) sum L(w) cos_r cos_e / r^2 for samples q on the emitter."""
    d = q - p
    r2 = (d * d).sum(-1)
    r = torch.sqrt(r2)
    cos_r = torch.clamp((d * n_r).sum(-1) / r, min=0.0)
    cos_e = torch.clamp((-d * n_e).sum(-1) / r, min=0.0)
    w = d / r[:, None]
    L = L_fn(w)
    weight = area / q.shape[0] * cos_r * cos_e / torch.clamp(r2, min=1e-12)
    return (L * weight[:, None]).sum(0)


# ------------------------------------------------------------------- scene A
def scene_a():
    """Finite rectangular emitter 1 m above a receiver plane."""
    x0, x1, y0, y1, z = -0.4, 0.4, -0.4, 0.4, 1.0
    L_e = 1.0
    layers = [grid_layer(x0, x1, y0, y1, z + dz, 9, 9, 0.06, 0.9, L_e)
              for dz in (-0.02, 0.0, 0.02)]
    env = concat_envs(layers)
    area = (x1 - x0) * (y1 - y0)

    probes = torch.tensor([[x, 0.0, 0.0] for x in np.linspace(-0.6, 0.6, 9)],
                          dtype=DTYPE)
    n_r = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
    n_e = torch.tensor([0.0, 0.0, -1.0], dtype=DTYPE)
    q = emitter_samples(x0, x1, y0, y1, z, 12)

    return env, probes, n_r, n_e, q, area, L_e, (x0, x1, y0, y1, z)


def run_scene_a(cfg):
    env, probes, n_r, n_e, q, area, L_e, _ = scene_a()

    def physical(w):
        # The emitter is a rectangle: every sample direction hits it.
        return torch.full((w.shape[0], 3), L_e, dtype=DTYPE)

    rows = []
    for i, p in enumerate(probes):
        # Re-query per probe: origins differ.
        def gs_p(w, p=p):
            return query(env, p.expand(w.shape[0], 3), w, cfg=cfg)
        E_phys = irradiance(p, q, n_r, n_e, physical, area)
        E_gs = irradiance(p, q, n_r, n_e, gs_p, area)
        rows.append({
            "x": float(p[0]),
            "E_physical": float(E_phys[0]),
            "E_gs": float(E_gs[0]),
            "rel_err": float(abs(E_gs[0] - E_phys[0]) / max(E_phys[0], 1e-9)),
        })
    return rows


# ------------------------------------------------------------------- scene B
def scene_b(blocker_scale: float = 0.004):
    """Same emitter, with an opaque vertical blocker between it and the probes.

    The blocker is a *volumetric* slab, so its edge is soft over ~3 sigma.
    ``blocker_scale`` controls the representation error: smaller Gaussians
    approximate a sharp rectangle better.
    """
    x0, x1, y0, y1, z = -0.4, 0.4, -0.4, 0.4, 1.0
    L_e = 1.0
    layers = [grid_layer(x0, x1, y0, y1, z + dz, 9, 9, 0.06, 0.9, L_e)
              for dz in (-0.02, 0.0, 0.02)]
    # Blocker: x in [-0.12, 0.12], all y, at z=0.5.  Thin and dense so that the
    # volumetric support approximates a sharp surface.
    spacing = 2.0 * blocker_scale
    nx = int(round(0.24 / spacing)) + 1
    ny = int(round(1.0 / spacing)) + 1
    blocker = [grid_layer(-0.12, 0.12, -0.5, 0.5, 0.5 + dz, nx, ny,
                          blocker_scale, 0.95, 0.0)
               for dz in (-2 * blocker_scale, 0.0, 2 * blocker_scale)]
    env = concat_envs(layers + blocker)
    area = (x1 - x0) * (y1 - y0)

    probes = torch.tensor([[x, 0.0, 0.0] for x in np.linspace(-0.6, 0.6, 9)],
                          dtype=DTYPE)
    n_r = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
    n_e = torch.tensor([0.0, 0.0, -1.0], dtype=DTYPE)
    q = emitter_samples(x0, x1, y0, y1, z, 12)
    return env, probes, n_r, n_e, q, area, L_e, (-0.12, 0.12, 0.5)


def _blocked(p, q, blocker):
    """Does the segment p->q cross the blocker plane inside its footprint?"""
    bx0, bx1, bz = blocker
    dz = q[:, 2] - p[2]
    safe = torch.where(dz.abs() < 1e-9, torch.full_like(dz, 1e-9), dz)
    t = (bz - p[2]) / safe
    hit = (t > 0) & (t < 1)
    x_at = p[0] + t * (q[:, 0] - p[0])
    hit = hit & (x_at >= bx0) & (x_at <= bx1)
    return ~hit


def run_scene_b(cfg, blocker_scale: float = 0.004):
    env, probes, n_r, n_e, q, area, L_e, blocker = scene_b(blocker_scale)
    rows = []
    for p in probes:
        vis = _blocked(p, q, blocker)

        def physical(w, vis=vis):
            return torch.full((w.shape[0], 3), L_e, dtype=DTYPE) * vis[:, None].to(DTYPE)

        def gs_p(w, p=p):
            return query(env, p.expand(w.shape[0], 3), w, cfg=cfg)

        E_phys = irradiance(p, q, n_r, n_e, physical, area)
        E_gs = irradiance(p, q, n_r, n_e, gs_p, area)
        rows.append({
            "x": float(p[0]),
            "E_physical": float(E_phys[0]),
            "E_gs": float(E_gs[0]),
            "rel_err": float(abs(E_gs[0] - E_phys[0]) / max(E_phys[0], 1e-9)),
        })
    return rows


# ------------------------------------------------------------------- scene C
def scene_c():
    """Small bright source in a dark surround: HDR ratio preservation."""
    L_bright, L_dark = 100.0, 0.01
    bright = [grid_layer(-0.05, 0.05, -0.05, 0.05, 1.0 + dz, 5, 5, 0.02, 0.9, L_bright)
              for dz in (-0.01, 0.0, 0.01)]
    # Dark surround: a distant sheet, far enough that its support does not
    # reach in front of the bright source.
    dark = [grid_layer(-3.0, 3.0, -3.0, 3.0, 3.0, 16, 16, 0.2, 0.95, L_dark)]
    env = concat_envs(bright + dark)
    probes = torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.6, 0.0, 0.0]],
                          dtype=DTYPE)
    return env, probes, L_bright, L_dark


def run_scene_c(cfg):
    env, probes, L_bright, L_dark = scene_c()
    rows = []
    for p in probes:
        w_bright = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
        w_dark = torch.tensor([[0.5, 0.0, 1.0]], dtype=DTYPE)
        w_dark = w_dark / w_dark.norm(dim=-1, keepdim=True)
        Lb = query(env, p.expand(1, 3), w_bright, cfg=cfg)[0, 0].item()
        Ld = query(env, p.expand(1, 3), w_dark, cfg=cfg)[0, 0].item()
        rows.append({
            "x": float(p[0]),
            "L_bright": Lb,
            "L_dark": Ld,
            "ratio": Lb / max(Ld, 1e-12),
            "expected_ratio_floor": L_bright / L_dark,
        })
    return rows


# ---------------------------------------------------------------------- main
def main():
    cfg = QueryConfig(max_depth=64, srgb_primitives=False, support="sigma3")
    out = {"config": {"max_depth": cfg.max_depth, "support": cfg.support}}

    print("=" * 72)
    print("Scene A: finite rectangular emitter, near-field falloff")
    a = run_scene_a(cfg)
    for r in a:
        print(f"  x={r['x']:+.2f}  E_phys={r['E_physical']:.6f}  "
              f"E_gs={r['E_gs']:.6f}  rel={r['rel_err']:.3e}")
    out["scene_a"] = a

    print("=" * 72)
    print("Scene B: opaque blocker, shadow boundary")
    out["scene_b"] = {}
    for scale in (0.008, 0.004):
        b = run_scene_b(cfg, blocker_scale=scale)
        worst = max(r["rel_err"] for r in b)
        print(f"  blocker scale {scale:.3f}  (n_gauss={3 * (int(round(0.24 / (2*scale))) + 1) * (int(round(1.0 / (2*scale))) + 1)})"
              f"  worst rel={worst:.3e}")
        for r in b:
            print(f"    x={r['x']:+.2f}  E_phys={r['E_physical']:.6f}  "
                  f"E_gs={r['E_gs']:.6f}  rel={r['rel_err']:.3e}")
        out["scene_b"][f"scale_{scale}"] = b

    print("=" * 72)
    print("Scene C: HDR small source")
    c = run_scene_c(cfg)
    for r in c:
        print(f"  x={r['x']:+.2f}  L_bright={r['L_bright']:.4f}  "
              f"L_dark={r['L_dark']:.6f}  ratio={r['ratio']:.1f}")
    out["scene_c"] = c

    os.makedirs("results", exist_ok=True)
    with open("results/p3_nearfield.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/p3_nearfield.json")


if __name__ == "__main__":
    main()
