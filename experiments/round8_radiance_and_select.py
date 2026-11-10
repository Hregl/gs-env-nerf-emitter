"""Round 8: separate the causes of the image-init illumination error.

Three cheap experiments on the existing 8x24 background observations:

1. **Re-solve radiance on the existing 288 Gaussians** with the same solver as
   the true-geometry control (dim prior on unobserved).  Tests whether the
   "assign pixel brightness to bins" step is the problem.
2. **Refine only the bright bins** (split high-radiance bins, halve the scale),
   keeping the dim prior elsewhere.  Tests whether bright-patch resolution is
   the problem.
3. **Candidate selection on the 8x12 recovery images**: for each candidate
   environment, scan (z0, r) near the truth, solve the RGB albedo directly by
   least squares, and report the shape-loss minimum and the bright-side error.

All metrics: `rel_mse` is a squared-norm ratio; `rel_norm = sqrt(rel_mse)`.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round8_radiance_and_select.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

from gs_env import GaussianEnv
from gs_env.shading import camera_rays, shade_diffuse
from experiments.round5_image_env import (GT_ALBEDO, GT_R, GT_Z0, DTYPE,
                                          TRAIN_VIEWS, fit_environment,
                                          perturb_env, shell_env, soft_sphere)
from experiments.round5_joint import render_full, target_error
from experiments.round6_coverage import (background_rays, illumination_error,
                                         make_views)
from experiments.round7_image_init import (DIM_PRIOR, R_SHELL, SH_C0, image_init,
                                           ray_weights)

import torch as _t
from gs_env import QueryConfig, query

CFG = QueryConfig(max_depth=48, support="sigma3")
SAMPLES = 24


# ------------------------------------------------- 1. radiance re-solve
def resolve_radiance(env, views):
    o, d = background_rays(views)
    with torch.no_grad():
        b = query(shell_env(), o, d, cfg=CFG)
    W = ray_weights(env, o, d).numpy().astype(np.float64)
    base = 0.5 * W.sum(1, keepdims=True)
    observed = W.sum(0) > 1e-6 * W.sum(0).max()
    prior = (DIM_PRIOR - 0.5) / SH_C0
    sh = torch.full_like(env.sh, prior)
    Ao = SH_C0 * W[:, observed]
    gram = Ao.T @ Ao
    lam = 1e-2 * float(np.trace(gram)) / max(gram.shape[0], 1)
    for ch in range(3):
        rhs = b[:, ch].numpy().astype(np.float64) - base[:, 0]
        lhs = gram + lam * np.eye(gram.shape[0])
        sol = np.linalg.solve(lhs, Ao.T @ rhs + lam * prior)
        sh[observed, 0, ch] = torch.tensor(np.maximum(sol, -0.5 / SH_C0), dtype=DTYPE)
    return GaussianEnv(env.centers, env.scales, env.quats, env.opacities, sh), int(observed.sum())


# ------------------------------------------------- 2. bright-bin refinement
def refine_bright(env, threshold=0.1, factor=2):
    centers, scales, sh = [], [], []
    for i in range(len(env)):
        L = 0.5 + SH_C0 * float(env.sh[i, 0, 0])
        c = env.centers[i]
        if L > threshold:
            dirs = c / c.norm()
            az = math.atan2(float(dirs[1]), float(dirs[0]))
            el = math.asin(float(torch.clamp(dirs[2], -1.0, 1.0)))
            for da in (-1, 1):
                for de in (-1, 1):
                    a = az + da * math.pi / 24 / factor
                    e = el + de * math.pi / 24 / factor
                    nd = torch.tensor([math.cos(e) * math.cos(a),
                                       math.cos(e) * math.sin(a),
                                       math.sin(e)], dtype=DTYPE)
                    centers.append(nd * R_SHELL)
                    scales.append(env.scales[i] / factor)
                    sh.append(env.sh[i])
        else:
            centers.append(c); scales.append(env.scales[i]); sh.append(env.sh[i])
    n = len(centers)
    return GaussianEnv(torch.stack(centers), torch.stack(scales),
                       torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=DTYPE).expand(n, 4).contiguous(),
                       torch.full((n,), 0.95, dtype=DTYPE), torch.stack(sh))


# ------------------------------------------------- 3. candidate selection
def shading_terms(env, z0, r, views):
    """Per-view target shading per unit albedo, on the 8x12 training grid."""
    from experiments.round5_image_env import make_emitter
    emitter = make_emitter(env)
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE),
                          torch.tensor(z0, dtype=DTYPE)])
    out = []
    for i, c in enumerate(views):
        o, d, _ = camera_rays(dtype=DTYPE, **c)
        p, n, cov = soft_sphere(o, d, center, torch.tensor(r, dtype=DTYPE), 0.03)
        shade = shade_diffuse(emitter, p, n, torch.ones(3, dtype=DTYPE),
                              n_samples=SAMPLES, seed=i)
        out.append(cov[:, None] * shade)
    return out


def reference_targets(true_env, views):
    """Reference images with the true environment's background removed."""
    from experiments.round5_image_env import make_emitter
    emitter = make_emitter(true_env)
    out = []
    with torch.no_grad():
        for i, c in enumerate(views):
            o, d, _ = camera_rays(dtype=DTYPE, **c)
            center = torch.stack([torch.zeros((), dtype=DTYPE),
                                  torch.zeros((), dtype=DTYPE),
                                  torch.tensor(GT_Z0, dtype=DTYPE)])
            p, n, cov = soft_sphere(o, d, center, torch.tensor(GT_R, dtype=DTYPE), 0.03)
            shade = shade_diffuse(emitter, p, n, GT_ALBEDO, n_samples=SAMPLES, seed=i)
            out.append(cov[:, None] * shade)
    return out


def shape_loss(env, z0, r, ref_targets, views):
    terms = shading_terms(env, z0, r, views)
    num = torch.zeros(3, dtype=DTYPE); den = torch.zeros(3, dtype=DTYPE)
    for S, ref in zip(terms, ref_targets):
        num += (ref * S).sum(0)
        den += (S * S).sum(0)
    albedo = num / den.clamp(min=1e-12)
    resid = 0.0
    for S, ref in zip(terms, ref_targets):
        resid += float(((albedo * S - ref) ** 2).sum())
    return resid, albedo


def main():
    true_env = shell_env()
    views24 = make_views(8, 24)
    img_env, meta = image_init(true_env, views24)
    ref_targets = reference_targets(true_env, TRAIN_VIEWS)

    out = {"metrics": "rel_mse = squared-norm ratio; rel_norm = sqrt(rel_mse)"}

    print("=" * 72)
    print("Reference points")
    e_img = illumination_error(img_env, views24)
    print(f"  image init (assigned radiance): rel_mse={e_img['rel_l2']:.4f} "
          f"rel_norm={e_img['rel_norm']:.4f} bright={e_img['bright_abs']:.2e} "
          f"dark={e_img['dark_abs']:.2e}")

    print("=" * 72)
    print("1. Re-solve radiance on the existing 288 Gaussians")
    env1, n_obs = resolve_radiance(img_env, views24)
    e1 = illumination_error(env1, views24)
    print(f"  observed {n_obs}/288  rel_mse={e1['rel_l2']:.4f} "
          f"rel_norm={e1['rel_norm']:.4f} bright={e1['bright_abs']:.2e} "
          f"dark={e1['dark_abs']:.2e}")

    print("=" * 72)
    print("2. Refine bright bins only")
    env2 = refine_bright(img_env)
    e2 = illumination_error(env2, views24)
    print(f"  n={len(env2)}  rel_mse={e2['rel_l2']:.4f} rel_norm={e2['rel_norm']:.4f} "
          f"bright={e2['bright_abs']:.2e} dark={e2['dark_abs']:.2e}")

    print("=" * 72)
    print("3. Candidate selection on the 8x12 recovery images")
    zs = torch.linspace(0.09, 0.21, 7, dtype=DTYPE)
    rs = torch.linspace(0.16, 0.28, 7, dtype=DTYPE)
    cands = {"image_init": img_env, "radiance_resolved": env1,
             "bright_refined": env2}
    for name, env in cands.items():
        best = (1e18, None, None)
        for z in zs:
            for r in rs:
                L, _ = shape_loss(env, float(z), float(r), ref_targets, TRAIN_VIEWS)
                if L < best[0]:
                    best = (L, float(z), float(r))
        e = illumination_error(env, views24)
        print(f"  {name:20s} best shape loss {best[0]:.3e} at z={best[1]:.3f} "
              f"r={best[2]:.3f}  (truth 0.15/0.22)  illum_norm={e['rel_norm']:.3f}")
        out.setdefault(name, {}).update({
            "best_loss": best[0], "best_z0": best[1], "best_r": best[2],
            "illum_rel_mse": e["rel_l2"], "illum_rel_norm": e["rel_norm"],
            "bright_abs": e["bright_abs"], "dark_abs": e["dark_abs"]})

    out.setdefault("image_init_assigned", {}).update({"illum_rel_mse": e_img["rel_l2"],
                                  "illum_rel_norm": e_img["rel_norm"],
                                  "bright_abs": e_img["bright_abs"],
                                  "dark_abs": e_img["dark_abs"]})
    out.setdefault("radiance_resolved", {}).update({"n_observed": n_obs,
                                "illum_rel_mse": e1["rel_l2"],
                                "illum_rel_norm": e1["rel_norm"],
                                "bright_abs": e1["bright_abs"],
                                "dark_abs": e1["dark_abs"]})
    out.setdefault("bright_refined", {}).update({"n_gaussians": len(env2),
                             "illum_rel_mse": e2["rel_l2"],
                             "illum_rel_norm": e2["rel_norm"],
                             "bright_abs": e2["bright_abs"],
                             "dark_abs": e2["dark_abs"]})

    os.makedirs("results", exist_ok=True)
    with open("results/round8_radiance_and_select.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round8_radiance_and_select.json")


if __name__ == "__main__":
    main()
