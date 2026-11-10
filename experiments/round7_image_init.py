"""Round 7: an image-derived environment initialisation, and a cheap control.

Main experiment: initialise the environment GS from the **background
correspondences of the calibrated training views** (8 x 24^2), with no access
to the true shell's position, scale or bright-patch location.  Each background
pixel is back-projected onto a shell whose radius comes from the camera layout;
the observed radiance is the pixel value.  Empty bins are filled by a coarse
dim shell (an explicitly recorded prior).

Control: keep the true Gaussian positions, scales and opacities, and estimate
only a constant RGB radiance per Gaussian on the same background rays.  With
the compositing weights fixed this is a linear least-squares problem.

Both are scored on the same held-out target illumination error and the
bright/dark absolute residuals.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round7_image_init.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.gaussians import quat_to_matrix
from gs_env.sh import sh_basis, sh_color_from_basis
from gs_env.shading import camera_rays
from gs_env.support import SupportSurface
from experiments.round5_image_env import (DTYPE, fit_environment, shell_env,
                                          perturb_env, soft_sphere)
from experiments.round6_coverage import (CFG, background_rays,
                                         illumination_error, make_views)

R_SHELL = 2.5
N_AZ, N_EL = 24, 12
GAUSS_SCALE = 0.3
DIM_PRIOR = 0.02
SH_C0 = 0.28209479177387814


# ------------------------------------------------------- image initialisation
def shell_hit(o, d, radius=R_SHELL):
    b = 2.0 * (o * d).sum(-1)
    c = (o * o).sum(-1) - radius ** 2
    disc = b * b - 4.0 * c
    t = (-b + torch.sqrt(torch.clamp(disc, min=0.0))) / 2.0
    return o + t[:, None] * d


def image_init(true_env, views):
    """Back-project background pixels onto a shell and bin them."""
    pts, vals = [], []
    for c in views:
        o, d, _ = camera_rays(dtype=DTYPE, **c)
        center = torch.stack([torch.zeros((), dtype=DTYPE),
                              torch.zeros((), dtype=DTYPE),
                              torch.tensor(0.15, dtype=DTYPE)])
        _p, _n, cov = soft_sphere(o, d, center, torch.tensor(0.22, dtype=DTYPE), 0.03)
        bg = cov < 0.01
        o, d = o[bg], d[bg]
        p = shell_hit(o, d)
        with torch.no_grad():
            L = query(true_env, o, d, cfg=CFG)
        pts.append(p); vals.append(L)
    pts = torch.cat(pts, 0); vals = torch.cat(vals, 0)

    dirs = pts / pts.norm(dim=-1, keepdim=True)
    az = torch.atan2(dirs[:, 1], dirs[:, 0]) % (2 * math.pi)
    el = torch.asin(torch.clamp(dirs[:, 2], -1.0, 1.0))
    ia = torch.clamp((az / (2 * math.pi) * N_AZ).long(), 0, N_AZ - 1)
    ie = torch.clamp(((el + math.pi / 2) / math.pi * N_EL).long(), 0, N_EL - 1)

    centers, radiances, filled = [], [], []
    for a in range(N_AZ):
        for e in range(N_EL):
            sel = (ia == a) & (ie == e)
            az_c = (a + 0.5) * 2 * math.pi / N_AZ
            el_c = (e + 0.5) * math.pi / N_EL - math.pi / 2
            dir_c = torch.tensor([math.cos(el_c) * math.cos(az_c),
                                  math.cos(el_c) * math.sin(az_c),
                                  math.sin(el_c)], dtype=DTYPE)
            centers.append(dir_c * R_SHELL)
            if int(sel.sum()) > 0:
                radiances.append(vals[sel].mean(0))
                filled.append(True)
            else:
                radiances.append(torch.full((3,), DIM_PRIOR, dtype=DTYPE))
                filled.append(False)

    centers = torch.stack(centers)
    rad = torch.stack(radiances)
    n = centers.shape[0]
    sh = torch.zeros(n, 1, 3, dtype=DTYPE)
    sh[:, 0, :] = (rad - 0.5) / SH_C0
    env = GaussianEnv(centers, torch.full((n, 3), GAUSS_SCALE, dtype=DTYPE),
                      torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=DTYPE).expand(n, 4).contiguous(),
                      torch.full((n,), 0.95, dtype=DTYPE), sh)
    meta = {"n_bins": n, "n_filled_from_pixels": int(sum(filled)),
            "n_prior_bins": int(n - sum(filled)), "scale": GAUSS_SCALE,
            "radius": R_SHELL, "prior": "empty bins filled with dim coarse shell"}
    return env, meta


# ----------------------------------------------------- true-geometry control
def ray_weights(env, o, d, cfg=CFG):
    """(M, N) compositing weights ``beta * alpha`` at each hit."""
    dtype = o.dtype
    centers = env.centers.to(dtype); scales = env.scales.to(dtype)
    rot = quat_to_matrix(env.quats.to(dtype))
    opacities = env.opacities.to(dtype)
    o_l = torch.einsum("mnj,nji->mni", o[:, None, :] - centers[None], rot) / scales
    d_l = torch.einsum("mj,nji->mni", d, rot) / scales
    t_hit, valid = SupportSurface(cfg.support, dtype=dtype).hit(o_l, d_l)
    a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
    t_peak = -b / torch.clamp(a, min=1e-30)
    p_l = o_l + t_peak[..., None] * d_l
    density = torch.exp(-0.5 * (p_l * p_l).sum(-1))
    alpha = torch.clamp(opacities[None, :] * density, max=cfg.alpha_clamp)
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
    order = torch.argsort(t_hit, dim=1, stable=True)
    n_valid = valid.sum(dim=1)

    W = torch.zeros(o.shape[0], len(env), dtype=dtype)
    beta = torch.ones(o.shape[0], dtype=dtype)
    alive = n_valid > 0
    for k in range(min(max(1, cfg.max_depth), len(env))):
        idx = order[:, k]
        step_alive = alive & (k < n_valid)
        if not bool(step_alive.any()):
            break
        alpha_k = alpha.gather(1, idx[:, None]).squeeze(1)
        w = torch.where(step_alive, beta * alpha_k, torch.zeros_like(beta))
        W.scatter_add_(1, idx[:, None], w[:, None])
        beta = torch.where(step_alive, beta * (1.0 - alpha_k), beta)
        alive = step_alive & (beta > cfg.transmittance_cutoff)
    return W


def true_geometry_control(true_env, views):
    o, d = background_rays(views)
    with torch.no_grad():
        b = query(true_env, o, d, cfg=CFG)
    W = ray_weights(true_env, o, d)
    Wn = W.numpy().astype(np.float64)
    base = 0.5 * Wn.sum(1, keepdims=True)

    observed = Wn.sum(0) > 1e-6 * Wn.sum(0).max()
    dim_dc = (DIM_PRIOR - 0.5) / SH_C0
    sh = torch.full_like(true_env.sh, dim_dc)
    for ch in range(3):
        rhs = b[:, ch].numpy().astype(np.float64) - base[:, 0]
        A = SH_C0 * Wn[:, observed]
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        sh[observed, 0, ch] = torch.tensor(
            np.maximum(sol, -0.5 / SH_C0), dtype=DTYPE)

    # Oracle-prior variant: true radiance on the unobserved Gaussians.
    sh_oracle = sh.clone()
    sh_oracle[~observed] = true_env.sh[~observed]
    return (GaussianEnv(true_env.centers, true_env.scales, true_env.quats,
                        true_env.opacities, sh),
            GaussianEnv(true_env.centers, true_env.scales, true_env.quats,
                        true_env.opacities, sh_oracle),
            int(observed.sum()))


def main():
    true_env = shell_env()
    views = make_views(8, 24)

    print("=" * 72)
    print("Image initialisation from background correspondences (8x24)")
    img_env, meta = image_init(true_env, views)
    for k, v in meta.items():
        print(f"  {k}: {v}")
    e0 = illumination_error(img_env, views)
    print(f"  illumination (as initialised): rel_mse={e0['rel_l2']:.3e} "
          f"rel_norm={e0['rel_norm']:.3e} bright={e0['bright_abs']:.2e} "
          f"dark={e0['dark_abs']:.2e}")

    fitted, hist, ft = fit_environment(true_env, img_env, views, iters=250)
    e1 = illumination_error(fitted, views)
    print(f"  after pre-fit {hist[0]:.2e}->{hist[-1]:.2e} ({ft:.0f}s): "
          f"rel_mse={e1['rel_l2']:.3e} rel_norm={e1['rel_norm']:.3e} "
          f"bright={e1['bright_abs']:.2e} dark={e1['dark_abs']:.2e}")

    print("=" * 72)
    print("True-geometry control (fix positions/scales/opacities, fit constant RGB)")
    ctrl, ctrl_oracle, n_obs = true_geometry_control(true_env, views)
    e2 = illumination_error(ctrl, views)
    e3 = illumination_error(ctrl_oracle, views)
    print(f"  observed Gaussians: {n_obs}/{len(true_env)}")
    print(f"  illumination (dim prior): rel_mse={e2['rel_l2']:.3e} "
          f"rel_norm={e2['rel_norm']:.3e} bright={e2['bright_abs']:.2e} "
          f"dark={e2['dark_abs']:.2e}")
    print(f"  illumination (true radiance): rel_mse={e3['rel_l2']:.3e} "
          f"rel_norm={e3['rel_norm']:.3e}")

    out = {
        "image_init": {"meta": meta, "initial": e0, "after_prefit": e1},
        "true_geometry_control_dim_prior": e2,
        "true_geometry_control_oracle_prior": e3,
        "n_observed": n_obs,
        "baseline_8x24_reference": 0.491,
    }
    os.makedirs("results", exist_ok=True)
    torch.save({"centers": img_env.centers, "scales": img_env.scales,
                "quats": img_env.quats, "opacities": img_env.opacities,
                "sh": img_env.sh}, "results/round7_image_init.pt")
    with open("results/round7_image_init.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round7_image_init.json and round7_image_init.pt")


if __name__ == "__main__":
    main()
