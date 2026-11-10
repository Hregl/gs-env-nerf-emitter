"""Round 6: does the background observe the light that illuminates the target?

Two stages:

1. **Importance-weighted coverage.**  For each environment Gaussian, compute
   its contribution to the target's shading rays and to each training camera's
   background rays.  Report the contribution-weighted fraction of the target
   illumination that comes from Gaussians observed by 0, 1, or >= 2 cameras.
   The true environment is used only for this diagnostic.

2. **Same-pixel-budget comparison.**  8x12^2 baseline vs 32x12^2 (more views)
   vs 8x24^2 (higher resolution), the latter two with 4608 raw pixels.  Compare
   the held-out target illumination error after the cheap environment pre-fit.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round6_coverage.py
"""
from __future__ import annotations

import json
import math
import os
import time

import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.gaussians import quat_to_matrix
from gs_env.sh import sh_basis, sh_color_from_basis
from gs_env.shading import camera_rays, cosine_hemisphere, shade_diffuse
from gs_env.support import SupportSurface
from experiments.round5_image_env import (GT_ALBEDO, GT_R, GT_Z0, TEST_VIEWS,
                                          DTYPE, fit_environment, make_emitter,
                                          perturb_env, shell_env, soft_sphere,
                                          TRAIN_VIEWS, bg_error)

CFG = QueryConfig(max_depth=48, support="sigma3")
SAMPLES = 24


# ------------------------------------------------------- per-Gaussian energy
def contributions(env, origins, dirs, cfg=CFG):
    """Total contribution of each Gaussian to a batch of rays."""
    dtype = origins.dtype
    centers = env.centers.to(dtype)
    scales = env.scales.to(dtype)
    rot = quat_to_matrix(env.quats.to(dtype))
    opacities = env.opacities.to(dtype)
    sh = env.sh.to(dtype)

    o_l = torch.einsum("mnj,nji->mni", origins[:, None, :] - centers[None], rot) / scales
    d_l = torch.einsum("mj,nji->mni", dirs, rot) / scales
    t_hit, valid = SupportSurface(cfg.support, dtype=dtype).hit(o_l, d_l)

    a = (d_l * d_l).sum(-1)
    b = (o_l * d_l).sum(-1)
    t_peak = -b / torch.clamp(a, min=1e-30)
    p_l = o_l + t_peak[..., None] * d_l
    density = torch.exp(-0.5 * (p_l * p_l).sum(-1))
    alpha = torch.clamp(opacities[None, :] * density, max=cfg.alpha_clamp)
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))

    order = torch.argsort(t_hit, dim=1, stable=True)
    n_valid = valid.sum(dim=1)
    basis = sh_basis(dirs / dirs.norm(dim=-1, keepdim=True), env.degree)

    contrib = torch.zeros(len(env), dtype=dtype)
    beta = torch.ones(origins.shape[0], dtype=dtype)
    alive = n_valid > 0
    steps = max(1, cfg.max_depth)
    for k in range(min(steps, len(env))):
        idx = order[:, k]
        step_alive = alive & (k < n_valid)
        if not bool(step_alive.any()):
            break
        alpha_k = alpha.gather(1, idx[:, None]).squeeze(1)
        emission = sh_color_from_basis(sh.index_select(0, idx), basis)
        e = (beta[:, None] * alpha_k[:, None] * emission).sum(-1)
        e = torch.where(step_alive, e, torch.zeros_like(e))
        contrib.index_add_(0, idx, e)
        beta = torch.where(step_alive, beta * (1.0 - alpha_k), beta)
        alive = step_alive & (beta > cfg.transmittance_cutoff)
    return contrib


def target_shading_rays(env, views, z0=GT_Z0, r=GT_R, albedo=GT_ALBEDO):
    """The actual rays used by the diffuse shading of the target."""
    emitter = make_emitter(env)
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE),
                          torch.tensor(z0, dtype=DTYPE)])
    os_, ds_ = [], []
    for i, c in enumerate(views):
        o, d, _ = camera_rays(dtype=DTYPE, **c)
        p, n, cov = soft_sphere(o, d, center, torch.tensor(r, dtype=DTYPE), 0.03)
        sel = cov > 0.5
        p, n = p[sel], n[sel]
        wi = cosine_hemisphere(n, SAMPLES, seed=i)          # (P, S, 3)
        os_.append((p[:, None, :] + 1e-4 * wi).reshape(-1, 3))
        ds_.append(wi.reshape(-1, 3))
    return torch.cat(os_), torch.cat(ds_)


def background_rays(views, z0=GT_Z0, r=GT_R):
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE),
                          torch.tensor(z0, dtype=DTYPE)])
    os_, ds_ = [], []
    for c in views:
        o, d, _ = camera_rays(dtype=DTYPE, **c)
        _p, _n, cov = soft_sphere(o, d, center, torch.tensor(r, dtype=DTYPE), 0.03)
        bg = cov < 0.01
        os_.append(o[bg]); ds_.append(d[bg])
    return torch.cat(os_, 0), torch.cat(ds_, 0)


def coverage_report(env, views):
    o_t, d_t = target_shading_rays(env, views)
    w = contributions(env, o_t, d_t)
    w = w / w.sum().clamp(min=1e-30)

    n_obs = torch.zeros(len(env), dtype=torch.long)
    for c in views:
        o_b, d_b = background_rays([c])
        cb = contributions(env, o_b, d_b)
        seen = cb > 1e-4 * cb.max().clamp(min=1e-30)
        n_obs += seen.long()

    return {
        "frac_weight_0_cameras": float(w[n_obs == 0].sum()),
        "frac_weight_1_camera": float(w[n_obs == 1].sum()),
        "frac_weight_ge2_cameras": float(w[n_obs >= 2].sum()),
        "n_gaussians": len(env),
        "n_observed": int((n_obs > 0).sum()),
        "n_never_observed": int((n_obs == 0).sum()),
    }


# --------------------------------------------------- coverage comparison
def make_views(n_views, res):
    """Evenly spaced views starting at 30 deg (the baseline azimuths)."""
    views = []
    for i in range(n_views):
        a = math.radians(30.0 + 360.0 * i / n_views)
        views.append(dict(origin=(math.cos(a), math.sin(a), 0.35),
                          look_at=(0.0, 0.0, 0.10), up=(0.0, 0.0, 1.0),
                          width=res, height=res, fov_deg=40.0))
    return views


def illumination_error(env, views, res=12):
    test = []
    for c in TEST_VIEWS:
        cc = dict(c); cc["width"] = res; cc["height"] = res
        test.append(cc)
    emitter = make_emitter(env)
    true_emitter = make_emitter(shell_env())
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE),
                          torch.tensor(GT_Z0, dtype=DTYPE)])
    num = den = 0.0
    bright = dark = 0.0
    nb = nd = 0
    for i, c in enumerate(test):
        o, d, _ = camera_rays(dtype=DTYPE, **c)
        p, n, cov = soft_sphere(o, d, center, torch.tensor(GT_R, dtype=DTYPE), 0.03)
        sel = cov > 0.5
        p, n = p[sel], n[sel]
        wi = cosine_hemisphere(n, SAMPLES, seed=100 + i).reshape(-1, 3)
        pp = p[:, None, :] + 1e-4 * wi
        a = shade_diffuse(emitter, p, n, GT_ALBEDO, SAMPLES, seed=100 + i)
        b = shade_diffuse(true_emitter, p, n, GT_ALBEDO, SAMPLES, seed=100 + i)
        num += float(((a - b) ** 2).sum())
        den += float((b ** 2).sum())
        cos = (n * torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)).sum(-1)
        for mask, tag in ((cos > 0.5, "b"), (cos < 0.0, "d")):
            if int(mask.sum()) == 0:
                continue
            r = float((a[mask] - b[mask]).abs().mean())
            if tag == "b":
                bright += r; nb += 1
            else:
                dark += r; nd += 1
    rel = num / max(den, 1e-12)
    return {"rel_l2": rel, "rel_norm": math.sqrt(rel),
            "bright_abs": bright / max(nb, 1),
            "dark_abs": dark / max(nd, 1)}


def main():
    true_env = shell_env()
    init = perturb_env(true_env, seed=0)

    print("=" * 72)
    print("1. Importance-weighted coverage of the target illumination")
    cov = coverage_report(true_env, TRAIN_VIEWS)
    for k, v in cov.items():
        print(f"  {k}: {v}")

    print("=" * 72)
    print("2. Same-pixel-budget comparison (environment pre-fit only)")
    settings = [
        ("baseline_8x12", make_views(8, 12)),
        ("more_views_32x12", make_views(32, 12)),
        ("higher_res_8x24", make_views(8, 24)),
    ]
    out = {"coverage": cov, "settings": {}}
    for name, views in settings:
        t0 = time.time()
        fitted, hist, ft = fit_environment(true_env, init, views, iters=250)
        err = illumination_error(fitted, views)
        out["settings"][name] = {
            "n_views": len(views), "res": views[0]["width"],
            "raw_pixels": len(views) * views[0]["width"] ** 2,
            "fit_loss": [hist[0], hist[-1]], "fit_time_s": ft,
            "bg_error_train": bg_error(fitted, true_env, views), **err,
        }
        print(f"  {name:18s} views={len(views):2d} res={views[0]['width']:2d} "
              f"fit {hist[0]:.2e}->{hist[-1]:.2e} ({ft:.0f}s)  "
              f"illum rel_mse={err['rel_l2']:.3e} rel_norm={err['rel_norm']:.3e} "
              f"bright={err['bright_abs']:.2e} dark={err['dark_abs']:.2e}")

    os.makedirs("results", exist_ok=True)
    with open("results/round6_coverage.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round6_coverage.json")


if __name__ == "__main__":
    main()
