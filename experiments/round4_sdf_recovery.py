"""Round 4: SDF target recovery with different environment constraints.

Target: a sphere SDF ``|p - c| - r`` with two parameters, centre height ``z0``
and radius ``r`` (analytic SDF for this first two-parameter step; the voxel
grid is the next drop-in).  Albedo is fixed.

Environment constraint is the only variable across methods:

  true    true GS environment (control, not optimised)
  freeze  Gaussian geometry fixed at initialisation; opacity + SH optimised
  prior   geometry optimised with an L2 penalty towards the initialisation
  free    geometry optimised without a penalty

All methods start from the same environment initialisation and see the same
images, sampling budget and optimiser settings.  Target and environment are
updated **jointly** in every method except ``true``.

Reported per run: recovered ``z0``/``r``, environment centre/scale drift,
training loss and held-out view error.  ``freeze_detach`` repeats ``freeze``
with the environment query's ray gradient cut, to measure what the near-field
term contributes once the SDF already has silhouette gradients.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round4_sdf_recovery.py
"""
from __future__ import annotations

import json
import math
import os

import torch

from gs_env import GaussianEnv, QueryConfig
from gs_env.emitter import GSEmitter
from gs_env.shading import camera_rays, shade_diffuse
from experiments.p3_nearfield import concat_envs, grid_layer
from experiments.round3_learned_env import perturb

DTYPE = torch.float64
GT_Z0, GT_R = 0.15, 0.22
ALBEDO = torch.tensor([0.7, 0.65, 0.6], dtype=DTYPE)
SAMPLES = 24
RES = 10


def _cam(az_deg, dist=4.0, z=1.2):
    a = math.radians(az_deg)
    return dict(origin=(dist * math.cos(a), dist * math.sin(a), z),
                look_at=(0.0, 0.0, 0.10), up=(0.0, 0.0, 1.0),
                width=RES, height=RES, fov_deg=10.0)


TRAIN_VIEWS = [_cam(30.0), _cam(120.0), _cam(210.0), _cam(300.0)]
TEST_VIEWS = [_cam(75.0), _cam(255.0)]


def round4_environment():
    """A larger, closer light than the round-2/3 scene, so the sphere is lit."""
    light = [grid_layer(-0.18, 0.18, -0.18, 0.18, 0.7 + dz, 5, 5, 0.04, 0.9, 1.0)
             for dz in (-0.015, 0.0, 0.015)]
    return concat_envs(light)


def soft_sphere(o, d, center, r, width):
    """Differentiable soft silhouette from the ray-sphere distance.

    A hard hit mask has an impulse-like gradient; the coverage ramp gives a
    usable gradient for the radius, which is otherwise only observed at the
    silhouette.
    """
    oc = o - center
    a = (d * d).sum(-1)
    t_peak = -(oc * d).sum(-1) / torch.clamp(a, min=1e-30)
    p_close = o + t_peak[:, None] * d
    b = (p_close - center).norm(dim=-1)
    coverage = torch.sigmoid((r - b) / width)
    disc = r * r - b * b
    t_hit = t_peak - torch.sqrt(torch.clamp(disc, min=0.0))
    p = o + t_hit[:, None] * d
    n = (p - center) / torch.clamp(r, min=1e-12)
    return p, n, coverage


def make_emitter(env, detach_ray=False):
    return GSEmitter(env, region=None, exclusion="none",
                     cfg=QueryConfig(max_depth=32, support="sigma3",
                                     detach_ray=detach_ray))


def render(env, z0, r, views, detach_ray=False, seed=0, ss=2):
    """Render views with ``ss x ss`` supersampling and a box downsample.

    The hard silhouette gives an impulse-like gradient; supersampling turns the
    edge into a fractional-coverage ramp so that gradient descent sees it.
    """
    emitter = make_emitter(env, detach_ray=detach_ray)
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE), z0])
    imgs = []
    for i, cam in enumerate(views):
        cam_ss = dict(cam)
        cam_ss["width"] = cam["width"] * ss
        cam_ss["height"] = cam["height"] * ss
        o, d, _uv = camera_rays(dtype=DTYPE, **cam_ss)
        p, n, coverage = soft_sphere(o, d, center, r, width=0.03)
        shade = shade_diffuse(emitter, p, n, ALBEDO,
                              n_samples=SAMPLES, seed=seed + i)
        img = coverage[:, None] * shade
        if ss > 1:
            w, h = cam["width"], cam["height"]
            img = img.reshape(w, ss, h, ss, 3).mean(dim=(1, 3)).reshape(-1, 3)
        imgs.append(img)
    return imgs


def env_from_params(init, centers=None, log_scales=None, opacity_logit=None, sh=None):
    return GaussianEnv(
        centers=init.centers if centers is None else centers,
        scales=init.scales if log_scales is None else torch.exp(log_scales),
        quats=init.quats,
        opacities=(init.opacities if opacity_logit is None
                   else torch.sigmoid(opacity_logit)),
        sh=init.sh if sh is None else sh,
    )


def drift(init, env):
    c = float((env.centers - init.centers).norm(dim=-1).mean())
    s = float((torch.log(env.scales) - torch.log(init.scales)).abs().mean())
    return c, s


def optimise(gt, init, method, targets, iters=80, prior_weight=10.0,
             detach_ray=False, log_every=10, ss=1):
    """Joint target + environment optimisation with LBFGS.

    LBFGS is needed here: Adam follows the silhouette/shading ridge but stops
    short of the narrow global minimum (see the round-4 notes).
    """
    env_fixed = gt if method == "true" else (init if method == "init" else None)

    z0 = torch.tensor(0.05, dtype=DTYPE, requires_grad=True)
    log_r = torch.tensor(math.log(0.16), dtype=DTYPE, requires_grad=True)
    params = [z0, log_r]

    centers = log_scales = opacity_logit = sh = None
    if method in ("freeze", "freeze_detach", "prior", "free"):
        opacity_logit = torch.logit(init.opacities).clone().requires_grad_(True)
        sh = init.sh.clone().requires_grad_(True)
        params += [opacity_logit, sh]
    if method in ("prior", "free"):
        centers = init.centers.clone().requires_grad_(True)
        log_scales = torch.log(init.scales).clone().requires_grad_(True)
        params += [centers, log_scales]

    opt = torch.optim.LBFGS(params, lr=0.2, max_iter=1, history_size=20,
                            line_search_fn="strong_wolfe")

    history = []
    state = {"loss": float("nan")}

    for it in range(iters):
        def closure():
            opt.zero_grad()
            env = env_fixed if method == "true" else env_from_params(
                init, centers, log_scales, opacity_logit, sh)
            imgs = render(env, z0, torch.exp(log_r), TRAIN_VIEWS,
                          detach_ray=detach_ray, ss=ss)
            loss = sum(((im - ref) ** 2).mean() for im, ref in zip(imgs, targets))
            if method == "prior":
                loss = loss + prior_weight * (
                    ((centers - init.centers) ** 2).mean()
                    + ((log_scales - torch.log(init.scales)) ** 2).mean())
            loss.backward()
            state["loss"] = float(loss)
            return loss

        opt.step(closure)
        if it % log_every == 0 or it == iters - 1:
            with torch.no_grad():
                env_cur = env_fixed if method == "true" else env_from_params(
                    init, centers, log_scales, opacity_logit, sh)
                cd, sd = drift(init, env_cur)
            history.append({"it": it, "loss": state["loss"],
                            "z0": float(z0), "r": float(torch.exp(log_r)),
                            "centre_drift": cd, "scale_drift": sd})
    env_cur = env_fixed if method == "true" else env_from_params(
        init, centers, log_scales, opacity_logit, sh)
    return float(z0), float(torch.exp(log_r)), history, env_cur


def heldout_error(env, z0, r):
    gt_env = round4_environment()
    with torch.no_grad():
        a = render(env, torch.tensor(z0, dtype=DTYPE), torch.tensor(r, dtype=DTYPE),
                   TEST_VIEWS)
        b = render(gt_env, torch.tensor(GT_Z0, dtype=DTYPE),
                   torch.tensor(GT_R, dtype=DTYPE), TEST_VIEWS)
    return float(sum(((x - y) ** 2).mean() for x, y in zip(a, b)))


def main():
    gt = round4_environment()
    with torch.no_grad():
        targets = render(gt, torch.tensor(GT_Z0, dtype=DTYPE),
                         torch.tensor(GT_R, dtype=DTYPE), TRAIN_VIEWS)

    out = {"gt": {"z0": GT_Z0, "r": GT_R}, "clean": {}, "sensitivity": {}}

    print("=" * 72)
    print("Constraint comparison, environment initialised at the truth")
    for method in ("true", "freeze", "freeze_detach", "prior", "free"):
        z0, r, hist, env = optimise(gt, gt, method, targets, iters=40, ss=2)
        cd, sd = drift(gt, env) if method != "true" else (0.0, 0.0)
        he = heldout_error(env, z0, r)
        print(f"  {method:6s} z0={z0:.4f} r={r:.4f} "
              f"err=({abs(z0-GT_Z0):.4f},{abs(r-GT_R):.4f}) "
              f"drift=({cd:.4f},{sd:.4f}) heldout={he:.2e}")
        out["clean"][method] = {
            "z0": z0, "r": r, "z0_err": abs(z0 - GT_Z0), "r_err": abs(r - GT_R),
            "centre_drift": cd, "scale_drift": sd, "heldout_mse": he,
            "history": hist,
        }

    print("=" * 72)
    print("Initialisation sensitivity, environment perturbed (centres 0.02, "
          "opacity 0.6x, SH 0.4x)")
    init = perturb(gt, seed=0)
    for method in ("init", "freeze"):
        z0, r, hist, env = optimise(gt, init, method, targets, iters=40, ss=2)
        cd, sd = drift(init, env)
        he = heldout_error(env, z0, r)
        print(f"  {method:6s} z0={z0:.4f} r={r:.4f} "
              f"err=({abs(z0-GT_Z0):.4f},{abs(r-GT_R):.4f}) "
              f"drift=({cd:.4f},{sd:.4f}) heldout={he:.2e}")
        out["sensitivity"][method] = {
            "z0": z0, "r": r, "z0_err": abs(z0 - GT_Z0), "r_err": abs(r - GT_R),
            "centre_drift": cd, "scale_drift": sd, "heldout_mse": he,
            "history": hist,
        }

    os.makedirs("results", exist_ok=True)
    with open("results/round4_sdf_recovery.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote results/round4_sdf_recovery.json")


if __name__ == "__main__":
    main()
