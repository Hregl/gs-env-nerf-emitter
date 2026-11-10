"""Round 5: an environment fitted only from training images, then used to
recover target shape and material.

Scene: a Gaussian shell (bright patch + dim surround) around a sphere SDF
target.  The environment is pre-fitted from the **background pixels of the
training views only**; the target geometry and material are then recovered
with that environment fixed.  A true-environment control and a held-out view /
relighting evaluation are reported.

This is the synthetic stand-in for the plan's "one original-paper synthetic
scene" step.  The target mask comes from the ground-truth geometry here; in
the real task it would come from segmentation.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round5_image_env.py
"""
from __future__ import annotations

import json
import math
import os
import time

import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.emitter import GSEmitter
from gs_env.shading import camera_rays, shade_diffuse
from experiments.round4_sdf_recovery import soft_sphere

DTYPE = torch.float64
GT_Z0, GT_R = 0.15, 0.22
GT_ALBEDO = torch.tensor([0.7, 0.65, 0.6], dtype=DTYPE)
SAMPLES = 24
RES = 12
CFG = QueryConfig(max_depth=48, support="sigma3")


# ------------------------------------------------------------------- scene
def fibonacci_sphere(n):
    i = torch.arange(n, dtype=DTYPE)
    phi = torch.acos(1.0 - 2.0 * (i + 0.5) / n)
    theta = torch.pi * (1.0 + 5.0 ** 0.5) * i
    return torch.stack([torch.sin(phi) * torch.cos(theta),
                        torch.sin(phi) * torch.sin(theta),
                        torch.cos(phi)], dim=-1)


def shell_env(n=120, radius=2.5, bright_cos=0.85, L_bright=1.0, L_dim=0.02,
              bright_dir=(1.0, 0.0, 0.0)):
    dirs = fibonacci_sphere(n)
    centers = dirs * radius
    scales = torch.full((n, 3), 0.18, dtype=DTYPE)
    quats = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=DTYPE).expand(n, 4).contiguous()
    opacities = torch.full((n,), 0.95, dtype=DTYPE)
    sh = torch.zeros(n, 1, 3, dtype=DTYPE)
    dc_bright = (L_bright - 0.5) / 0.28209479177387814
    dc_dim = (L_dim - 0.5) / 0.28209479177387814
    bd = torch.tensor(bright_dir, dtype=DTYPE)
    bd = bd / bd.norm()
    sh[:, 0, :] = torch.where(((dirs @ bd) > bright_cos)[:, None],
                              torch.tensor(dc_bright, dtype=DTYPE),
                              torch.tensor(dc_dim, dtype=DTYPE))
    return GaussianEnv(centers, scales, quats, opacities, sh)


def perturb_env(env, seed=0):
    g = torch.Generator().manual_seed(seed)
    return GaussianEnv(
        centers=env.centers + torch.randn(env.centers.shape, generator=g, dtype=DTYPE) * 0.15,
        scales=env.scales * (0.8 + 0.4 * torch.rand(env.scales.shape, generator=g, dtype=DTYPE)),
        quats=env.quats,
        opacities=torch.clamp(env.opacities * 0.8, 1e-3, 1 - 1e-3),
        sh=env.sh * 0.6,
    )


def cam(az_deg, dist=1.0, z=0.35):
    a = math.radians(az_deg)
    return dict(origin=(dist * math.cos(a), dist * math.sin(a), z),
                look_at=(0.0, 0.0, 0.10), up=(0.0, 0.0, 1.0),
                width=RES, height=RES, fov_deg=40.0)


TRAIN_VIEWS = [cam(a) for a in (30, 75, 120, 165, 210, 255, 300, 345)]
TEST_VIEWS = [cam(52), cam(232)]


def make_emitter(env):
    return GSEmitter(env, region=None, exclusion="none", cfg=CFG)


def render_scene(env, z0, r, albedo, views, ss=2, seed=0):
    emitter = make_emitter(env)
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE), z0])
    imgs, masks = [], []
    for i, c in enumerate(views):
        cs = dict(c); cs["width"] *= ss; cs["height"] *= ss
        o, d, _ = camera_rays(dtype=DTYPE, **cs)
        p, n, cov = soft_sphere(o, d, center, r, width=0.03)
        shade = shade_diffuse(emitter, p, n, albedo, n_samples=SAMPLES, seed=seed + i)
        img = cov[:, None] * shade
        if ss > 1:
            w, h = c["width"], c["height"]
            img = img.reshape(w, ss, h, ss, 3).mean(dim=(1, 3)).reshape(-1, 3)
            cov = cov.reshape(w, ss, h, ss).mean(dim=(1, 3)).reshape(-1)
        imgs.append(img); masks.append(cov)
    return imgs, masks


# --------------------------------------------------------------- env fitting
def background_rays(views, z0, r):
    z0 = torch.as_tensor(z0, dtype=DTYPE)
    r = torch.as_tensor(r, dtype=DTYPE)
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE), z0])
    os_, ds_ = [], []
    for c in views:
        o, d, _ = camera_rays(dtype=DTYPE, **c)
        _p, _n, cov = soft_sphere(o, d, center, r, width=0.03)
        bg = cov < 0.01
        os_.append(o[bg]); ds_.append(d[bg])
    return torch.cat(os_), torch.cat(ds_)


def fit_environment(true_env, init, views, iters=250, lr=5e-3):
    o, d = background_rays(views, GT_Z0, GT_R)
    with torch.no_grad():
        target = query(true_env, o, d, cfg=CFG)

    centers = init.centers.clone().requires_grad_(True)
    log_scales = torch.log(init.scales).clone().requires_grad_(True)
    opacity_logit = torch.logit(init.opacities).clone().requires_grad_(True)
    sh = init.sh.clone().requires_grad_(True)
    opt = torch.optim.Adam([centers, log_scales, opacity_logit, sh], lr=lr)
    hist = []
    t0 = time.time()
    for it in range(iters):
        env = GaussianEnv(centers, torch.exp(log_scales), init.quats,
                          torch.sigmoid(opacity_logit), sh)
        loss = torch.nn.functional.mse_loss(query(env, o, d, cfg=CFG), target)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 25 == 0:
            hist.append(float(loss))
    env = GaussianEnv(centers.detach(), torch.exp(log_scales.detach()), init.quats,
                      torch.sigmoid(opacity_logit.detach()), sh.detach())
    return env, hist, time.time() - t0


def bg_error(env, true_env, views):
    o, d = background_rays(views, GT_Z0, GT_R)
    with torch.no_grad():
        a = query(env, o, d, cfg=CFG)
        b = query(true_env, o, d, cfg=CFG)
    return float((a - b).abs().mean() / b.abs().mean().clamp(min=1e-6))


# ------------------------------------------------------------ target recovery
def recover_target(env, targets, iters=60, lr=0.2):
    z0 = torch.tensor(0.05, dtype=DTYPE, requires_grad=True)
    log_r = torch.tensor(math.log(0.16), dtype=DTYPE, requires_grad=True)
    albedo_raw = torch.logit(GT_ALBEDO * 0.6).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([z0, log_r, albedo_raw], lr=lr, max_iter=1,
                            history_size=20, line_search_fn="strong_wolfe")
    state = {"loss": float("nan")}
    t0 = time.time()

    for _ in range(iters):
        def closure():
            opt.zero_grad()
            imgs, _ = render_scene(env, z0, torch.exp(log_r),
                                   torch.sigmoid(albedo_raw), TRAIN_VIEWS)
            loss = sum(((im - ref) ** 2).mean() for im, ref in zip(imgs, targets))
            loss.backward()
            state["loss"] = float(loss)
            return loss
        opt.step(closure)
    return (float(z0), float(torch.exp(log_r)), torch.sigmoid(albedo_raw).detach(),
            state["loss"], time.time() - t0)


def evaluate(env, z0, r, albedo):
    with torch.no_grad():
        gt_imgs, _ = render_scene(shell_env(), torch.tensor(GT_Z0, dtype=DTYPE),
                                  torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO, TEST_VIEWS)
        rec_imgs, _ = render_scene(env, torch.tensor(z0, dtype=DTYPE),
                                   torch.tensor(r, dtype=DTYPE), albedo, TEST_VIEWS)
    return float(sum(((a - b) ** 2).mean() for a, b in zip(rec_imgs, gt_imgs)))


def illumination_error(env):
    """Render the target at the true geometry/albedo with the fitted env."""
    with torch.no_grad():
        a, ma = render_scene(env, torch.tensor(GT_Z0, dtype=DTYPE),
                             torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO, TRAIN_VIEWS)
        b, _ = render_scene(shell_env(), torch.tensor(GT_Z0, dtype=DTYPE),
                            torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO, TRAIN_VIEWS)
    num = sum((((x - y) ** 2) * (m > 0.5)[:, None]).sum() for x, y, m in zip(a, b, ma))
    den = sum((y ** 2 * (m > 0.5)[:, None]).sum() for y, m in zip(b, ma))
    return float(num / den.clamp(min=1e-12))


def relight_error(z0, r, albedo):
    """Render the recovered target under a *different* environment."""
    relight_env = shell_env(bright_dir=(0.0, 1.0, 0.0))
    with torch.no_grad():
        a, _ = render_scene(relight_env, torch.tensor(z0, dtype=DTYPE),
                            torch.tensor(r, dtype=DTYPE), albedo, TEST_VIEWS)
        b, _ = render_scene(relight_env, torch.tensor(GT_Z0, dtype=DTYPE),
                            torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO, TEST_VIEWS)
    return float(sum(((x - y) ** 2).mean() for x, y in zip(a, b)))


def main():
    true_env = shell_env()
    with torch.no_grad():
        targets, _ = render_scene(true_env, torch.tensor(GT_Z0, dtype=DTYPE),
                                  torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO,
                                  TRAIN_VIEWS)
    init = perturb_env(true_env, seed=0)
    print("=" * 72)
    print("Environment pre-fit from background pixels of the training views")
    fitted, hist, fit_time = fit_environment(true_env, init, TRAIN_VIEWS)
    print(f"  loss {hist[0]:.3e} -> {hist[-1]:.3e}  ({fit_time:.0f}s)")
    print(f"  background relative error (train): {bg_error(fitted, true_env, TRAIN_VIEWS):.3e}")
    print(f"  background relative error (test):  {bg_error(fitted, true_env, TEST_VIEWS):.3e}")
    print(f"  target illumination error at true geometry: {illumination_error(fitted):.3e}")

    out = {"fit": {"loss": hist, "time_s": fit_time,
                   "bg_train": bg_error(fitted, true_env, TRAIN_VIEWS),
                   "bg_test": bg_error(fitted, true_env, TEST_VIEWS),
                   "illumination": illumination_error(fitted)},
           "recovery": {}}

    print("=" * 72)
    print("Target recovery with the environment fixed")
    for name, env in (("oracle", true_env), ("image_fit", fitted)):
        z0, r, albedo, loss, t = recover_target(env, targets)
        he = evaluate(env, z0, r, albedo)
        rl = relight_error(z0, r, albedo)
        print(f"  {name:10s} z0={z0:.4f} r={r:.4f} albedo={[round(float(x),3) for x in albedo]} "
              f"top_err={abs(z0+r-0.37):.2e} bottom_err={abs(z0-r+0.07):.2e} "
              f"heldout={he:.2e} relight={rl:.2e} ({t:.0f}s)")
        out["recovery"][name] = {
            "z0": z0, "r": r, "albedo": [float(x) for x in albedo],
            "z0_err": abs(z0 - GT_Z0), "r_err": abs(r - GT_R),
            "top_err": abs(z0 + r - (GT_Z0 + GT_R)),
            "bottom_err": abs(z0 - r - (GT_Z0 - GT_R)),
            "loss": loss, "heldout": he, "relight": rl, "time_s": t,
        }

    os.makedirs("results", exist_ok=True)
    with open("results/round5_image_env.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round5_image_env.json")


if __name__ == "__main__":
    main()
