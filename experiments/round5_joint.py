"""Round 5 main comparison: fixed image-fitted environment vs joint update.

Both groups start from the same environment initialisation and see the same
full images (target + background radiance).  Only the update rule differs:

  A  environment pre-fitted from background rays, then frozen;
     target (z0, r, albedo) recovered
  B  environment radiance (opacity + SH, geometry frozen) and target
     (z0, r, albedo) updated jointly with background supervision retained

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round5_joint.py
"""
from __future__ import annotations

import json
import math
import os
import time

import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.shading import camera_rays, shade_diffuse
from experiments.round5_image_env import (GT_ALBEDO, GT_R, GT_Z0, RES,
                                          TEST_VIEWS, TRAIN_VIEWS,
                                          fit_environment, make_emitter,
                                          perturb_env, shell_env, soft_sphere,
                                          DTYPE)

CFG = QueryConfig(max_depth=48, support="sigma3")
SAMPLES = 24
SS = 2


def render_full(env, z0, r, albedo, views, ss=SS, seed=0):
    """Target shading over the environment background."""
    emitter = make_emitter(env)
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE),
                          torch.as_tensor(z0, dtype=DTYPE)])
    r = torch.as_tensor(r, dtype=DTYPE)
    imgs, covs = [], []
    for i, c in enumerate(views):
        cs = dict(c); cs["width"] *= ss; cs["height"] *= ss
        o, d, _ = camera_rays(dtype=DTYPE, **cs)
        p, n, cov = soft_sphere(o, d, center, r, width=0.03)
        shade = shade_diffuse(emitter, p, n, albedo, n_samples=SAMPLES, seed=seed + i)
        bg = query(env, o, d, cfg=CFG)
        img = cov[:, None] * shade + (1.0 - cov[:, None]) * bg
        w, h = c["width"], c["height"]
        img = img.reshape(w, ss, h, ss, 3).mean(dim=(1, 3)).reshape(-1, 3)
        cov = cov.reshape(w, ss, h, ss).mean(dim=(1, 3)).reshape(-1)
        imgs.append(img); covs.append(cov)
    return imgs, covs


def target_error(env, z0, r, albedo, views=TEST_VIEWS):
    with torch.no_grad():
        a, ca = render_full(env, z0, r, albedo, views)
        b, _ = render_full(shell_env(), torch.tensor(GT_Z0, dtype=DTYPE),
                           torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO, views)
    num = sum((((x - y) ** 2) * (m > 0.5)[:, None]).sum()
              for x, y, m in zip(a, b, ca))
    den = sum(((y ** 2) * (m > 0.5)[:, None]).sum() for y, m in zip(b, ca))
    return float(num / den.clamp(min=1e-12))


def relight_error(z0, r, albedo):
    relit = shell_env(bright_dir=(0.0, 1.0, 0.0))
    with torch.no_grad():
        a, ca = render_full(relit, z0, r, albedo, TEST_VIEWS)
        b, _ = render_full(relit, torch.tensor(GT_Z0, dtype=DTYPE),
                           torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO, TEST_VIEWS)
    num = sum((((x - y) ** 2) * (m > 0.5)[:, None]).sum()
              for x, y, m in zip(a, b, ca))
    den = sum(((y ** 2) * (m > 0.5)[:, None]).sum() for y, m in zip(b, ca))
    return float(num / den.clamp(min=1e-12))


def recover(env, targets, joint=False, init=None, iters=40, lr=0.2,
            prior_weight=0.0):
    z0 = torch.tensor(0.05, dtype=DTYPE, requires_grad=True)
    log_r = torch.tensor(math.log(0.16), dtype=DTYPE, requires_grad=True)
    albedo_raw = torch.logit(GT_ALBEDO * 0.6).clone().requires_grad_(True)
    params = [z0, log_r, albedo_raw]

    opacity_logit = sh = None
    if joint:
        opacity_logit = torch.logit(init.opacities).clone().requires_grad_(True)
        sh = init.sh.clone().requires_grad_(True)
        params += [opacity_logit, sh]

    opt = torch.optim.LBFGS(params, lr=lr, max_iter=1, history_size=20,
                            line_search_fn="strong_wolfe")
    state = {"loss": float("nan")}
    t0 = time.time()
    for _ in range(iters):
        def closure():
            opt.zero_grad()
            if joint:
                e = GaussianEnv(init.centers, init.scales, init.quats,
                                torch.sigmoid(opacity_logit), sh)
            else:
                e = env
            imgs, _ = render_full(e, z0, torch.exp(log_r), torch.sigmoid(albedo_raw),
                                  TRAIN_VIEWS)
            loss = sum(((im - ref) ** 2).mean() for im, ref in zip(imgs, targets))
            loss.backward()
            state["loss"] = float(loss)
            return loss
        opt.step(closure)
    out_env = (GaussianEnv(init.centers, init.scales, init.quats,
                           torch.sigmoid(opacity_logit.detach()), sh.detach())
               if joint else env)
    return (float(z0), float(torch.exp(log_r)),
            torch.sigmoid(albedo_raw).detach(), out_env,
            state["loss"], time.time() - t0)


def main():
    true_env = shell_env()
    with torch.no_grad():
        targets, _ = render_full(true_env, torch.tensor(GT_Z0, dtype=DTYPE),
                                 torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO,
                                 TRAIN_VIEWS)
    init = perturb_env(true_env, seed=0)

    print("=" * 72)
    print("A: environment pre-fitted from background rays, then frozen")
    fitted, hist, fit_time = fit_environment(true_env, init, TRAIN_VIEWS)
    print(f"  fit {hist[0]:.2e} -> {hist[-1]:.2e} ({fit_time:.0f}s)")
    zA, rA, aA, eA, lA, tA = recover(fitted, targets, joint=False)
    print(f"  z0={zA:.4f} r={rA:.4f} albedo={[round(float(x),3) for x in aA]} "
          f"ratio={[round(float(x/y),3) for x,y in zip(aA, GT_ALBEDO)]} "
          f"illum={target_error(fitted, zA, rA, aA):.3e} "
          f"relight={relight_error(zA, rA, aA):.3e} ({tA:.0f}s)")

    print("=" * 72)
    print("B: joint environment radiance + target, background supervision kept")
    zB, rB, aB, eB, lB, tB = recover(None, targets, joint=True, init=init)
    print(f"  z0={zB:.4f} r={rB:.4f} albedo={[round(float(x),3) for x in aB]} "
          f"ratio={[round(float(x/y),3) for x,y in zip(aB, GT_ALBEDO)]} "
          f"illum={target_error(eB, zB, rB, aB):.3e} "
          f"relight={relight_error(zB, rB, aB):.3e} ({tB:.0f}s)")

    out = {
        "gt": {"z0": GT_Z0, "r": GT_R, "albedo": GT_ALBEDO.tolist()},
        "A_fixed": {"z0": zA, "r": rA, "albedo": aA.tolist(),
                    "albedo_ratio": [float(x / y) for x, y in zip(aA, GT_ALBEDO)],
                    "top_err": abs(zA + rA - (GT_Z0 + GT_R)),
                    "bottom_err": abs(zA - rA - (GT_Z0 - GT_R)),
                    "illumination": target_error(fitted, zA, rA, aA),
                    "relight": relight_error(zA, rA, aA), "time_s": tA},
        "B_joint": {"z0": zB, "r": rB, "albedo": aB.tolist(),
                    "albedo_ratio": [float(x / y) for x, y in zip(aB, GT_ALBEDO)],
                    "top_err": abs(zB + rB - (GT_Z0 + GT_R)),
                    "bottom_err": abs(zB - rB - (GT_Z0 - GT_R)),
                    "illumination": target_error(eB, zB, rB, aB),
                    "relight": relight_error(zB, rB, aB), "time_s": tB},
    }
    os.makedirs("results", exist_ok=True)
    with open("results/round5_joint.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round5_joint.json")


if __name__ == "__main__":
    main()
