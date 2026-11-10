"""Round 2 / item 4: minimal target recovery under a fixed GS environment.

The target is a plane at height ``h`` with albedo ``rho``.  A plane is chosen
deliberately: the silhouette is fixed and the normal is constant, so the image
can depend on ``h`` *only* through the incident radiance at the shading point.
That makes the gradient ablation clean.

Two experiments:

  A. fix geometry, recover albedo      (linear, should be exact)
  B. fix albedo,   recover height      (near-field illumination only)

For B we run the same optimiser twice: once with the query's ray gradient
enabled and once with ``detach_ray=True`` (which is what PTIR's
``dr.detach(ray)`` amounts to).  The second run has no image dependence on
``h`` at all, so it cannot recover the geometry.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round2_recovery.py
"""
from __future__ import annotations

import json
import os

import torch

from gs_env import GaussianEnv, QueryConfig
from gs_env.emitter import GSEmitter
from gs_env.shading import camera_rays, intersect_plane, shade_diffuse
from experiments.p3_nearfield import concat_envs, grid_layer

DTYPE = torch.float64
RES = 16
SAMPLES = 32


# ------------------------------------------------------------------- scene
def environment():
    light = [grid_layer(-0.2, 0.2, -0.2, 0.2, 1.0 + dz, 5, 5, 0.05, 0.9, 1.0)
             for dz in (-0.02, 0.0, 0.02)]
    return concat_envs(light)


CAM = dict(origin=(0.0, -1.2, 0.6), look_at=(0.0, 0.0, 0.15),
           up=(0.0, 0.0, 1.0), width=RES, height=RES, fov_deg=40.0)


def render_plane(emitter, height, albedo, cam=CAM, n_samples=SAMPLES, seed=0):
    o, d, _uv = camera_rays(dtype=DTYPE, **cam)
    _t, p, n, valid = intersect_plane(o, d, height)
    img = torch.zeros(o.shape[0], 3, dtype=DTYPE)
    img[valid] = shade_diffuse(emitter, p[valid], n[valid], albedo,
                               n_samples=n_samples, seed=seed)
    return img, valid


def make_emitter(env, detach_ray=False):
    return GSEmitter(env, region=None, exclusion="none",
                     cfg=QueryConfig(max_depth=32, support="sigma3",
                                     detach_ray=detach_ray))


# --------------------------------------------------------------- experiments
def recover_albedo(env, height, gt_albedo, init_albedo=(0.4, 0.3, 0.25),
                   iters=120, lr=0.05):
    emitter = make_emitter(env)
    with torch.no_grad():
        target, _ = render_plane(emitter, height, gt_albedo)

    albedo = torch.tensor(init_albedo, dtype=DTYPE, requires_grad=True)
    opt = torch.optim.Adam([albedo], lr=lr)
    hist = []
    for _ in range(iters):
        img, _ = render_plane(emitter, height, albedo)
        loss = torch.nn.functional.mse_loss(img, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
    return albedo.detach(), hist


def recover_height(env, target, albedo, init_height=0.0, detach_ray=False,
                   iters=120, lr=0.01):
    """Optimise the plane height against a fixed target image.

    The target is always rendered with the gradient-enabled model; only the
    *optimiser* may be detached.
    """
    emitter = make_emitter(env, detach_ray=detach_ray)
    h = torch.tensor(init_height, dtype=DTYPE, requires_grad=True)
    opt = torch.optim.Adam([h], lr=lr)
    hist, heights, grad0 = [], [], None
    for it in range(iters):
        img, _ = render_plane(emitter, h, albedo)
        loss = torch.nn.functional.mse_loss(img, target)
        opt.zero_grad()
        if loss.requires_grad:
            loss.backward()
            if it == 0:
                grad0 = float(h.grad)
            opt.step()
        else:
            # detach_ray: the image does not depend on h at all.
            if it == 0:
                grad0 = 0.0
        hist.append(float(loss))
        heights.append(float(h))
    return h.detach(), hist, heights, grad0


def unseen_view_error(env, recovered, truth, cam):
    """Mean |render(recovered) - render(truth)| on a camera not used to fit."""
    emitter = make_emitter(env)
    with torch.no_grad():
        a, _ = render_plane(emitter, recovered["height"], recovered["albedo"], cam=cam)
        b, _ = render_plane(emitter, truth["height"], truth["albedo"], cam=cam)
    return float((a - b).abs().mean())


def main():
    env = environment()
    gt_h = 0.15
    gt_albedo = torch.tensor([0.8, 0.6, 0.5], dtype=DTYPE)
    out = {}

    print("=" * 72)
    print("A. albedo recovery (height fixed at ground truth)")
    albedo, hist = recover_albedo(env, gt_h, gt_albedo)
    print(f"  gt      {gt_albedo.tolist()}")
    print(f"  init    [0.4, 0.3, 0.25]")
    print(f"  recovered {[round(float(x), 6) for x in albedo]}")
    print(f"  max abs error {float((albedo - gt_albedo).abs().max()):.3e}")
    print(f"  mse {hist[0]:.3e} -> {hist[-1]:.3e}")
    out["albedo"] = {"gt": gt_albedo.tolist(), "recovered": albedo.tolist(),
                     "mse": [hist[0], hist[-1]]}

    print("=" * 72)
    print("B. height recovery (albedo fixed at ground truth)")
    with torch.no_grad():
        target, _ = render_plane(make_emitter(env), gt_h, gt_albedo)
    recovered_h = None
    for detach in (False, True):
        h, hist, heights, g0 = recover_height(env, target, gt_albedo,
                                              detach_ray=detach)
        tag = "detach_ray=True (PTIR behaviour)" if detach else "gradients on"
        print(f"  {tag}")
        print(f"    init 0.0 -> {float(h):.6f}   |error| {abs(float(h) - gt_h):.3e}")
        print(f"    mse {hist[0]:.3e} -> {hist[-1]:.3e}   initial dMSE/dh = {g0}")
        if not detach:
            recovered_h = float(h)
        out["height_" + ("detached" if detach else "grad")] = {
            "gt": gt_h, "recovered": float(h), "abs_error": abs(float(h) - gt_h),
            "mse": [hist[0], hist[-1]], "grad0": g0,
            "trajectory": heights[::20],
        }

    print("=" * 72)
    print("C. unseen view error")
    cam2 = dict(origin=(0.8, -1.0, 0.7), look_at=(0.0, 0.0, 0.15),
                up=(0.0, 0.0, 1.0), width=RES, height=RES, fov_deg=40.0)
    err = unseen_view_error(
        env,
        {"height": torch.tensor(recovered_h, dtype=DTYPE),
         "albedo": torch.tensor(out["albedo"]["recovered"], dtype=DTYPE)},
        {"height": torch.tensor(gt_h, dtype=DTYPE), "albedo": gt_albedo},
        cam2)
    print(f"  mean |render(recovered) - render(gt)| on an unseen camera: {err:.3e}")
    out["unseen_view_mean_abs"] = err

    os.makedirs("results", exist_ok=True)
    with open("results/round2_recovery.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round2_recovery.json")


if __name__ == "__main__":
    main()
