"""Round 3 follow-up: fine scan of the height loss around 0.15.

The coarse scan put every group's minimum on the same grid point, so "the
global optimum stays at 0.15" and "the optimiser cannot reach it" were both
under-determined.  This script rescans 0.140-0.155 with step 0.00025 using

* the optimiser's *own* reference image, sampling, seed and loss normalisation
  (cosine MC, N=32, seed=0, MSE),
* the same loss's AD derivative and central difference,
* a deterministic quadrature curve for an independent view.

It also checks whether the freely fitted environments stay inside the
quadrature window.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round3_fine_scan.py
"""
from __future__ import annotations

import json
import os

import torch

from experiments.round3_learned_env import (GT_ALBEDO, GT_H, N_SAMPLES,
                                            Q_REF, learn_environment, make_rays,
                                            perturb, render_plane,
                                            render_plane_exact)
from experiments.round2_recovery import environment, make_emitter
from experiments.p3_nearfield import emitter_samples
from gs_env import GaussianEnv

DTYPE = torch.float64
Q_SCAN = emitter_samples(-0.45, 0.45, -0.45, 0.45, 1.0, 32)


def loss_mc_grad(env, ref_img, h):
    """Optimiser loss and its AD derivative at ``h`` (same estimator/seed)."""
    hh = torch.tensor(float(h), dtype=DTYPE, requires_grad=True)
    img, _ = render_plane(make_emitter(env), hh, GT_ALBEDO,
                          n_samples=N_SAMPLES, seed=0)
    loss = ((img - ref_img) ** 2).mean()
    (g,) = torch.autograd.grad(loss, hh)
    return float(loss), float(g), img.detach()


def loss_mc(env, ref_img, h):
    with torch.no_grad():
        img, _ = render_plane(make_emitter(env), h, GT_ALBEDO,
                              n_samples=N_SAMPLES, seed=0)
        return float(((img - ref_img) ** 2).mean())


def parabolic_vertex(hs, ls):
    i = int(torch.tensor(ls).argmin())
    if i == 0 or i == len(hs) - 1:
        return float(hs[i]), i
    d = float(hs[1] - hs[0])
    l0, l1, l2 = ls[i - 1], ls[i], ls[i + 1]
    denom = l0 - 2 * l1 + l2
    if abs(denom) < 1e-30:
        return float(hs[i]), i
    return float(hs[i] + 0.5 * d * (l0 - l2) / denom), i


def window_check(env):
    reach = 3.775277 * env.scales.max(dim=-1).values
    return {
        "max_x": float((env.centers[:, 0].abs() + reach).max()),
        "max_y": float((env.centers[:, 1].abs() + reach).max()),
    }


def main():
    gt = environment()
    init = perturb(gt, seed=0)
    ref_img, _ = render_plane(make_emitter(gt), GT_H, GT_ALBEDO,
                              n_samples=N_SAMPLES, seed=0)
    ref_quad = render_plane_exact(gt, GT_H, q=Q_REF)

    rays_b = make_rays([-0.4, -0.2, 0.0], n_dir=134)
    rays_d = make_rays([-0.4, -0.2, 0.0, 0.2, 0.4], n_dir=80)
    groups = {
        "A": gt,
        "B": learn_environment(gt, init, rays_b, freeze_geometry=False),
        "C": learn_environment(gt, init, rays_b, freeze_geometry=True),
        "D": learn_environment(gt, init, rays_d, freeze_geometry=False),
    }

    hs = torch.linspace(0.140, 0.155, 61, dtype=DTYPE)
    eps = 5e-4
    out = {"gt_h": GT_H, "hs": [float(x) for x in hs], "groups": {}}

    for name, env in groups.items():
        print("=" * 72)
        print(f"Group {name}")
        wc = window_check(env)
        print(f"  support extent x={wc['max_x']:.3f} y={wc['max_y']:.3f} "
              f"(quadrature window 0.45)")

        mc, mc_grad, quad, fd = [], [], [], []
        for h in hs:
            l, g, _img = loss_mc_grad(env, ref_img, float(h))
            mc.append(l)
            mc_grad.append(g)
            quad.append(float(((render_plane_exact(env, float(h), q=Q_SCAN)
                                - ref_quad) ** 2).mean()))
            fd.append((loss_mc(env, ref_img, float(h) + eps)
                       - loss_mc(env, ref_img, float(h) - eps)) / (2 * eps))

        mc_v, mc_i = parabolic_vertex(hs, mc)
        quad_v, quad_i = parabolic_vertex(hs, quad)
        print(f"  MC  argmin h={float(hs[mc_i]):.5f}  vertex={mc_v:.5f}  "
              f"AD dL/dh={mc_grad[mc_i]:+.3e}  FD={fd[mc_i]:+.3e}")
        print(f"  quad argmin h={float(hs[quad_i]):.5f}  vertex={quad_v:.5f}")
        print(f"  MC loss at 0.144/0.150: {loss_mc(env, ref_img, 0.144):.6e} / "
              f"{loss_mc(env, ref_img, 0.150):.6e}")

        out["groups"][name] = {
            "window": wc,
            "mc_loss": mc,
            "mc_grad": mc_grad,
            "quad_loss": quad,
            "fd_loss": fd,
            "mc_argmin": float(hs[mc_i]),
            "mc_vertex": mc_v,
            "quad_argmin": float(hs[quad_i]),
            "quad_vertex": quad_v,
            "ad_at_argmin": mc_grad[mc_i],
            "fd_at_argmin": fd[mc_i],
        }

    os.makedirs("results", exist_ok=True)
    with open("results/round3_fine_scan.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round3_fine_scan.json")


if __name__ == "__main__":
    main()
