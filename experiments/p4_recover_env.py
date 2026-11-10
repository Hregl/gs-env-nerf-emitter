"""Reduced P4: recover a Gaussian environment from radiance measurements.

This is *not* the full inverse problem (no SDF, no BSDF, no material).  It
isolates one question the plan asks for: given a known set of query rays and
their incident radiance, does `dL/dtheta` drive a Gaussian environment towards
the ground truth, and which parameters are identifiable?

Three variants are run from the same perturbed initialisation:

  A. SH coefficients only
  B. SH + opacity
  C. SH + opacity + centres

The point of C is to show the ambiguity: radiance along a fixed set of rays is
consistent with many centre configurations.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/p4_recover_env.py
"""
from __future__ import annotations

import json
import os

import torch

from gs_env import GaussianEnv, QueryConfig, query
from experiments.p3_nearfield import concat_envs, grid_layer

DTYPE = torch.float64
CFG = QueryConfig(max_depth=32, support="sigma3")


def ground_truth():
    light = [grid_layer(-0.3, 0.3, -0.3, 0.3, 1.0 + dz, 5, 5, 0.05, 0.9, 1.0)
             for dz in (-0.02, 0.0, 0.02)]
    # A few dark Gaussians off to the side make the problem less degenerate.
    fill = [grid_layer(0.8, 1.4, -0.6, 0.6, 0.4, 5, 7, 0.08, 0.8, 0.02)]
    return concat_envs(light + fill)


def probe_rays(n_pos=6, n_dir=16):
    xs = torch.linspace(-0.5, 0.5, n_pos, dtype=DTYPE)
    origins = torch.stack([
        xs, torch.zeros_like(xs), torch.zeros_like(xs)], dim=-1)

    theta = torch.linspace(0.0, 0.9, n_dir, dtype=DTYPE)
    phi = torch.linspace(0.0, 2 * torch.pi, n_dir, dtype=DTYPE, requires_grad=False)
    dirs = torch.stack([
        torch.sin(theta) * torch.cos(phi),
        torch.sin(theta) * torch.sin(phi),
        torch.cos(theta)], dim=-1)
    dirs = torch.nn.functional.normalize(dirs, dim=-1)

    o = origins.repeat_interleave(n_dir, dim=0)
    d = dirs.repeat(n_pos, 1)
    return o, d


def perturb(env, seed=0, centre_noise=0.02, opacity_factor=0.6, sh_factor=0.4):
    g = torch.Generator().manual_seed(seed)
    return GaussianEnv(
        centers=env.centers + torch.randn(env.centers.shape, generator=g,
                                          dtype=DTYPE) * centre_noise,
        scales=env.scales.clone(),
        quats=env.quats.clone(),
        opacities=torch.clamp(env.opacities * opacity_factor, 1e-3, 1 - 1e-3),
        sh=env.sh * sh_factor,
    )


def optimise(target, init, fields, rays, iters=400, lr=2e-2, seed=0):
    params = {}
    if "sh" in fields:
        params["sh"] = init.sh.clone().requires_grad_(True)
    if "opacity" in fields:
        params["opacity_logit"] = torch.logit(init.opacities).requires_grad_(True)
    if "centers" in fields:
        params["centers"] = init.centers.clone().requires_grad_(True)

    opt = torch.optim.Adam(params.values(), lr=lr)
    history = []
    for it in range(iters):
        env = GaussianEnv(
            centers=params.get("centers", init.centers),
            scales=init.scales,
            quats=init.quats,
            opacities=(torch.sigmoid(params["opacity_logit"])
                       if "opacity_logit" in params else init.opacities),
            sh=params.get("sh", init.sh),
        )
        pred = query(env, *rays, cfg=CFG)
        loss = torch.nn.functional.mse_loss(pred, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(loss))
    return env.detach() if hasattr(env, "detach") else env, history


def main():
    gt = ground_truth()
    rays = probe_rays()
    with torch.no_grad():
        target = query(gt, *rays, cfg=CFG)
    init = perturb(gt)

    results = {}
    print(f"measurements: {target.shape[0]} rays, mean radiance {target.mean():.5f}")
    print(f"initial MSE: {torch.nn.functional.mse_loss(query(init, *rays, cfg=CFG), target):.3e}")
    print()

    for name, fields in [
        ("sh_only", ("sh",)),
        ("sh_opacity", ("sh", "opacity")),
        ("sh_opacity_centers", ("sh", "opacity", "centers")),
    ]:
        env, hist = optimise(target, init, fields, rays)
        with torch.no_grad():
            pred = query(env, *rays, cfg=CFG)
            final = torch.nn.functional.mse_loss(pred, target).item()
            sh_err = (env.sh - gt.sh).abs().mean().item()
            op_err = (env.opacities - gt.opacities).abs().mean().item()
            c_err = (env.centers - gt.centers).norm(dim=-1).mean().item()
        results[name] = {
            "initial_mse": hist[0],
            "final_mse": final,
            "sh_mae": sh_err,
            "opacity_mae": op_err,
            "center_mae": c_err,
            "history": hist[::20],
        }
        print(f"{name:22s} mse {hist[0]:.3e} -> {final:.3e}   "
              f"sh_mae {sh_err:.4f}  opacity_mae {op_err:.4f}  "
              f"center_mae {c_err:.4f}")

    os.makedirs("results", exist_ok=True)
    with open("results/p4_recover_env.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nwrote results/p4_recover_env.json")


if __name__ == "__main__":
    main()
