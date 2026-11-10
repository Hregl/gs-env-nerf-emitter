"""Round 2 / item 1: does a recovered environment generalise, and are its
*position gradients* right on rays it never saw?

The reduced P4 showed that fitting radiance on a small ray set is ambiguous.
The question that matters for target recovery is different: does the fitted
environment predict

    L_i(x, w)        and        dL_i/dx

on unseen positions and directions?

We split the probes by spatial position (x < 0 train, x > 0 test) and by
direction, fit on the training half only, and report:

* radiance relative error on train / test,
* position-gradient relative error on train / test,
* parameter drift (diagnostic only).

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round2_generalization.py
"""
from __future__ import annotations

import json
import os

import torch

from gs_env import GaussianEnv, QueryConfig, query
from experiments.p4_recover_env import ground_truth, perturb

DTYPE = torch.float64
CFG = QueryConfig(max_depth=32, support="sigma3")


def probes():
    """(origins, dirs, train_mask) with a spatial split."""
    xs = torch.linspace(-0.5, 0.5, 8, dtype=DTYPE)
    origins = torch.stack([xs, torch.zeros_like(xs), torch.zeros_like(xs)], dim=-1)

    theta = torch.linspace(0.0, 0.8, 10, dtype=DTYPE)
    phi = torch.linspace(0.0, 2 * torch.pi, 10, dtype=DTYPE)
    dirs = torch.stack([
        torch.sin(theta)[:, None] * torch.cos(phi)[None, :],
        torch.sin(theta)[:, None] * torch.sin(phi)[None, :],
        torch.cos(theta)[:, None].expand(10, 10)], dim=-1).reshape(-1, 3)
    dirs = torch.nn.functional.normalize(dirs, dim=-1)

    n_dir = dirs.shape[0]
    o = origins.repeat_interleave(n_dir, dim=0)
    d = dirs.repeat(origins.shape[0], 1)
    train = (o[:, 0] < 0.0)
    return o, d, train


def radiance(env, o, d):
    with torch.no_grad():
        return query(env, o, d, cfg=CFG)


def position_gradient(env, o, d):
    """d(sum_c L_c)/dx for each ray."""
    o_req = o.clone().requires_grad_(True)
    L = query(env, o_req, d, cfg=CFG).sum()
    (g,) = torch.autograd.grad(L, o_req)
    return g.detach()


def rel(a, b, floor=1e-6):
    return float((a - b).abs().mean() / b.abs().mean().clamp(min=floor))


def fit(gt, init, rays, iters=500, lr=2e-2):
    o, d = rays
    with torch.no_grad():
        target = query(gt, o, d, cfg=CFG)
    centers = init.centers.clone().requires_grad_(True)
    opacity_logit = torch.logit(init.opacities).requires_grad_(True)
    sh = init.sh.clone().requires_grad_(True)
    opt = torch.optim.Adam([centers, opacity_logit, sh], lr=lr)
    for _ in range(iters):
        env = GaussianEnv(centers, init.scales, init.quats,
                          torch.sigmoid(opacity_logit), sh)
        loss = torch.nn.functional.mse_loss(query(env, o, d, cfg=CFG), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return GaussianEnv(centers.detach(), init.scales, init.quats,
                       torch.sigmoid(opacity_logit.detach()), sh.detach())


def main():
    gt = ground_truth()
    o, d, train_mask = probes()
    test_mask = ~train_mask
    rays_train = (o[train_mask], d[train_mask])
    rays_test = (o[test_mask], d[test_mask])

    gt_grad_train = position_gradient(gt, *rays_train)
    gt_grad_test = position_gradient(gt, *rays_test)
    gt_L_train = radiance(gt, *rays_train)
    gt_L_test = radiance(gt, *rays_test)

    rows = []
    for seed in range(3):
        init = perturb(gt, seed=seed)
        fitted = fit(gt, init, rays_train)

        row = {
            "seed": seed,
            "train_radiance_rel": rel(radiance(fitted, *rays_train), gt_L_train),
            "test_radiance_rel": rel(radiance(fitted, *rays_test), gt_L_test),
            "train_grad_rel": rel(position_gradient(fitted, *rays_train), gt_grad_train),
            "test_grad_rel": rel(position_gradient(fitted, *rays_test), gt_grad_test),
            "init_centre_mae": float((init.centers - gt.centers).norm(dim=-1).mean()),
            "centre_mae": float((fitted.centers - gt.centers).norm(dim=-1).mean()),
        }
        rows.append(row)
        print(f"seed {seed}: train L {row['train_radiance_rel']:.3e}  "
              f"test L {row['test_radiance_rel']:.3e}  "
              f"train grad {row['train_grad_rel']:.3e}  "
              f"test grad {row['test_grad_rel']:.3e}  "
              f"centre MAE {row['init_centre_mae']:.3f} -> {row['centre_mae']:.3f}")

    summary = {
        key: {
            "mean": sum(r[key] for r in rows) / len(rows),
            "max": max(r[key] for r in rows),
        }
        for key in ("train_radiance_rel", "test_radiance_rel",
                    "train_grad_rel", "test_grad_rel",
                    "init_centre_mae", "centre_mae")
    }
    print()
    for key, v in summary.items():
        print(f"{key:22s} mean {v['mean']:.4e}  max {v['max']:.4e}")

    os.makedirs("results", exist_ok=True)
    with open("results/round2_generalization.json", "w", encoding="utf-8") as f:
        json.dump({"runs": rows, "summary": summary}, f, indent=2)
    print("\nwrote results/round2_generalization.json")


if __name__ == "__main__":
    main()
