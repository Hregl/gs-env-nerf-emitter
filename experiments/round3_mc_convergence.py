"""Does the cosine-MC loss minimum move towards 0.15 as samples increase?

For groups B (free geometry) and C (frozen geometry), rescan the fine height
grid with the *same* estimator at several sample counts.  The observation is
re-rendered at the same count and seed, so the comparison is internally
consistent.  If B's minimum moves from ~0.144 to ~0.150 as N grows, the
recovery bias is finite-sample, not a failure of the environment model.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round3_mc_convergence.py
"""
from __future__ import annotations

import json
import os

import torch

from experiments.round3_learned_env import (GT_ALBEDO, GT_H, learn_environment,
                                            make_rays, perturb, render_plane)
from experiments.round2_recovery import environment, make_emitter

DTYPE = torch.float64
COUNTS = (32, 128, 512)


def vertex(hs, ls):
    i = int(torch.tensor(ls).argmin())
    if i == 0 or i == len(hs) - 1:
        return float(hs[i]), float(hs[i])
    d = float(hs[1] - hs[0])
    l0, l1, l2 = ls[i - 1], ls[i], ls[i + 1]
    den = l0 - 2 * l1 + l2
    v = float(hs[i]) if abs(den) < 1e-30 else float(hs[i] + 0.5 * d * (l0 - l2) / den)
    return v, float(hs[i])


def main():
    gt = environment()
    init = perturb(gt, seed=0)
    rays_b = make_rays([-0.4, -0.2, 0.0], n_dir=134)
    groups = {
        "B": learn_environment(gt, init, rays_b, freeze_geometry=False),
        "C": learn_environment(gt, init, rays_b, freeze_geometry=True),
    }
    hs = torch.linspace(0.140, 0.155, 61, dtype=DTYPE)
    out = {}

    for name, env in groups.items():
        out[name] = {}
        for n in COUNTS:
            with torch.no_grad():
                target, _ = render_plane(make_emitter(gt), GT_H, GT_ALBEDO,
                                         n_samples=n, seed=0)
            curve = []
            for h in hs:
                with torch.no_grad():
                    img, _ = render_plane(make_emitter(env), float(h), GT_ALBEDO,
                                          n_samples=n, seed=0)
                    curve.append(float(((img - target) ** 2).mean()))
            v, a = vertex(hs, curve)
            out[name][str(n)] = {"vertex": v, "argmin": a, "curve": curve}
            print(f"{name} N={n:4d}: vertex {v:.5f}  grid argmin {a:.5f}  "
                  f"loss@0.144 {curve[16]:.3e}  loss@0.150 {curve[40]:.3e}")

    os.makedirs("results", exist_ok=True)
    with open("results/round3_mc_convergence.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round3_mc_convergence.json")


if __name__ == "__main__":
    main()
