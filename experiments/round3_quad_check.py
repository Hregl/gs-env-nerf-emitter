"""Consistent quadrature re-check of the round-3 fine scan.

The first fine scan mixed quadrature resolutions (48x48 reference vs 32x32
per-height renders) and used a window that did not fully contain the learned
support (up to 0.456).  This script recomputes the quadrature curve with

* the same quadrature for the reference and for every height,
* a window [-0.6, 0.6]^2 that contains the learned support,
* a 48x48 spot check at the minimum,

and compares it with the saved cosine-MC curve.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round3_quad_check.py
"""
from __future__ import annotations

import json
import os

import torch

from experiments.round3_learned_env import (GT_ALBEDO, GT_H, learn_environment,
                                            make_rays, perturb,
                                            render_plane_exact)
from experiments.round2_recovery import environment
from experiments.p3_nearfield import emitter_samples

DTYPE = torch.float64
WINDOW = 0.6
Q32 = emitter_samples(-WINDOW, WINDOW, -WINDOW, WINDOW, 1.0, 32)
Q48 = emitter_samples(-WINDOW, WINDOW, -WINDOW, WINDOW, 1.0, 48)
AREA = (2 * WINDOW) ** 2


def vertex(hs, ls):
    i = int(torch.tensor(ls).argmin())
    if i == 0 or i == len(hs) - 1:
        return float(hs[i]), float(hs[i]), i
    d = float(hs[1] - hs[0])
    l0, l1, l2 = ls[i - 1], ls[i], ls[i + 1]
    den = l0 - 2 * l1 + l2
    v = float(hs[i]) if abs(den) < 1e-30 else float(hs[i] + 0.5 * d * (l0 - l2) / den)
    return v, float(hs[i]), i


def main():
    gt = environment()
    init = perturb(gt, seed=0)
    rays_b = make_rays([-0.4, -0.2, 0.0], n_dir=134)
    rays_d = make_rays([-0.4, -0.2, 0.0, 0.2, 0.4], n_dir=80)
    groups = {
        "A": gt,
        "B": learn_environment(gt, init, rays_b, freeze_geometry=False),
        "C": learn_environment(gt, init, rays_b, freeze_geometry=True),
        "D": learn_environment(gt, init, rays_d, freeze_geometry=False),
    }
    ref32 = render_plane_exact(gt, GT_H, q=Q32, area=AREA)
    ref48 = render_plane_exact(gt, GT_H, q=Q48, area=AREA)
    prev = json.load(open("results/round3_fine_scan.json", encoding="utf-8"))
    hs = torch.tensor(prev["hs"], dtype=DTYPE)

    out = {}
    for name, env in groups.items():
        curve = [float(((render_plane_exact(env, float(h), q=Q32, area=AREA)
                         - ref32) ** 2).mean()) for h in hs]
        v32, a32, _ = vertex(hs, curve)

        # 48x48 spot check at three heights around the 32x32 minimum.
        spot = {}
        for h in (0.144, 0.150, 0.156):
            spot[str(h)] = float(((render_plane_exact(env, h, q=Q48, area=AREA)
                                   - ref48) ** 2).mean())

        mc = prev["groups"][name]["mc_loss"]
        vmc, amc, _ = vertex(hs, mc)
        print(f"{name}: MC vertex {vmc:.5f} (grid {amc:.5f}) | "
              f"quad32 vertex {v32:.5f} (grid {a32:.5f}) | "
              f"quad48 spot " + " ".join(f"{k}:{v:.2e}" for k, v in spot.items()))
        out[name] = {"mc_vertex": vmc, "quad32_vertex": v32,
                     "quad32_argmin": a32, "quad48_spot": spot,
                     "quad32_curve": curve}

    os.makedirs("results", exist_ok=True)
    with open("results/round3_quad_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round3_quad_check.json")


if __name__ == "__main__":
    main()
