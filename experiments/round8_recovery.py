"""Round 8 follow-up: full sphere recovery with the radiance-resolved env.

The environment keeps the image-init geometry (288 Gaussians) but its radiance
is re-solved on the background rays with a ridge-regularised, dim-prior least
squares.  Candidate selection put its shape-loss minimum at the true
(0.150, 0.220); this runs the long recovery to confirm.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round8_recovery.py
"""
from __future__ import annotations

import json
import os

import torch

from experiments.round5_image_env import (GT_ALBEDO, GT_R, GT_Z0, DTYPE,
                                          TRAIN_VIEWS, shell_env)
from experiments.round5_joint import recover, render_full, relight_error, target_error
from experiments.round6_coverage import make_views
from experiments.round7_image_init import image_init
from experiments.round8_radiance_and_select import resolve_radiance


def main():
    true_env = shell_env()
    with torch.no_grad():
        targets, _ = render_full(true_env, torch.tensor(GT_Z0, dtype=DTYPE),
                                 torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO,
                                 TRAIN_VIEWS)

    img_env, meta = image_init(true_env, make_views(8, 24))
    env, n_obs = resolve_radiance(img_env, make_views(8, 24))
    print(f"radiance-resolved: {n_obs}/{len(env)} observed")

    z0, r, albedo, env_out, loss, t = recover(env, targets, joint=False, iters=40)
    ratio = [float(x / y) for x, y in zip(albedo, GT_ALBEDO)]
    print(f"z0={z0:.4f} r={r:.4f} albedo={[round(float(x),3) for x in albedo]} "
          f"ratio={[round(x,3) for x in ratio]}")
    print(f"Hausdorff={abs(z0-GT_Z0)+abs(r-GT_R):.4f} "
          f"illum_mse={target_error(env, z0, r, albedo):.4e} "
          f"illum_norm={target_error(env, z0, r, albedo)**0.5:.4f} "
          f"relight_norm={relight_error(z0, r, albedo)**0.5:.4f} ({t:.0f}s)")

    out = {
        "n_observed": n_obs,
        "recovery": {
            "z0": z0, "r": r, "albedo": [float(x) for x in albedo],
            "albedo_ratio": ratio,
            "hausdorff": abs(z0 - GT_Z0) + abs(r - GT_R),
            "illum_mse": target_error(env, z0, r, albedo),
            "illum_norm": target_error(env, z0, r, albedo) ** 0.5,
            "relight_mse": relight_error(z0, r, albedo),
            "relight_norm": relight_error(z0, r, albedo) ** 0.5,
            "time_s": t,
        },
        "reference": {
            "oracle": {"albedo_ratio": 0.998, "hausdorff": 6e-5,
                       "illum_norm": 0.0, "relight_norm": 0.0},
            "baseline": {"albedo_ratio": 0.600, "hausdorff": 0.0287,
                         "illum_mse": 0.187, "illum_norm": 0.432,
                         "relight_mse": 0.086, "relight_norm": 0.293},
            "image_init": {"albedo_ratio": 0.602, "hausdorff": 0.0725,
                           "illum_mse": 0.574, "illum_norm": 0.758,
                           "relight_mse": 1.350, "relight_norm": 1.162},
        },
    }
    os.makedirs("results", exist_ok=True)
    torch.save({"centers": env.centers, "scales": env.scales, "quats": env.quats,
                "opacities": env.opacities, "sh": env.sh},
               "results/round8_radiance_resolved.pt")
    with open("results/round8_recovery.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round8_recovery.json")


if __name__ == "__main__":
    main()
