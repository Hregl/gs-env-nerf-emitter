"""Round 7 follow-up: sphere recovery with the image-derived environment.

The environment is the image initialisation from `round7_image_init.py`
(pre-fitted from the 8x24 background pixels), fixed.  The target (z0, r,
albedo) is recovered from the 8x12 full training images and compared with the
perturbed-truth baseline (§2.12) and the oracle.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round7_recovery.py
"""
from __future__ import annotations

import json
import os

import torch

from experiments.round5_image_env import (GT_ALBEDO, GT_R, GT_Z0, DTYPE,
                                          TRAIN_VIEWS, fit_environment,
                                          shell_env)
from experiments.round5_joint import recover, render_full, relight_error, target_error
from experiments.round7_image_init import image_init
from experiments.round6_coverage import make_views


def main():
    true_env = shell_env()
    with torch.no_grad():
        targets, _ = render_full(true_env, torch.tensor(GT_Z0, dtype=DTYPE),
                                 torch.tensor(GT_R, dtype=DTYPE), GT_ALBEDO,
                                 TRAIN_VIEWS)

    img_env, meta = image_init(true_env, make_views(8, 24))
    fitted, hist, ft = fit_environment(true_env, img_env, make_views(8, 24), iters=250)
    print(f"image init pre-fit: {hist[0]:.2e} -> {hist[-1]:.2e} ({ft:.0f}s)")

    z0, r, albedo, env, loss, t = recover(fitted, targets, joint=False, iters=40)
    ratio = [float(x / y) for x, y in zip(albedo, GT_ALBEDO)]
    print(f"z0={z0:.4f} r={r:.4f} albedo={[round(float(x),3) for x in albedo]} "
          f"ratio={[round(x,3) for x in ratio]}")
    print(f"Hausdorff={abs(z0-GT_Z0)+abs(r-GT_R):.4f} "
          f"illum={target_error(fitted, z0, r, albedo):.3e} "
          f"relight={relight_error(z0, r, albedo):.3e} ({t:.0f}s)")

    out = {
        "image_init": meta,
        "recovery": {
            "z0": z0, "r": r, "albedo": [float(x) for x in albedo],
            "albedo_ratio": ratio,
            "hausdorff": abs(z0 - GT_Z0) + abs(r - GT_R),
            "illumination": target_error(fitted, z0, r, albedo),
            "relight": relight_error(z0, r, albedo),
            "time_s": t,
        },
        "baseline_fixed": {"albedo_ratio": 0.600, "hausdorff": 0.0287,
                           "illumination": 0.187, "relight": 0.086},
        "oracle": {"albedo_ratio": 0.998, "hausdorff": 6e-5,
                   "illumination": 1.1e-9, "relight": 1.1e-9},
    }
    os.makedirs("results", exist_ok=True)
    with open("results/round7_recovery.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round7_recovery.json")


if __name__ == "__main__":
    main()
