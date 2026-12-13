"""Compare the Teapot NeRF emitter light with our GS shell on the same directions.

Loads the baseline scene twice through the pipeline's own emitter: once with
the optimized NeRF emitter and once with gs_env_checkpoint set to our shell,
evaluates both at the scene centre for a set of world directions, and reports
the ratio, correlation and the angular error of the radiometric centroid.

Usage: python experiments/compare_teapot_lights.py
"""
import json
import os
import sys

import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
GS_PT = r"D:/projPaperNew/results/teapot_env_gs.pt"
N = 4096


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


def eval_env(config_path, use_gs):
    from pathlib import Path
    import yaml
    import mitsuba as mi
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(config_path, encoding="utf-8"), Loader=yaml.Loader)
    if use_gs:
        cfg.pipeline.gs_env_checkpoint = Path(GS_PT)
    else:
        cfg.pipeline.gs_env_checkpoint = None
    cfg.vis = "none"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    env = pipeline.sdf_scene.environment()
    d = fib(N)
    sie = mi.SurfaceInteraction3f()
    sie.p = mi.Point3f(*[np.full(N, 0.5, np.float32) for _ in range(3)])
    sie.wi = mi.Vector3f(*[(-d[:, k]).astype(np.float32) for k in range(3)])
    if hasattr(env, "set_guiding_weight"):
        env.set_guiding_weight(mi.Float(np.ones(N, np.float32)))
    import torch
    with torch.no_grad():
        L = np.asarray(env.eval(sie)).reshape(-1, 3).astype(np.float64)
    del pipeline
    return L


def centroid(L, d):
    w = L.mean(-1)
    c = (d * w[:, None]).sum(0)
    return c / max(np.linalg.norm(c), 1e-12)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    d = fib(N)
    Ln = eval_env(CFG, False)
    Lg = eval_env(CFG, True)
    ratio = Lg.sum(0) / np.maximum(Ln.sum(0), 1e-12)
    print("total radiance ratio GS/NeRF", np.round(ratio, 3))
    print("mean radiance NeRF", np.round(Ln.mean(0), 3), "GS", np.round(Lg.mean(0), 3))
    print("corr per channel", np.round([np.corrcoef(Ln[:, k], Lg[:, k])[0, 1] for k in range(3)], 4))
    # relative L1 over the whole sphere and over the bright half
    for name, m in (("all", np.ones(N, bool)), ("bright NeRF top10%", Ln.mean(-1) >= np.percentile(Ln.mean(-1), 90))):
        den = np.abs(Ln[m]).sum() + 1e-12
        print(f"relL1 {name}: {np.abs(Lg[m]-Ln[m]).sum()/den:.3f}")
    cN, cG = centroid(Ln, d), centroid(Lg, d)
    ang = np.degrees(np.arccos(np.clip(cN @ cG, -1, 1)))
    print("centroid angular separation %.2f deg" % ang)
    json.dump({"ratio": ratio.tolist(), "angle_deg": float(ang),
               "corr": [float(np.corrcoef(Ln[:, k], Lg[:, k])[0, 1]) for k in range(3)]},
              open(r"D:/projPaperNew/results/teapot_light_compare.json", "w"), indent=2)


if __name__ == "__main__":
    main()
