"""Light comparison, split into separate processes (one scene load each).

  python compare_teapot_lights2.py nerf  results/teapot_L_nerf.npz
  python compare_teapot_lights2.py gs    results/teapot_L_gs.npz
  python compare_teapot_lights2.py cmp   A.npz B.npz
"""
import json
import sys

import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
GS_PT = r"D:/projPaperNew/results/teapot_env_gs3.pt"
N = 4096


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


def run(mode, path):
    from pathlib import Path
    import yaml
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.pipeline.gs_env_checkpoint = Path(GS_PT) if mode == "gs" else None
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
    np.savez(path, L=L, d=d)
    print("saved", path, "mean", np.round(L.mean(0), 3))


def cmp(a, b):
    A = np.load(a); B = np.load(b)
    Ln, Lg, d = A["L"], B["L"], A["d"]
    ratio = Lg.sum(0) / np.maximum(Ln.sum(0), 1e-12)
    print("total radiance ratio GS/NeRF", np.round(ratio, 3))
    print("mean radiance NeRF", np.round(Ln.mean(0), 3), "GS", np.round(Lg.mean(0), 3))
    print("corr per channel", np.round([np.corrcoef(Ln[:, k], Lg[:, k])[0, 1] for k in range(3)], 4))
    for name, m in (("all", np.ones(N, bool)),
                    ("bright NeRF top10%", Ln.mean(-1) >= np.percentile(Ln.mean(-1), 90))):
        print(f"relL1 {name}: {np.abs(Lg[m]-Ln[m]).sum() / (np.abs(Ln[m]).sum()+1e-12):.3f}")
    def cen(L):
        w = L.mean(-1); c = (d * w[:, None]).sum(0)
        return c / max(np.linalg.norm(c), 1e-12)
    ang = np.degrees(np.arccos(np.clip(cen(Ln) @ cen(Lg), -1, 1)))
    print("centroid angular separation %.2f deg" % ang)


if __name__ == "__main__":
    if sys.argv[1] == "cmp":
        cmp(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[1], sys.argv[2])
