"""Direct convention check: the observed background vs the native map.

For background pixels (outside the object mask) the dataset image is the
environment radiance along the camera ray.  Sampling the dataset's env.exr
through the pipeline sensor at those pixels with the authors' lookup and the
per-view rotation tests both the equirect convention and the per-view pose
without involving the NeRF or any material.

Usage: python experiments/teapot_map_background_check.py [view]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
EXR = DATA + "/env.exr"
OUT = r"D:/projPaperNew/results/teapot_map_convention"
VIEW = int(sys.argv[1]) if len(sys.argv) > 1 else 19


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup

    img = cv2.imread(EXR, cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    img[:, 0] = img[:, -1] = 0.5 * (img[:, 0] + img[:, -1])
    ry, rx = img.shape[:2]

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    sensor = pipeline.get_mi_sensor(pipeline.datamanager.mi_train_dataset.cameras, VIEW)
    w2c = env.world_transform().inverse()
    print("view", VIEW, "to_world", np.round(np.array(env.world_transform().matrix)[0], 3).tolist())

    obs = cv2.imread(os.path.join(DATA, "images", f"{VIEW:04d}.exr"),
                     cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", f"{VIEW:04d}.png"),
                   cv2.IMREAD_UNCHANGED)[..., 0] > 128
    ys, xs = np.nonzero(~m)
    sel = np.random.default_rng(0).choice(len(ys), min(20000, len(ys)), replace=False)
    ys, xs = ys[sel], xs[sel]
    us = (xs + 0.5) / 512.0; vs = (ys + 0.5) / 512.0
    rays, _ = sensor.sample_ray(0.0, 0.0,
                                mi.Point2f(us.astype(np.float32), vs.astype(np.float32)),
                                mi.Point2f(np.full(len(us), 0.5, np.float32),
                                           np.full(len(us), 0.5, np.float32)))
    d = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    v = w2c.transform_affine(mi.Vector3f(*[d[:, k].astype(np.float32) for k in range(3)]))
    vm = np.stack([np.asarray(v.x), np.asarray(v.y), np.asarray(v.z)], 1)
    vm /= np.linalg.norm(vm, axis=1, keepdims=True)
    u = (np.arctan2(vm[:, 0], -vm[:, 2]) / (2 * np.pi) - 0.5 / (rx - 1)) % 1.0
    vv = np.arccos(np.clip(vm[:, 1], -1, 1)) / np.pi
    xy = np.stack([u, vv], 1) * np.array([rx - 1, ry - 1])
    p = np.minimum(xy.astype(np.int64), np.array([rx - 2, ry - 2]))
    w1 = xy - p; w0 = 1 - w1
    L = (w0[:, 0:1] * w0[:, 1:2] * img[p[:, 1], p[:, 0]]
         + w1[:, 0:1] * w0[:, 1:2] * img[p[:, 1], p[:, 0] + 1]
         + w0[:, 0:1] * w1[:, 1:2] * img[p[:, 1] + 1, p[:, 0]]
         + w1[:, 0:1] * w1[:, 1:2] * img[p[:, 1] + 1, p[:, 0] + 1])
    O = obs[ys, xs]
    rel = float(np.abs(L - O).mean() / max(np.abs(O).mean(), 1e-12))
    corr = float(np.corrcoef(L.mean(1), O.mean(1))[0, 1])
    ratio = float(L.mean() / max(O.mean(), 1e-12))
    print(f"background pixels {len(ys)}: map mean {L.mean():.3f} obs mean {O.mean():.3f} "
          f"ratio {ratio:.3f} corr {corr:.3f} relL1 {rel:.3f}")
    json.dump({"view": VIEW, "n": int(len(ys)), "map_mean": float(L.mean()),
               "obs_mean": float(O.mean()), "ratio": ratio, "corr": corr, "relL1": rel},
              open(os.path.join(OUT, f"background_v{VIEW}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
