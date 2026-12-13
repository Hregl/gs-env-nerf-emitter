"""Held-out image check of the fitted light with the object frozen.

Renders a few test-split cameras with the step-1999 object/material under
three lights: the teacher (pipeline default), the native map, and the fitted
near-field GS emitter (--pipeline.gs-env-checkpoint).  Compares each to the
test observation, isolating the light's image-space fit from the joint
material adaptation.

Usage: python experiments/teapot_light_holdout.py [n_views] [spp]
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
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
FIT = r"D:/projPaperNew/results/teapot_gs_light_fit.pt"
OUT = r"D:/projPaperNew/results/teapot_light_holdout"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SPP = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ONLY = sys.argv[3] if len(sys.argv) > 3 else None


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    import yaml as _y

    def load(light):
        cfg = _y.load(open(CFG, encoding="utf-8"), Loader=_y.Loader)
        cfg.vis = "none"
        cfg.pipeline.gs_env_checkpoint = None
        cfg.pipeline.env_map_path = None
        if light == "map":
            cfg.pipeline.env_map_path = DATA + "/env.exr"
        elif light == "fit":
            cfg.pipeline.gs_env_checkpoint = FIT
        _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
        pipeline.sdf_scene.environment().set_guiding_weight(mi.Float(1.0))
        return pipeline

    # test cameras and masks
    img_dir = os.path.join(DATA, "images")
    files = sorted(f for f in os.listdir(img_dir) if f.endswith(".exr"))
    split = 180
    test_ids = list(range(split, len(files)))[:N]
    rep = {"n_views": len(test_ids), "spp": SPP, "lights": {}, "views": {}}
    for light in (("teacher", "map", "fit") if ONLY is None else (ONLY,)):
        pipeline = load(light)
        cams = pipeline.datamanager.eval_dataset.cameras
        ps = []
        per = {}
        for k, tid in enumerate(test_ids):
            sensor = pipeline.get_mi_sensor(cams, k)
            im = np.asarray(render_aggregate(pipeline.sdf_scene, sensor=sensor,
                                             spp=SPP, spp_per_batch=SPP,
                                             seed=0))[..., :3].astype(np.float64)
            obs = cv2.imread(os.path.join(img_dir, files[tid]),
                             cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
            m = cv2.imread(os.path.join(DATA, "masks",
                                        files[tid].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[..., 0] > 128
            mae = float(np.abs(im[m] - obs[m]).mean())
            ps.append(mae)
            per[files[tid]] = mae
        rep["lights"][light] = {"fg_mae": float(np.mean(ps)), "per_view": per}
        print(light, "held-out fg MAE %.4f" % float(np.mean(ps)))
    name = "holdout.json" if ONLY is None else f"holdout_{ONLY}.json"
    json.dump(rep, open(os.path.join(OUT, name), "w"), indent=2)
    print("wrote", os.path.join(OUT, name))


if __name__ == "__main__":
    main()
