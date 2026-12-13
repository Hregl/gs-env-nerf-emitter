"""Verify the pipeline's env_map_path arm reproduces the validated map render."""
import os
import sys

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
REF = r"D:/projPaperNew/results/teapot_map_arm/v19_map.npy"
VIEW = 19
SPP = 32


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = DATA + "/env.exr"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    sensor = pipeline.get_mi_sensor(pipeline.datamanager.mi_train_dataset.cameras, VIEW)
    img = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP,
                                      spp_per_batch=SPP, seed=0))[..., :3].astype(np.float64)
    np.save(r"D:/projPaperNew/results/teapot_map_arm/v19_map_pipeline.npy", img)
    ref = np.load(REF)
    m = cv2.imread(os.path.join(DATA, "masks", "0019.png"),
                   cv2.IMREAD_UNCHANGED)[..., 0] > 128
    print("map arm via config vs validated map arm:",
          "fg max abs diff %.3e" % np.abs(img[m] - ref[m]).max(),
          "fg mean abs %.3e" % np.abs(img[m] - ref[m]).mean(),
          "means %.4f / %.4f" % (img[m].mean(), ref[m].mean()))


if __name__ == "__main__":
    main()
