"""Stock-envmap arm on the bedroom map (view 19, fixed baseline checkpoint).

The authors' relight scenes use Mitsuba's stock `envmap` emitter with the HDR
map; this arm renders the same view with that emitter (per-view rotation still
applied by the rotater) and compares against the observation and the other
arms.  Decides which equirect convention the dataset's map follows.

Usage: python experiments/teapot_stock_envmap_render.py [view] [spp]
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
XML = "scenes/emitters/bedroom_v2/scene.xml"
OUT = r"D:/projPaperNew/results/teapot_map_arm"
VIEW = int(sys.argv[1]) if len(sys.argv) > 1 else 19
SPP = int(sys.argv[2]) if len(sys.argv) > 2 else 32
SEED = 0


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.emitter_xml_path = XML
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    print("environment:", type(env).__module__, type(env).__name__)
    sensor = pipeline.get_mi_sensor(pipeline.datamanager.mi_train_dataset.cameras, VIEW)
    print("env to_world at render:", np.round(np.array(env.world_transform().matrix)[0], 3).tolist())

    obs = cv2.imread(os.path.join(DATA, "images", f"{VIEW:04d}.exr"),
                     cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", f"{VIEW:04d}.png"),
                   cv2.IMREAD_UNCHANGED)[..., 0] > 128
    img = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP,
                                      spp_per_batch=SPP, seed=SEED))[..., :3].astype(np.float64)
    np.save(os.path.join(OUT, f"v{VIEW}_stock.npy"), img)
    mse = float(((img[m] - obs[m]) ** 2).mean())
    mx = max(float(obs[m].max()), 1e-6)
    rep = {"view": VIEW, "spp": SPP, "seed": SEED,
           "stock": {"fg_mae": float(np.abs(img[m] - obs[m]).mean()),
                     "fg_psnr_linear": float(10 * np.log10(mx ** 2 / max(mse, 1e-12))),
                     "fg_mean": float(img[m].mean())},
           "obs_fg_mean": float(obs[m].mean())}
    for other in ("map", "gs", "teacher"):
        f = os.path.join(OUT, f"v{VIEW}_{other}.npy")
        if os.path.exists(f):
            o = np.load(f)
            rep[f"stock_vs_{other}"] = {
                "fg_mae": float(np.abs(img[m] - o[m]).mean()),
                "corr": float(np.corrcoef(img[m].mean(1), o[m].mean(1))[0, 1])}
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(OUT, f"v{VIEW}_stock_spp{SPP}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
