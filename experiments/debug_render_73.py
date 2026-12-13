"""§4.73 debug: render one view and compare its silhouette with the stored mask."""
import os
import cv2
import numpy as np
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
OUT = r"D:/projPaperNew/results/head_prior_73"
STEM = "0054"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    import sys
    sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    j = next(j for j in range(len(files)) if files[j][:-4] == STEM)
    sensor = dm.mi_train_sensor_generator(j)
    batch = dm.cached_train[j]
    idx = int(batch.get("image_idx", j))
    rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
    img = render_aggregate(scene, sensor=sensor, spp=16, spp_per_batch=16,
                           power_of_two=False, seed=1, params=pipeline.params)
    rgb = np.asarray(img, dtype=np.float32)[..., :3]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    m = cv2.imread(os.path.join(OUT, "masks", STEM + ".png"), cv2.IMREAD_GRAYSCALE) > 127
    print("render", rgb.shape, "mean", float(lum.mean()))
    print("mask frac", float(m.mean()), "render>0 frac", float((lum > 1e-4).mean()),
          "render>0 & mask", float(((lum > 1e-4) & m).sum() / max((lum > 1e-4).sum(), 1)))
    vis = np.clip(rgb / max(float(rgb.max()), 1e-6), 0, 1)
    cv2.imwrite(os.path.join(OUT, f"render_{STEM}.png"),
                (np.clip(vis ** (1 / 2.2), 0, 1)[..., ::-1] * 255).astype(np.uint8))
    print("DONE")


if __name__ == "__main__":
    main()
