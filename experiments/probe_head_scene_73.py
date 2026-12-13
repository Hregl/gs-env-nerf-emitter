"""§4.73 probe: SDF shape transform and per-view camera parameters.

Loads the u320 endpoint pipeline under the eval (mock-zero rotation) setting
and prints, without rendering: the scene parameter tree around the SDF shape,
and for each of the 16 internal frames the sensor to_world and intrinsics.
"""
import os, sys
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.mock_zero_rotation = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    params = mi.traverse(scene)
    print("step", step)
    tw = np.array(params["dummy_sdf_.to_world"].matrix).reshape(4, 4)
    print("SDF to_world\n", np.round(tw, 5))
    print("SDF p", np.array(params["SamplingIntegrator.sdf.p"]))
    data = np.array(params["SamplingIntegrator.sdf.data"]).reshape(256, 256, 256)
    print("sdf data min/max/zero-frac", float(data.min()), float(data.max()),
          float((np.abs(data) < 1e-3).mean()))
    keys = [k for k in params.keys()]
    for k in keys:
        if any(t in k for t in ("sdf", "to_world", "shape")):
            v = params[k]
            print("KEY", k, getattr(v, "shape", type(v)))
    dm = pipeline.datamanager
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    out = {}
    for st in FRAMES:
        j = next(j for j in range(len(files)) if files[j][:-4] == st)
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        pipeline.rotater.apply_mi_sensor(sensor, idx)
        sp = mi.traverse(sensor)
        to_world = np.array(sp["to_world"].matrix).reshape(4, 4)
        fov = b = None
        for k in sp.keys():
            if "fov" in k or "focal" in k or "principal" in k or "resolution" in k:
                print(st, "sensor-key", k, np.array(sp[k]))
        out[st] = {"to_world": to_world.tolist()}
        print(st, "to_world\n", np.round(to_world, 4))
    import json
    json.dump(out, open(r"D:/projPaperNew/results/head_prior_73/cameras_73.json", "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
