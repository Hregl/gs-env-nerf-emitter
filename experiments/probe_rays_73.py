"""§4.73 probe 6: the sensor's own ray directions vs our pinhole formula."""
import os
import numpy as np
from pathlib import Path
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    for st in ("0016", "0054"):
        j = next(j for j in range(len(files)) if files[j][:-4] == st)
        sensor = dm.mi_train_sensor_generator(j)
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_mi_sensor(sensor, idx)
        sp = mi.traverse(sensor)
        print(st, "keys", [k for k in sp.keys() if "fov" in k or "film" in k or "to_world" in k])
        film = sensor.film()
        print("  film size", film.size(), "crop", film.crop_size(), film.crop_offset())
        for uv in [(0.5, 0.5), (0.25, 0.7)]:
            ray, _ = sensor.sample_ray(0.0, 0.0, mi.Point2f(uv[0], uv[1]))
            print("  uv", uv, "o", np.round(np.array(ray.o), 4), "d", np.round(np.array(ray.d), 4))
        ds = np.array(sp["to_world"].matrix, dtype=np.float64).reshape(4, 4)
        print("  to_world R", np.round(ds[:3, :3], 3).tolist(), "t", np.round(ds[:3, 3], 3))
    print("DONE")


if __name__ == "__main__":
    main()
