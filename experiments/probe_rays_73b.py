"""§4.73 probe 7: correct sample_ray call and comparison with the pinhole model."""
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
    for st in ("0016",):
        j = next(j for j in range(len(files)) if files[j][:-4] == st)
        sensor = dm.mi_train_sensor_generator(j)
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_mi_sensor(sensor, idx)
        m = np.array(mi.traverse(sensor)["to_world"].matrix, dtype=np.float64).reshape(4, 4)
        print(st, "c2w\n", np.round(m, 4))
        for uv in [(0.5, 0.5), (0.25, 0.7)]:
            try:
                res = sensor.sample_ray(0.0, mi.Float(0.5), mi.Point2f(uv[0], uv[1]))
                ray = res[0]
                print("uv", uv, "d", np.round(np.array(ray.d), 4))
            except Exception as e:
                print("call fail", repr(e)[:200])
                break
        # our formula
        R = m[:3, :3]
        for uv in [(0.5, 0.5), (0.25, 0.7)]:
            dc = np.array([(uv[0] - 0.5) * 2, -(uv[1] - 0.5) * 2, 1.0])
            dc /= np.linalg.norm(dc)
            print("formula uv", uv, "d", np.round(R @ dc, 4))
    print("DONE")


if __name__ == "__main__":
    main()
