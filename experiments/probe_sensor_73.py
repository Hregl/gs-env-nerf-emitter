"""§4.73 probe 5: does the sensor generator reuse/mutate sensors?"""
import os
import numpy as np
from pathlib import Path
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"


def show(tag, sensor):
    import mitsuba as mi
    m = np.array(mi.traverse(sensor)["to_world"].matrix, dtype=np.float64).reshape(4, 4)
    print(tag, np.round(m[:3, 3], 4), "R00 %.3f" % m[0, 0])


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    j = next(j for j in range(len(files)) if files[j][:-4] == "0016")
    s1 = dm.mi_train_sensor_generator(j)
    show("gen1", s1)
    idx = int(dm.cached_train[j].get("image_idx", j))
    ridx = int(rot.map_rotation_ids(idx))
    print("idx", idx, "ridx", ridx)
    rot.apply_mi_sensor(s1, idx)
    show("gen1-after-apply", s1)
    s2 = dm.mi_train_sensor_generator(j)
    show("gen2", s2)
    dm.mi_train_sensor_generator(j)
    s3 = dm.mi_train_sensor_generator(j)
    show("gen3", s3)
    print("DONE")


if __name__ == "__main__":
    main()
