"""§4.73 probe 3: canonical-frame cameras (rotation undone per group).

With the scene rotated by R(g) and the sensor rotated by the same R(g), the
canonical SDF projects into the canonical camera inv(R(g)) @ c2w_g.  These
are the camera matrices used for cross-view surface correspondence.
"""
import os
import numpy as np
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
OUT = r"D:/projPaperNew/results/head_prior_73"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    out = {"step": int(step), "frames": {}}
    for st in FRAMES:
        j = next(j for j in range(len(files)) if files[j][:-4] == st)
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        ridx = int(rot.map_rotation_ids(idx))
        T = rot.get_mi_transform(ridx)
        Tg = np.array(T.matrix, dtype=np.float64).reshape(4, 4)
        rot.apply_mi_sensor(sensor, idx)
        sp = mi.traverse(sensor)
        c2w_g = np.array(sp["to_world"].matrix, dtype=np.float64).reshape(4, 4)
        c2w_c = np.linalg.inv(Tg) @ c2w_g
        out["frames"][st] = {"group": float(rot.unique_rotations[ridx]), "rot_id": ridx,
                             "T_group": Tg.tolist(), "c2w_canonical": c2w_c.tolist()}
        print(st, "group", out["frames"][st]["group"], "rot_id", ridx,
              "cam_c", np.round(c2w_c[:3, 3], 4), flush=True)
    import json
    json.dump(out, open(os.path.join(OUT, "cameras_73.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
