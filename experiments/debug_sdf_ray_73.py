"""§4.73 quick diagnostic: SDF sign at the camera and along a central ray."""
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
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    sdf = scene.integrator().sdf
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    for st in ("0054", "0004"):
        j = next(j for j in range(len(files)) if files[j][:-4] == st)
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        ridx = int(rot.map_rotation_ids(idx))
        Tg = np.array(rot.get_mi_transform(ridx).matrix, dtype=np.float64).reshape(4, 4)
        rot.apply_mi_sensor(sensor, idx)
        c2w = np.array(mi.traverse(sensor)["to_world"].matrix, dtype=np.float64).reshape(4, 4)
        c2w_c = np.linalg.inv(Tg) @ c2w
        o, R = c2w_c[:3, 3], c2w_c[:3, :3]
        d = R @ np.array([0.0, 0.0, 1.0]); d /= np.linalg.norm(d)
        ts = np.linspace(0.0, 1.5, 31)
        P = o[None, :] + ts[:, None] * d
        s = np.asarray(sdf.eval(mi.Point3f(P[:, 0].astype(np.float32),
                                           P[:, 1].astype(np.float32),
                                           P[:, 2].astype(np.float32)))).ravel()
        print(st, "group", float(rot.unique_rotations[ridx]), "cam", np.round(o, 3))
        print("  sdf along center ray", np.round(s, 4)[:16])
        # world-frame version (no rotation undo)
        o2 = c2w[:3, 3]; R2 = c2w[:3, :3]
        d2 = R2 @ np.array([0.0, 0.0, 1.0]); d2 /= np.linalg.norm(d2)
        P2 = o2[None, :] + ts[:, None] * d2
        s2 = np.asarray(sdf.eval(mi.Point3f(P2[:, 0].astype(np.float32),
                                            P2[:, 1].astype(np.float32),
                                            P2[:, 2].astype(np.float32)))).ravel()
        print("  sdf along raw-world ray", np.round(s2, 4)[:16])
    print("DONE")


if __name__ == "__main__":
    main()
