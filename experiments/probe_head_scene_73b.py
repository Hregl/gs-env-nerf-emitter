"""§4.73 probe 2: access the integrator's Grid3d SDF transform directly."""
import os
import numpy as np
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"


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
    integ = scene.integrator()
    print("integrator", type(integ))
    sdf = getattr(integ, "sdf", None)
    print("sdf", type(sdf))
    if sdf is not None:
        for attr in ("p", "to_world", "to_local", "step_scale"):
            v = getattr(sdf, attr, None)
            print(attr, type(v), v)
        tw = sdf.to_world
        print("matrix raw", tw.matrix)
        m = np.array(tw.matrix).reshape(-1)
        print("matrix flat", m, "len", m.size)
    print("DONE")


if __name__ == "__main__":
    main()
