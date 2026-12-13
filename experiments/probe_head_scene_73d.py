"""§4.73 probe 4: the SDF shape's actual transform (scene-side)."""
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
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    params = mi.traverse(scene)
    for k in params.keys():
        if "to_world" in k or "to_local" in k or k.endswith(".p"):
            v = params[k]
            print("KEY", k, "type", type(v).__name__)
            try:
                m = v.matrix
                print("  matrix str", m)
                try:
                    print("  matrix np", np.array(m.numpy()))
                except Exception as e:
                    print("  np fail", repr(e))
            except Exception as e:
                print("  no matrix", repr(e), "value", v)
    print("DONE")


if __name__ == "__main__":
    main()
