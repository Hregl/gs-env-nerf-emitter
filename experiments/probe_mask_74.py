"""§4.74 probe: batch mask semantics and the model's hdr flag."""
import os
import cv2, numpy as np, yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    print("hdr", getattr(pipeline.model.config, "hdr", None), "eval_use_mask", pipeline.model.config.eval_use_mask)
    j = 15
    b = dm.cached_train[j]
    print("batch keys", list(b.keys()))
    m = b.get("mask")
    if m is not None:
        m = m.detach().cpu().numpy()
        print("mask tensor", m.shape, m.dtype, "min/max", float(m.min()), float(m.max()), "mean", float(m.mean()))
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        mm = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE) > 127
        mm = mm.reshape(m.shape[:2]) if m.ndim == 3 else mm
        fg = float(m.reshape(m.shape[:2])[mm].mean()); bg = float(m.reshape(m.shape[:2])[~mm].mean())
        print("mask mean on file-mask fg %.3f bg %.3f" % (fg, bg))
    print("DONE")


if __name__ == "__main__":
    main()
