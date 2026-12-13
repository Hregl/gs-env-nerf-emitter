"""Render selected held-out novel frames for a checkpoint variant.

Same protocol as `render.py eval` (spp 256, spp_per_batch 64,
primal_spp_mult 1, denoise True, linear EXR output), but only for the
requested frames so a zero-training roughness variant can be compared on the
fixed crops of §4.2 without re-rendering all 20.

Usage:
  python experiments/teapot_rough_variant_frames.py <eval_config.yml> <out_dir> 0129 0139
"""
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import yaml


def main():
    cfg_path, out_dir, frames = sys.argv[1], sys.argv[2], sys.argv[3:]
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup

    cfg = yaml.load(open(cfg_path, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.spp = 256
    cfg.pipeline.spp_per_batch = 64
    cfg.pipeline.primal_spp_mult = 1
    cfg.pipeline.denoise = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    names = [os.path.splitext(os.path.basename(str(x)))[0]
             for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    os.makedirs(out_dir, exist_ok=True)
    for f in frames:
        idx = names.index(f)
        with __import__("torch").no_grad():
            out = pipeline.render_camera_outputs(dm.eval_dataset.cameras, idx)
        rgb = out["rgb"].detach().cpu().numpy().astype(np.float32)
        cv2.imwrite(os.path.join(out_dir, f + ".exr"), rgb[..., ::-1])
        print("wrote", os.path.join(out_dir, f + ".exr"), rgb.shape, flush=True)


if __name__ == "__main__":
    main()
