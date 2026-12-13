"""§4.4 step 2: render 0129 with GT shading normals on the lobe.

Keeps GS hit points, visibility, base colour, roughness 0.3097 and the capture
light.  The integrator hook HL_NORMAL_OVERRIDE replaces si.n / sh_frame at the
lobe surface points (GT mesh normals; HL_NORMAL_CELL default 2e-3).

Usage:
  python experiments/teapot_0129_normal_render.py <mode:none|gs|gt> <out.npz>
"""
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_0129_normals"
FRAME = "0129"
SPP = 64


def main():
    mode, out_path = sys.argv[1], sys.argv[2]
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
    cfg.pipeline.denoise = False
    cfg.pipeline.spp = SPP
    cfg.pipeline.primal_spp_mult = 1
    cfg.pipeline.spp_per_batch = 512
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    names = [os.path.splitext(os.path.basename(str(x)))[0]
             for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    idx = names.index(FRAME)
    if mode == "capture":
        for f in os.listdir(OUT):
            if f.startswith("cap_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_NORMAL_CAPTURE"] = os.path.join(OUT, "cap_")
    elif mode != "none":
        os.environ["HL_NORMAL_OVERRIDE"] = os.path.join(OUT, f"override_{mode}.npz")
    os.environ["PAIR_EVAL_SEED"] = "0"
    out = pipeline.render_camera_outputs(dm.eval_dataset.cameras, idx)
    rgb = out["rgb"].detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(out_path, rgb=rgb)
    print(mode, "wrote", out_path, rgb.shape, flush=True)


if __name__ == "__main__":
    main()
