"""§4.14: render the 20 held-out novel frames for the scale-coupling arms.

C: original u320 object, GS light x 0.9091
D: x1.10 base-colour object, GS light x 0.9091
Same protocol as the original novel EXRs (256 spp, primal 1, denoise).

Usage: python experiments/teapot_scalecouple_render.py C|D
Outputs: results/teapot_scalecouple/<arm>/<frame>.exr
"""
import os, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2, numpy as np, yaml
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
OUT = r"D:/projPaperNew/results/teapot_scalecouple"
LIGHT = r"D:/projPaperNew/results/teapot_light_scale/light_09091.pt"
CFG = {"C": REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml",
       "D": REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320_bc110/sdf-nerfacto/v1/eval_config.yml"}
def main():
    arm=sys.argv[1]
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    cfg=yaml.load(open(CFG[arm],encoding="utf-8"),Loader=yaml.Loader); cfg.vis="none"
    cfg.load_dir=Path(os.path.dirname(CFG[arm]))/"nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint=Path(LIGHT)
    cfg.pipeline.datamanager.dataparser.eval_mode="fraction"
    cfg.pipeline.denoise=True; cfg.pipeline.spp=256; cfg.pipeline.primal_spp_mult=1; cfg.pipeline.spp_per_batch=64
    _, pipeline, _, _ = eval_setup(None,_config=cfg,test_mode="test")
    dm=pipeline.datamanager; cams=dm.eval_dataset.cameras
    names=[os.path.splitext(os.path.basename(str(x)))[0] for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    out=os.path.join(OUT,arm); os.makedirs(out,exist_ok=True)
    for i,nm in enumerate(names):
        o=pipeline.render_camera_outputs(cams,i)
        rgb=o['rgb'].detach().cpu().numpy().astype(np.float32)
        cv2.imwrite(os.path.join(out,nm+'.exr'), rgb[...,::-1])
        print(arm,nm,'done',flush=True)
if __name__=="__main__": main()
