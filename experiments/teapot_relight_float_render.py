"""§4.6 render: float RGB for one arm on the three relight environments.

Mirrors eval.py (emitter XML per environment, relight test data,
mock_zero_rotation, mask on, eval_mode all) at the eval defaults
(mi spp 128 x primal 4 = 512).  Writes per-env float arrays and the masks so
the pixel-class analysis uses the exact official images rather than the
8-bit PNGs.

Usage: python experiments/teapot_relight_float_render.py <gs|nerf>
Outputs: results/teapot_relight_pixelclass/<arm>_<env>.npz
"""
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
GS_CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
          "/sdf-nerfacto/v1/eval_config.yml")
NERF_CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2"
            "/sdf-nerfacto/v1/config.yml")
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
OUT = r"D:/projPaperNew/results/teapot_relight_pixelclass"


def main():
    arm, env = sys.argv[1], sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup

    if True:
        cfg_path = GS_CFG if arm == "gs" else NERF_CFG
        cfg = yaml.load(open(cfg_path, encoding="utf-8"), Loader=yaml.Loader)
        cfg.vis = "none"
        cfg.pipeline.emitter_xml_path = Path(f"scenes/emitters/{env}/scene.xml")
        cfg.pipeline.datamanager.dataparser.test_data = Path(
            f"data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_{env}")
        cfg.pipeline.datamanager.mock_zero_rotation = True
        cfg.pipeline.datamanager.dataparser.eval_mode = "all"
        cfg.pipeline.datamanager.dataparser.load_mask = True
        cfg.pipeline.model.eval_use_mask = True
        cfg.pipeline.denoise = False
        _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
        dm = pipeline.datamanager
        names = [os.path.splitext(os.path.basename(str(x)))[0]
                 for x in dm.eval_dataset._dataparser_outputs.image_filenames]
        rgbs, masks, idxs = [], [], []
        for _, batch in dm.fixed_indices_eval_dataloader:
            i = int(batch["image_idx"])
            out = pipeline.render_camera_outputs(dm.eval_dataset.cameras, i)
            rgb = out["rgb"].detach().cpu().numpy().astype(np.float16)
            mp = os.path.join(REPO, f"data/instant-ngp/relight_evaluate/"
                                    f"teapot-unirough-0.2_in_{env}/masks/{names[i]}.png")
            m = __import__("cv2").imread(mp, __import__("cv2").IMREAD_UNCHANGED)[..., 0] > 128
            rgbs.append(rgb); masks.append(m); idxs.append(i)
            print(f"{arm} {env} frame {i} done", flush=True)
        np.savez_compressed(os.path.join(OUT, f"{arm}_{env}.npz"),
                            rgb=np.stack(rgbs), mask=np.stack(masks),
                            image_idx=np.array(idxs))
        print(f"wrote {arm}_{env}.npz", flush=True)


if __name__ == "__main__":
    main()
