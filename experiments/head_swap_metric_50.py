"""§4.50 material/shading swap under the official metric.

Uses the decomposition maps (albedo, constant-albedo shading renders) on four
fixed cameras and feeds first-order reconstructions

    S = (albedo / 0.5) * constant_albedo_render

to the same NerfactoModel.get_image_metrics_and_images used by the endpoint
evaluations, with the same lythwood GT batches.  Candidates: the actual GS and
NeRF renders, their own syntheses, and the two cross swaps (GS material on
NeRF shading; NeRF material on GS shading).  The synthesis-vs-actual gap is
reported first; if small, the swap comparison says whether the GS-NeRF
difference sits in the material or in the shading/geometry term.
"""
import json, os
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/head_in_lythwood"
R = r"D:/projPaperNew/results/head_material_decomp_50"
CAMERAS = [0, 6, 12, 18]
NEUTRAL = 0.5


def rd(p):
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return a[..., :3][..., ::-1].astype(np.float32)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.emitter_xml_path = Path(XML).resolve()
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.test_data = Path(DATA).resolve()
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    batches = {int(b["image_idx"]): b for _, b in pipeline.datamanager.fixed_indices_eval_dataloader}
    rows = {}
    for ci in CAMERAS:
        batch = batches[ci]
        imgs = {}
        for arm in ("gs", "nerf"):
            orig = np.mean([rd(f"{R}/{arm}/cam{ci:04d}_orig_s{s}.exr") for s in (0, 1)], 0)
            const = np.mean([rd(f"{R}/{arm}/cam{ci:04d}_const_s{s}.exr") for s in (2, 3)], 0)
            alb = rd(f"{R}/{arm}/cam{ci:04d}_albedo.exr")
            imgs[arm] = {"orig": orig, "const": const, "alb": alb,
                         "syn": alb / NEUTRAL * const}
        imgs["swap_gsmat"] = {"syn": imgs["gs"]["alb"] / NEUTRAL * imgs["nerf"]["const"]}
        imgs["swap_nrfmat"] = {"syn": imgs["nerf"]["alb"] / NEUTRAL * imgs["gs"]["const"]}
        res = {}
        for name, d in imgs.items():
            for kind, arr in d.items():
                key = f"{name}:{kind}"
                if key in res:
                    continue
                out = {"rgb": torch.as_tensor(arr, dtype=torch.float32, device=pipeline.device)}
                m, _ = pipeline.model.get_image_metrics_and_images(out, batch)
                res[key] = {"psnr": float(m["psnr"]), "ssim": float(m["ssim"]), "lpips": float(m["lpips"])}
        rows[f"{ci:04d}"] = res
        print(ci, json.dumps({k: round(v["psnr"], 3) for k, v in res.items()}), flush=True)
    json.dump(rows, open(os.path.join(R, "swap_metric_50.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
