"""§4.51 scoring: official metric and interior/contour change for the swaps.

Candidates per arm: the actual §4.50 render (seeds 0/1 mean), the identity
transfer (own albedo through the transfer path) and the cross transfer (the
other arm's albedo).  Official scores use the endpoint metric on the same
four lythwood batches; the interior/contour split uses a common per-arm
exposure and sRGB tone for all three candidates (fixed gain fitted once on the
actual render, not refitted per candidate).
"""
import json, os
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/head_in_lythwood"
DEC = r"D:/projPaperNew/results/head_material_decomp_50"
SW = r"D:/projPaperNew/results/head_albedo_swap_51"
CAMERAS = [0, 6, 12, 18]


def rd(p):
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return a[..., :3][..., ::-1].astype(np.float32)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def masked_psnr(a, b, m):
    d = a[m] - b[m]
    return float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12)))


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
    out = {}
    for arm in ("gs", "nerf"):
        rows = {}
        for ci in CAMERAS:
            batch = batches[ci]
            gt = rd(os.path.join(REPO, DATA, "images", f"{ci:04d}.exr"))
            gtm = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_UNCHANGED)
            if gtm.ndim == 3:
                gtm = gtm[..., 0]
            gtm = gtm > 127
            din = ndimage.distance_transform_edt(gtm)
            masks = {"interior": gtm & (din > 12), "contour": gtm & (din <= 8)}
            cand = {
                "actual": np.mean([rd(f"{DEC}/{arm}/cam{ci:04d}_orig_s{s}.exr") for s in (0, 1)], 0),
                "ident": np.mean([rd(f"{SW}/{arm}/ident/cam{ci:04d}_s{s}.exr") for s in (0, 1)], 0),
                "cross": np.mean([rd(f"{SW}/{arm}/cross/cam{ci:04d}_s{s}.exr") for s in (0, 1)], 0),
            }
            # fixed per-arm/camera gain from the actual render, applied to all candidates
            a = cand["actual"][gtm]; g = float((a * gt[gtm]).sum() / max((a * a).sum(), 1e-12))
            res = {}
            for name, img in cand.items():
                o = {"rgb": torch.as_tensor(img, dtype=torch.float32, device=pipeline.device)}
                mtr, _ = pipeline.model.get_image_metrics_and_images(o, batch)
                entry = {"psnr": float(mtr["psnr"]), "ssim": float(mtr["ssim"]),
                         "lpips": float(mtr["lpips"]), "gain": g}
                for mn, mm in masks.items():
                    entry[mn + "_psnr"] = masked_psnr(srgb(g * img), srgb(g * gt), mm)
                    entry[mn + "_rms"] = float(np.sqrt(np.mean((g * (img - gt))[mm] ** 2)))
                res[name] = entry
            rows[f"{ci:04d}"] = res
            print(arm, ci, {k: round(v["psnr"], 3) for k, v in res.items()},
                  "ident-actual %.3f" % (res["ident"]["psnr"] - res["actual"]["psnr"]),
                  "cross-actual %.3f" % (res["cross"]["psnr"] - res["actual"]["psnr"]), flush=True)
        out[arm] = rows
    json.dump(out, open(os.path.join(SW, "metric_51.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
