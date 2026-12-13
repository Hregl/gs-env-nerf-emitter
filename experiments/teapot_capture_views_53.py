"""§4.53 internal capture-light comparison for A0 and A1.

Renders four pre-fixed training views (mi-train indices 0, 45, 90, 135) with
the model's own GS capture light, the same sensor, 64 spp and seed 0 for both
arms, and reports foreground sRGB PSNR and MAE against the training
observation.  This is an internal diagnostic, not the official endpoint.
"""
import argparse, json, os
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"a0": REPO + "/outputs/synthetic/teapot_alb_srgb_a_u320/sdf-nerfacto/v1/config.yml",
       "a1": REPO + "/outputs/synthetic/teapot_alb_smooth_a1_u320/sdf-nerfacto/v1/config.yml"}
OUT = r"D:/projPaperNew/results/teapot_alb_smooth_53"
VIEWS = [0, 45, 90, 135]
SPP = 64
SEED = 0


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["a0", "a1"], required=True)
    args = ap.parse_args()
    arm = args.arm
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG[arm], encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG[arm])) / "nerfstudio_models"
    cfg.load_step = 2319
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    print(f"[{arm}] step {step}", flush=True)
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    files = [Path(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    os.makedirs(OUT, exist_ok=True)
    rep = {"arm": arm, "step": int(step), "spp": SPP, "seed": SEED, "views": {}}
    for j in VIEWS:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        img_index = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, img_index)
            rot.apply_mi_sensor(sensor, img_index)
        with torch.no_grad():
            img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                                   power_of_two=False, seed=SEED, params=pipeline.params)
            pred = np.asarray(img, dtype=np.float32)[..., :3]
            alpha = np.asarray(img, dtype=np.float32)[..., 3]
        gt = batch["image"].float().numpy().reshape(pred.shape)
        p = files[img_index]
        mp = p.parent.parent / "masks" / (p.stem + ".png")
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            m = np.ones(pred.shape[:2], np.uint8) * 255
        if m.shape[:2] != pred.shape[:2]:
            m = cv2.resize(m, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_AREA)
        mask = m > 127
        ps, gs = srgb(pred), srgb(gt)
        d = ps[mask] - gs[mask]
        rep["views"][f"{img_index:04d}"] = {
            "n_px": int(mask.sum()),
            "psnr_srgb": float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))),
            "mae_srgb": float(np.mean(np.abs(d))),
        }
        print(arm, img_index, {k: round(v, 4) if isinstance(v, float) else v
                               for k, v in rep["views"][f"{img_index:04d}"].items()}, flush=True)
        np.savez(os.path.join(OUT, f"{arm}_view{img_index:04d}.npz"),
                 pred=pred, gt=gt, mask=mask, alpha=alpha)
    json.dump(rep, open(os.path.join(OUT, f"capture_views_{arm}.json"), "w"), indent=2)
    ps = [v["psnr_srgb"] for v in rep["views"].values()]
    ma = [v["mae_srgb"] for v in rep["views"].values()]
    print(f"[{arm}] mean PSNR {np.mean(ps):.4f} MAE {np.mean(ma):.5f}", flush=True)


if __name__ == "__main__":
    main()
