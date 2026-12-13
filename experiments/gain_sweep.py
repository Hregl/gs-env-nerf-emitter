"""Zero-training gain sweep with the official PSNR.

The render scales linearly with a global gain on the light.  Using the fitted
near-field light's float predictions (linear, before sRGB), compute the
official metric (sRGB, GT clamped to [0,1], foreground mask, per-frame mean)
for a gain grid:

  * select a shared gain on five TRAINING frames;
  * evaluate g=1, g=0.252 and the selected gain on the 20 held-out frames
    (their float predictions are already saved by the 64-spp eval).

Usage: python experiments/gain_sweep.py
"""
import json
import os

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_shared_gsfit_fast/sdf-nerfacto/v1/eval_config.yml"
TEST_FLOATS = REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_shared_gsfit_fast/sdf-nerfacto/v1/novel_float64_fast"
OUT = r"D:/projPaperNew/results/teapot_gain_sweep"
SPP = 64
N_TEST = 20
GRID = np.concatenate([np.linspace(0.05, 0.5, 46), np.linspace(0.52, 5.0, 225)])


def srgb(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    cams = pipeline.datamanager.mi_train_dataset.cameras
    dm = pipeline.datamanager

    def official_psnr(pred, batch, gain):
        outputs = {"rgb": torch.as_tensor(pred * gain, dtype=torch.float32, device=pipeline.device)}
        metrics, _ = pipeline.model.get_image_metrics_and_images(outputs, batch)
        return float(metrics["psnr"])

    # 5 training frames: render once at a=0; use the official metric code for
    # each gain (sRGB, GT clamping, foreground mask, per-frame PSNR).
    train = []
    for v in range(5):
        sensor = pipeline.get_mi_sensor(cams, v)
        img = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP,
                                          spp_per_batch=SPP, seed=0))[..., :3].astype(np.float32)
        batch = dm.cached_train[v]
        train.append((img, batch))
        print(f"train view {v} rendered; batch keys {list(batch.keys())}")

    def mean_metric(dset, gain):
        return float(np.mean([official_psnr(pred, batch, gain) for pred, batch in dset]))

    train_curve = [(float(g), mean_metric(train, float(g))) for g in GRID]
    g_star, p_star = max(train_curve, key=lambda t: t[1])
    print(f"training-selected gain g*={g_star:.4f} (official train PSNR {p_star:.3f})")
    for g in (1.0, 0.252, g_star):
        print(f"  train official PSNR at g={g:.4f}: {mean_metric(train, g):.3f}")

    # held-out: predictions are the pre-uint8 linear float arrays saved by
    # eval.py; batches are the official dataloader GT and mask.
    batches = {}
    for crb, batch in dm.fixed_indices_eval_dataloader:
        batches[int(batch['image_idx'])] = batch
    test = []
    for k in range(N_TEST):
        f = os.path.join(TEST_FLOATS, f"{k:06d}_rgb.npy")
        if os.path.exists(f) and k in batches:
            test.append((np.load(f).astype(np.float32), batches[k]))
    print(f"held-out frames with float predictions: {len(test)}")
    test_curve = [(float(g), mean_metric(test, float(g))) for g in GRID]
    g_test_best, p_test_best = max(test_curve, key=lambda t: t[1])
    per_frame_test = []
    for i, (pred, batch) in enumerate(test):
        per_frame_test.append({
            "position": i,
            "image_idx": int(batch["image_idx"]),
            "psnr_g1": official_psnr(pred, batch, 1.0),
            "psnr_g_train": official_psnr(pred, batch, float(g_star)),
            "psnr_g_oracle": official_psnr(pred, batch, float(g_test_best)),
        })
    rep = {"spp": SPP, "metric": "NerfactoModel.get_image_metrics_and_images",
           "g_train_selected": g_star, "train_psnr_at_selected": p_star,
           "train_at": {str(g): mean_metric(train, g) for g in (1.0, 0.252, g_star)},
           "test_at": {str(g): mean_metric(test, g) for g in (1.0, 0.252, g_star)},
           "test_best_g": g_test_best, "test_best_psnr": p_test_best,
           "per_frame_test": per_frame_test,
           "train_curve": train_curve, "test_curve": test_curve}
    for g in (1.0, 0.252, g_star):
        print(f"  held-out official PSNR at g={g:.4f}: {mean_metric(test, g):.3f}")
    print(f"held-out best g={g_test_best:.4f} PSNR {p_test_best:.3f} (oracle reference)")
    json.dump(rep, open(os.path.join(OUT, "gain_sweep_official_perframe.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "gain_sweep_official_perframe.json"))


if __name__ == "__main__":
    main()
