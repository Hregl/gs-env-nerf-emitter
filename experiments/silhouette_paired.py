"""Silhouette IoU of the SDF zero level set vs the GT masks, for the paired
96-step checkpoints (and v3 as the reference).

Same protocol as the v3 geometry check: for each eval frame build the MI sensor
with the correct rotation, sample a RES x RES pixel grid, intersect the SDF, and
compare hit/miss against the GT foreground mask (>128, nearest-downsampled).

Run from the nerf-emitter repo root:
    OPENCV_IO_ENABLE_OPENEXR=1 python experiments/silhouette_paired.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew")

import cv2
import numpy as np

import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

from pathlib import Path

from nerfstudio.utils.eval_utils import eval_setup

REPO = Path("D:/projPaperNew/third_party/nerf-emitter-main")
V3 = REPO / "outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3"
RES = int(os.environ.get("RES", 128))
OUT = os.environ.get("OUT", str(REPO / "results/silhouette_paired.json"))

CONFIGS = {"v3": V3 / "config.yml"}
for g in ("gs96c", "nerf96c"):
    for s in (10, 32, 64, 96):
        CONFIGS[f"{g}_s{s}"] = V3 / f"config_{g}_s{s}.yml"
only = os.environ.get("ONLY")
if only:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in only.split(",")}


def main():
    out = {}
    if os.path.exists(OUT):
        with open(OUT) as fh:
            out = json.load(fh)
    for tag, cfg_path in CONFIGS.items():
        config, pipeline, ckpt, step = eval_setup(cfg_path, test_mode="test")
        cameras = pipeline.datamanager.eval_dataset.cameras
        ev_out = pipeline.datamanager.eval_dataset._dataparser_outputs
        ev_images = [Path(x) for x in ev_out.image_filenames]
        if ev_out.mask_filenames is not None:
            ev_masks = [Path(x) for x in ev_out.mask_filenames]
        else:
            data_dir = Path(pipeline.config.datamanager.dataparser.data)
            ev_masks = [data_dir / "masks" / (p.stem + ".png") for p in ev_images]
        sdf = pipeline.sdf_object

        xs = (np.arange(RES, dtype=np.float32) + 0.5) / RES
        gx, gy = np.meshgrid(xs, xs)
        pos = np.stack([gx.ravel(), gy.ravel()], -1).astype(np.float32)
        pos_s = mi.Point2f(pos[:, 0], pos[:, 1])

        ious, recalls = [], []
        for idx in range(len(cameras)):
            sensor = pipeline.get_mi_sensor(cameras, idx, filter_type="box")
            ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s,
                                       mi.Point2f(0.5, 0.5), mi.Bool(True))
            pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
            hit = np.isfinite(np.asarray(pi.t))
            mask = cv2.imread(str(ev_masks[idx]), cv2.IMREAD_UNCHANGED)
            gt = cv2.resize(mask[..., 0], (RES, RES),
                            interpolation=cv2.INTER_NEAREST) > 128
            pred = hit.reshape(RES, RES)
            inter = (pred & gt).sum()
            union = (pred | gt).sum()
            ious.append(float(inter / max(union, 1)))
            recalls.append(float(inter / max(gt.sum(), 1)))
        out[tag] = {"step": int(step), "res": RES,
                    "iou_mean": float(np.mean(ious)), "iou_std": float(np.std(ious)),
                    "recall_mean": float(np.mean(recalls)),
                    "per_frame_iou": ious}
        print(tag, "step", step, "IoU %.4f +- %.4f recall %.4f"
              % (np.mean(ious), np.std(ious), np.mean(recalls)), flush=True)
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=2)
        del pipeline
        import torch
        torch.cuda.empty_cache()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
