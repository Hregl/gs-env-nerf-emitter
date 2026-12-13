"""Score saved novel-view EXRs with the official foreground metric.

The 20 held-out frames are rendered by `render.py eval` at 256 spp with the
OptiX denoiser and written as linear EXRs.  This script reloads the run's
config (no rendering), pairs each EXR with the eval dataloader batch by file
name, feeds the EXR as the predicted linear radiance to
NerfactoModel.get_image_metrics_and_images (linear_to_srgb + clamp on GT,
foreground mask), and averages PSNR/SSIM/LPIPS over the frames.

Usage:
  python experiments/exr_novel_metric.py --config <run>/config.yml \
      --exr-dir results/hotdog_train/novel256 --out results/hotdog_train/novel256/official.json
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exr-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-step", type=int, default=None)
    args = ap.parse_args()

    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup

    cfg = yaml.load(open(args.config, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(args.config).parent / "nerfstudio_models"
    if args.load_step is not None:
        cfg.load_step = args.load_step
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")

    dm = pipeline.datamanager
    eval_files = [os.path.basename(str(x)) for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    batches = {int(b["image_idx"]): b for _, b in dm.fixed_indices_eval_dataloader}

    rows = []
    for k, name in enumerate(eval_files):
        stem = os.path.splitext(name)[0]
        path = os.path.join(args.exr_dir, stem + ".exr")
        pred = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if pred is None:
            raise FileNotFoundError(path)
        pred = pred[..., :3][..., ::-1].astype(np.float32)  # BGR -> RGB (EXRs are linear)
        out = {"rgb": torch.as_tensor(pred, dtype=torch.float32, device=pipeline.device)}
        m, _ = pipeline.model.get_image_metrics_and_images(out, batches[k])
        rows.append({"file": name, "psnr": float(m["psnr"]),
                     "ssim": float(m["ssim"]), "lpips": float(m["lpips"])})
        print(name, {kk: round(vv, 4) for kk, vv in rows[-1].items() if kk != "file"}, flush=True)

    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "lpips")}
    rep = {"files": eval_files, "per_frame": rows, "mean": mean,
           "provenance": {"config": os.path.abspath(args.config),
                          "exr_dir": os.path.abspath(args.exr_dir),
                          "n_frames": len(rows),
                          "metric": "NerfactoModel.get_image_metrics_and_images, eval_use_mask=True"}}
    json.dump(rep, open(args.out, "w"), indent=2)
    print("MEAN", {k: round(v, 4) for k, v in mean.items()}, flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
