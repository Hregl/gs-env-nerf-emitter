"""§5.0.2 native paired check: deployed entry (Q0) vs corrected entry (Q2).

Renders two internal frames of the frozen GS endpoint at 64 spp with the same
seed, once through head_gs_bounded_eval (Q0) and once through
head_gs_bounded_q2_eval (Q2, near Gaussians appended).  Debug-level only: it
checks that the foreground is unchanged (the object-side query is unaffected)
and measures how much the background lamp rendering changes.
"""
import importlib
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"
FRAMES = [int(x) for x in os.environ.get("ENTRYPAIR_FRAMES", "167").split(",")]
SPP = 64


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # Q0 patch
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    rep = {"step": int(step), "spp": SPP, "frames": {}}

    def render(j):
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=64,
                               power_of_two=False, seed=1, params=pipeline.params)
        return np.asarray(img, dtype=np.float32)[..., :3]

    for j in FRAMES:
        batch = dm.cached_train[j]
        obs = batch["image"].float().numpy(); H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        r0 = render(j)
        # switch the entry: Q2 patches gs_env.query.query_indexed again
        import head_gs_bounded_q2_eval  # noqa: F401
        r2 = render(j)
        fg0, fg2 = srgb(r0)[mask], srgb(r2)[mask]
        og = srgb(obs[..., :3])[mask]
        p0 = float(10 * np.log10(1 / max(float(np.mean((fg0 - og) ** 2)), 1e-12)))
        p2 = float(10 * np.log10(1 / max(float(np.mean((fg2 - og) ** 2)), 1e-12)))
        df = np.abs(fg2 - fg0)
        bg = ~mask
        db = np.abs(srgb(r2)[bg] - srgb(r0)[bg])
        lamp = bg & ((obs[..., :3] @ np.array([0.2126, 0.7152, 0.0722])) > 20)
        dl = np.abs(srgb(r2)[lamp] - srgb(r0)[lamp]) if lamp.any() else np.zeros(1)
        rep["frames"][pth.stem] = {
            "fg_psnr_q0": p0, "fg_psnr_q2": p2,
            "fg_diff_mean": float(df.mean()), "fg_diff_max": float(df.max()),
            "fg_px_changed_gt_1e-4": float((df.max(-1) > 1e-4).mean()),
            "bg_diff_mean": float(db.mean()), "bg_diff_max": float(db.max()),
            "lamp_px": int(lamp.sum()),
            "lamp_diff_mean": float(dl.mean()) if len(dl) else None,
            "lamp_diff_max": float(dl.max()) if len(dl) else None,
        }
        print(pth.stem, json.dumps(rep["frames"][pth.stem]), flush=True)
        np.savez_compressed(os.path.join(OUT, f"entrypair_{pth.stem}.npz"),
                            q0=r0, q2=r2, obs=obs, mask=mask)
    json.dump(rep, open(os.path.join(OUT, "entrypair.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
