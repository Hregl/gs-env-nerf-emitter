"""§5.4 §4: formal 256-spp scoring of the four lights on two frozen objects.

One process per (host, light); 16 internal frames x 2 start seeds.  Protocol:
512^2, 256 spp, spp_per_batch 64 (seeds seed+0..3, i.e. 1-4 and 1001-1004),
box filter, one plain OptiX denoise (denoise_no_gbuffer), eval_use_mask, the
official get_image_metrics_and_images on a cloned batch, plus the foreground
sRGB MAE.  The un-denoised linear RGB and masks are saved for the local
core/ring checks.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
OUT = r"D:/projPaperNew/results/head_radial_54"
POSITIONS = [4, 15, 26, 37]
SPP = 256
SPP_BATCH = 64


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", choices=["gs", "nerf"], required=True)
    ap.add_argument("--light", choices=["A", "B", "C", "L"], required=True)
    ap.add_argument("--seeds", default="1,1001")
    ap.add_argument("--frames", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(os.path.join(OUT, "eval"), exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_shell_eval  # noqa: F401  §5.3 backend
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    cfgp = CFG[args.host]
    cfg = yaml.load(open(cfgp, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(cfgp).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(os.path.join(OUT, "lights", f"{args.light}.pt"))
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type="box")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        frames += [(g, js[p]) for p in POSITIONS]
    if args.frames:
        want = {x.strip() for x in args.frames.split(",") if x.strip()}
        frames = [(g, j) for g, j in frames if files[j][:-4] in want]
    rep = {"host": args.host, "light": args.light, "spp": SPP,
           "spp_per_batch": SPP_BATCH, "seeds": seeds, "frames": {},
           "seed_sequences": {str(s): [s + i for i in range(SPP // SPP_BATCH)]
                              for s in seeds}}
    lin = {}
    linraw = {}
    for g, j in frames:
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        if "mask" not in batch:
            batch["mask"] = torch.as_tensor(mask[..., None].astype(np.float32),
                                            device=pipeline.device)
        rec = {"group": g, "file": pth.stem, "seeds": {}}
        for seed in seeds:
            t0 = time.perf_counter()
            sensor = box_gen(j)
            rot.apply_sdf_scene(scene, idx)
            rot.apply_mi_sensor(sensor, idx)
            raw = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP_BATCH,
                                   power_of_two=False, seed=seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            prgb_raw = np.asarray(raw, dtype=np.float32)[..., :3]
            den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
            img = den(raw)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            prgb = np.asarray(img, dtype=np.float32)[..., :3]
            if prgb_raw.shape[:2] != (H, W):
                prgb_raw = cv2.resize(prgb_raw, (W, H), interpolation=cv2.INTER_AREA)
            if prgb.shape[:2] != (H, W):
                prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
            out = {"rgb": torch.as_tensor(prgb, dtype=torch.float32, device=pipeline.device)}
            try:
                b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
                metrics, _ = pipeline.model.get_image_metrics_and_images(out, b2)
                met = {k: float(v) for k, v in metrics.items() if np.isscalar(float(v))}
            except Exception as e:
                met = {"error": repr(e)[:200]}
            d = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
            met["fg_srgb_psnr"] = float(10 * np.log10(1 / max(float(np.mean(d * d)), 1e-12)))
            met["fg_srgb_mae"] = float(np.abs(d).mean())
            met["wall_s"] = float(wall)
            rec["seeds"][str(seed)] = met
            lin[f"{pth.stem}_{seed}"] = prgb.astype(np.float16)
            linraw[f"{pth.stem}_{seed}"] = prgb_raw.astype(np.float16)
            print(f"[{args.host} {args.light}] {pth.stem} seed {seed} "
                  f"psnr={met.get('psnr', float('nan')):.4f} "
                  f"ssim={met.get('ssim', float('nan')):.5f} "
                  f"fg={met['fg_srgb_psnr']:.4f} wall={wall:.2f}s", flush=True)
        rep["frames"][pth.stem] = rec
    # summaries: per frame, both-seed mean; per seed, over frames
    for seed in seeds:
        ps = [r["seeds"][str(seed)].get("psnr") for r in rep["frames"].values()]
        fg = [r["seeds"][str(seed)]["fg_srgb_psnr"] for r in rep["frames"].values()]
        rep.setdefault("mean", {})[str(seed)] = {
            "psnr": float(np.nanmean(ps)), "fg_srgb_psnr": float(np.mean(fg)),
            "n": len(ps)}
    np.savez_compressed(os.path.join(OUT, "eval", f"lin_{args.host}_{args.light}.npz"),
                        **lin)
    np.savez_compressed(os.path.join(OUT, "eval", f"raw_{args.host}_{args.light}.npz"),
                        **linraw)
    json.dump(rep, open(os.path.join(OUT, "eval", f"{args.host}_{args.light}.json"), "w"),
              indent=1)
    print(json.dumps(rep["mean"], indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
