"""§5.5 renderer.

--mode resp   raw 256-spp linear, foreground-masked, saved as float32 (GS host,
              the 32 calibration frames, seeds 2001/3001).
--mode eval   raw + exactly one OptiX denoise + the official metrics, both
              hosts, the 16 internal frames, seeds 1/1001.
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
OUT = r"D:/projPaperNew/results/head_capacity_55"
POSITIONS = [4, 15, 26, 37]
SPP = 256
SPP_BATCH = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["resp", "eval"], required=True)
    ap.add_argument("--host", default="gs")
    ap.add_argument("--light", required=True, help="light name (file stem)")
    ap.add_argument("--lightpath", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--frames", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    d = os.path.join(OUT, "resp" if args.mode == "resp" else "eval")
    os.makedirs(d, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_shell_eval  # noqa: F401
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    cfgp = CFG[args.host]
    cfg = yaml.load(open(cfgp, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(cfgp).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(args.lightpath)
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
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    if args.mode == "resp":
        q = json.load(open(os.path.join(OUT, "..", "head_radial_54", "q_calib_gs.json")))
        want = [q["frames"][k]["file"][:-4] for k in sorted(q["frames"], key=lambda x: int(x))]
    else:
        frames = []
        for g in sorted(set(rots)):
            js = [j for j in range(len(files)) if rots[j] == g]
            js.sort(key=lambda j: files[j])
            frames += [(g, js[p]) for p in POSITIONS]
        want = [files[j][:-4] for _, j in frames]
    if args.frames:
        keep = {x.strip() for x in args.frames.split(",")}
        want = [s for s in want if s in keep]
    rep = {"host": args.host, "light": args.light, "mode": args.mode, "spp": SPP,
           "spp_per_batch": SPP_BATCH, "seeds": seeds,
           "seed_sequences": {str(s): [s + i for i in range(SPP // SPP_BATCH)] for s in seeds},
           "frames": {}}
    store = {}
    for stem in want:
        j = stem2j[stem]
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
        rec = {"group": float(rots[j]), "file": stem, "seeds": {}}
        for seed in seeds:
            t0 = time.perf_counter()
            sensor = box_gen(j)
            rot.apply_sdf_scene(scene, idx)
            rot.apply_mi_sensor(sensor, idx)
            raw = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP_BATCH,
                                   power_of_two=False, seed=seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            prgb = np.asarray(raw, dtype=np.float32)[..., :3]
            if prgb.shape[:2] != (H, W):
                prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
            if args.mode == "resp":
                store[f"{stem}_{seed}"] = prgb[mask].astype(np.float32)
                wall = time.perf_counter() - t0
                rec["seeds"][str(seed)] = {"wall_s": wall}
                print(f"[resp {args.light}] {stem} {seed} wall {wall:.2f}s", flush=True)
            else:
                den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
                img = den(raw)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                pd = np.asarray(img, dtype=np.float32)[..., :3]
                if pd.shape[:2] != (H, W):
                    pd = cv2.resize(pd, (W, H), interpolation=cv2.INTER_AREA)
                out = {"rgb": torch.as_tensor(pd, dtype=torch.float32, device=pipeline.device)}
                try:
                    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
                    metrics, _ = pipeline.model.get_image_metrics_and_images(out, b2)
                    met = {k: float(v) for k, v in metrics.items()}
                except Exception as e:
                    met = {"error": repr(e)[:200]}

                def srgb(x):
                    x = np.clip(x, 0, 1)
                    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)
                dd = srgb(pd)[mask] - srgb(obs[..., :3])[mask]
                met["fg_srgb_psnr"] = float(10 * np.log10(1 / max(float(np.mean(dd * dd)), 1e-12)))
                met["fg_srgb_mae"] = float(np.abs(dd).mean())
                met["wall_s"] = float(wall)
                rec["seeds"][str(seed)] = met
                store[f"{stem}_{seed}_raw"] = prgb.astype(np.float16)
                store[f"{stem}_{seed}_den"] = pd.astype(np.float16)
                print(f"[eval {args.host} {args.light}] {stem} {seed} "
                      f"psnr={met.get('psnr', float('nan')):.4f} "
                      f"ssim={met.get('ssim', float('nan')):.5f} wall={wall:.2f}s", flush=True)
        rep["frames"][stem] = rec
    np.savez_compressed(os.path.join(d, f"{args.host}_{args.light}_lin.npz"), **store)
    if args.mode == "eval":
        for seed in seeds:
            rep.setdefault("mean", {})[str(seed)] = {
                "psnr": float(np.mean([r["seeds"][str(seed)].get("psnr", np.nan)
                                       for r in rep["frames"].values()]))}
        json.dump(rep, open(os.path.join(d, f"{args.host}_{args.light}.json"), "w"), indent=1)
    else:
        json.dump(rep, open(os.path.join(d, f"{args.light}.json"), "w"), indent=1)
    print(json.dumps(rep.get("mean", {}), indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
