"""§4.76 Teapot quality-vs-wall-clock curve.

Renders the 16 internal frames at the formal 256 spp + denoise protocol for
one checkpoint of the original GS Teapot trajectory (u160/u250/u320), with
the original light fixed, and scores the official foreground PSNR and the
sRGB foreground MAE.
"""
import argparse, json, os, sys
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
RUN = "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
CFG = REPO + f"/outputs/synthetic/{RUN}/sdf-nerfacto/v1/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
OUT = r"D:/projPaperNew/results/teapot_curve_76"
POSITIONS = [4, 15, 26, 37]


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--load-dir", default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    cfg = yaml.load(open(args.config, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(args.config)) / "nerfstudio_models"
    cfg.load_step = args.step
    if args.load_dir:
        cfg.load_dir = None
        cfg.output_dir = Path(REPO) / "outputs" / "synthetic"
        cfg.experiment_name = args.load_dir
        cfg.method_name = "sdf-nerfacto"
        cfg.timestamp = "v1"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type='box')
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    if rot is not None:
        rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    else:
        rots = [0.0] * len(files)
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        frames += [(g, j) for j in js if j in val]
    seen = set(); fr = []
    for g, j in frames:
        if j not in seen:
            seen.add(j); fr.append((g, j))
    frames = fr
    if args.limit:
        frames = frames[:args.limit]
    rep = {"tag": args.tag, "step": int(step), "spp": 256, "frames": {}}
    print(f"[{args.tag}] step {step} frames {[files[j] for _, j in frames]}", flush=True)
    for g, j in frames:
        sensor = box_gen(j)
        if rot is not None:
            rot.apply_mi_sensor(sensor, int(dm.cached_train[j].get("image_idx", j)))
            rot.apply_sdf_scene(scene, int(dm.cached_train[j].get("image_idx", j)))
        batch = dm.cached_train[j]
        obs = batch["image"].float().numpy(); H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        if "mask" not in batch:
            batch["mask"] = torch.as_tensor(mask[..., None].astype(np.float32), device=pipeline.device)
        img = render_aggregate(scene, sensor=sensor, spp=256, spp_per_batch=64,
                               power_of_two=False, seed=1, denoise_no_gbuffer=True,
                               params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        if prgb.shape[:2] != (H, W):
            prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
        b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = {"rgb": torch.as_tensor(prgb, dtype=torch.float32, device=pipeline.device)}
        metrics, _ = pipeline.model.get_image_metrics_and_images(out, b2)
        d = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
        mae = float(np.mean(np.abs(d)))
        rep["frames"][pth.stem] = {"group": g, "official_psnr": float(metrics["psnr"]), "mae": mae}
        print(pth.stem, "psnr %.4f mae %.5f" % (float(metrics["psnr"]), mae), flush=True)
    ps = [r["official_psnr"] for r in rep["frames"].values()]
    ms = [r["mae"] for r in rep["frames"].values()]
    rep["aggregate"] = {"psnr_mean": float(np.mean(ps)), "mae_mean": float(np.mean(ms)), "n": len(ps)}
    json.dump(rep, open(os.path.join(OUT, f"{args.tag}.json"), "w"), indent=2)
    print(json.dumps(rep["aggregate"]))
    print("DONE")


if __name__ == "__main__":
    main()
