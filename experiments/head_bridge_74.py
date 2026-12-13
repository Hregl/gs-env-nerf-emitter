"""§4.74 protocol bridge: same 16 internal frames, 64 spp vs the formal
256 spp + denoise protocol, original light vs the §4.69 candidate light.

Scores with the official foreground metric (get_image_metrics_and_images,
eval_use_mask) and, for the replay, the §4.69 sRGB foreground PSNR.
"""
import argparse, json, os
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
OUT = r"D:/projPaperNew/results/head_bridge_74"
POSITIONS = [4, 15, 26, 37]
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--load-dir", default=None)
    ap.add_argument("--load-step", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    if r"D:/projPaperNew/tools" not in __import__("sys").path:
        __import__("sys").path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa  §4.49 boundary entry
    cfg = yaml.load(open(args.config, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(args.config)) / "nerfstudio_models"
    if args.load_dir:
        cfg.output_dir = Path(REPO) / "outputs" / "synthetic"
        cfg.experiment_name = args.load_dir
        cfg.method_name = "sdf-nerfacto"
        cfg.timestamp = "v1"
    if args.load_step:
        cfg.load_step = args.load_step
    cfg.pipeline.gs_env_checkpoint = Path(args.light)
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type='box')
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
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
    rep = {"tag": args.tag, "light": args.light, "step": int(step), "frames": {}}
    print(f"[{args.tag}] step {step} frames {[files[j] for _, j in frames]}", flush=True)
    for g, j in frames:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy(); H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        if "mask" not in batch:
            batch["mask"] = torch.as_tensor(mask[..., None].astype(np.float32), device=pipeline.device)
        rec = {"group": g, "file": pth.name, "n_px": int(mask.sum())}
        for proto, spp, den in (("64", 64, False), ("256", 256, True)):
            if den:
                sensor_p = box_gen(j)
                rot.apply_mi_sensor(sensor_p, idx)
                img = render_aggregate(scene, sensor=sensor_p, spp=spp, spp_per_batch=64,
                                       power_of_two=False, seed=1, denoise_no_gbuffer=True,
                                       params=pipeline.params)
            else:
                img = render_aggregate(scene, sensor=sensor, spp=spp, spp_per_batch=64,
                                       power_of_two=False, seed=1, params=pipeline.params)
            prgb = np.asarray(img, dtype=np.float32)[..., :3]
            if prgb.shape[:2] != (H, W):
                prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
            d = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
            fg = float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12)))
            out = {"rgb": torch.as_tensor(prgb, dtype=torch.float32, device=pipeline.device)}
            try:
                b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
                metrics, _ = pipeline.model.get_image_metrics_and_images(out, b2)
                off = float(metrics["psnr"])
            except Exception as e:
                off = None
                print("metric fail", repr(e)[:160], flush=True)
            rec[proto] = {"fg_srgb_psnr": fg, "official_psnr": off}
        rep["frames"][pth.stem] = rec
        print(pth.stem, {p: (round(rec[p]["fg_srgb_psnr"], 3),
                             None if rec[p]["official_psnr"] is None else round(rec[p]["official_psnr"], 3))
                         for p in ("64", "256")}, flush=True)
    for p in ("64", "256"):
        rep[f"mean_{p}"] = {"fg_srgb": float(np.mean([r[p]["fg_srgb_psnr"] for r in rep["frames"].values()])),
                            "official": float(np.mean([r[p]["official_psnr"] for r in rep["frames"].values()
                                                       if r[p]["official_psnr"] is not None]))}
    json.dump(rep, open(os.path.join(OUT, f"{args.tag}.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("mean_64", "mean_256")}, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
