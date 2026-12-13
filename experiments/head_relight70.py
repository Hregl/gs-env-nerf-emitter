"""§4.70 primary readout: the common-environment (lythwood) relight PSNR.

The §4.50/4.51 relight entry: the lythwood XML, the four relight cameras
0000/0006/0012/0018, 256 spp, box filter, foreground PSNR/MAE on the GT
masks.  Runs for the pre-update endpoint, the A arm and the B arm.
"""
import argparse, json, os, sys, time
import cv2
import numpy as np
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/head_in_lythwood"
OUT = r"D:/projPaperNew/results/head_relight70"
CAMERAS = [0, 6, 12, 18]
SPP = 256
N = 512


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--experiment", required=True, help="run dir name under outputs/synthetic")
    ap.add_argument("--load-step", type=int, required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    t0 = time.time()
    cfg = yaml.load(open(args.config, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.output_dir = Path(REPO) / "outputs" / "synthetic"
    cfg.experiment_name = args.experiment
    cfg.method_name = "sdf-nerfacto"
    cfg.timestamp = "v1"
    cfg.load_step = args.load_step
    cfg.pipeline.emitter_xml_path = Path(XML).resolve()
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.test_data = Path(DATA).resolve()
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    cams = pipeline.datamanager.eval_dataset.cameras
    print(f"[{args.tag}] step {step} cameras {CAMERAS}", flush=True)
    rep = {"tag": args.tag, "step": int(step), "spp": SPP, "cameras": {}}
    for ci in CAMERAS:
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                               power_of_two=False, seed=0, params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        mp = Path(REPO) / DATA / "masks" / f"{ci:04d}.png"
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        mask = m > 127
        exr = cv2.imread(str(Path(REPO) / DATA / "images" / f"{ci:04d}.exr"),
                         cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64)
        H, W = mask.shape
        if prgb.shape[:2] != (H, W):
            prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
        d = srgb(prgb)[mask] - srgb(exr[..., :3])[mask]
        rep["cameras"][f"{ci:04d}"] = {
            "fg_psnr": float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))),
            "fg_mae": float(np.mean(np.abs(d))), "n_px": int(mask.sum())}
        print(f"{args.tag} cam {ci:04d} fg {rep['cameras'][f'{ci:04d}']['fg_psnr']:.4f} "
              f"mae {rep['cameras'][f'{ci:04d}']['fg_mae']:.5f}", flush=True)
    rep["aggregate"] = {"fg_psnr_mean": float(np.mean([c["fg_psnr"] for c in rep["cameras"].values()])),
                        "fg_mae_mean": float(np.mean([c["fg_mae"] for c in rep["cameras"].values()])),
                        "wall_s": time.time() - t0}
    json.dump(rep, open(os.path.join(OUT, f"{args.tag}.json"), "w"), indent=2)
    print(json.dumps(rep["aggregate"], indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
