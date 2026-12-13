"""§4.84 reference: the complete Teapot NeRF endpoint on the §4.81 four cameras.

Same lythwood environment, entry, filter and scoring as the GS A cell; the
object is the NeRF endpoint (step-2010) with its own geometry and materials.
"""
import argparse, json, os
import cv2
import numpy as np
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml"
RUN = "teapot-unirough-0.2_bedroom_v2"
STEP = 2010
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_lythwood"
OUT = r"D:/projPaperNew/results/teapot_rough_83"
CAMERAS = [0, 6, 12, 18]
SEEDS = (0, 1)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=256)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = None
    cfg.output_dir = Path(REPO) / "outputs" / "synthetic"
    cfg.experiment_name = RUN
    cfg.method_name = "sdf-nerfacto"
    cfg.timestamp = "v1"
    cfg.load_step = STEP
    cfg.pipeline.emitter_xml_path = Path(XML).resolve()
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.test_data = Path(REPO) / DATA
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    cams = pipeline.datamanager.eval_dataset.cameras
    print("loaded step", step, flush=True)
    rep = {"step": int(step), "spp": args.spp, "run": RUN, "cams": {}}
    for ci in CAMERAS:
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        m = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        exr = cv2.imread(os.path.join(REPO, DATA, "images", f"{ci:04d}.exr"),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        rec = {"psnr": [], "mae": []}
        for s in SEEDS:
            img = render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=128,
                                   power_of_two=False, seed=s, params=pipeline.params)
            prgb = np.asarray(img, dtype=np.float32)[..., :3]
            if prgb.shape[:2] != m.shape[:2]:
                prgb = cv2.resize(prgb, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
            d = (srgb(prgb) - srgb(exr))[m]
            rec["psnr"].append(float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))))
            rec["mae"].append(float(np.mean(np.abs(d))))
        rep["cams"][f"{ci:04d}"] = rec
        print(ci, "nerf psnr", [round(x, 3) for x in rec["psnr"]],
              "mae", [round(x, 5) for x in rec["mae"]], flush=True)
    rep["mean_psnr"] = float(np.mean([np.mean(r["psnr"]) for r in rep["cams"].values()]))
    rep["mean_mae"] = float(np.mean([np.mean(r["mae"]) for r in rep["cams"].values()]))
    print("nerf mean", rep["mean_psnr"], rep["mean_mae"], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "nerf_ref84.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
