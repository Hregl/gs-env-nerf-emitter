"""§4.83 Teapot roughness control: learned 0.3097 vs truth 0.2.

Four lythwood cameras, 256 spp, seeds 0/1.  Reports the official foreground
PSNR/MAE and the srgb error on the top-10%-observed-luminance mask and on
the rest of the foreground.
"""
import argparse, json, os
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml"
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_lythwood"
OUT = r"D:/projPaperNew/results/teapot_rough_83"
CAMERAS = [0, 6, 12, 18]
SEEDS = (0, 1)
RKEY = "principled-bsdf.roughness.volume.data"
GT_ROUGH = 0.2
BRIGHT_FRAC = 0.10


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
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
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
    params = mi.traverse(scene)
    r_own = np.asarray(params[RKEY], dtype=np.float32).copy()
    print("learned roughness", float(r_own.reshape(-1)[0]), flush=True)
    # hit-point roughness readback (constant volume)
    sdf_obj = pipeline.sdf_object
    yy, xx = np.mgrid[0:512, 0:512]
    pos = np.stack([((xx.ravel() + .5) / 512), ((yy.ravel() + .5) / 512)], -1).astype(np.float32)
    pos_s = mi.Point2f(pos[:, 0], pos[:, 1]); center = mi.Point2f(0.5, 0.5)
    hp = []
    for ci in CAMERAS:
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s, center, mi.Bool(True))
        pi = sdf_obj.ray_intersect_preliminary(ray, active=mi.Bool(True))
        t = np.asarray(pi.t).reshape(512, 512)
        hit = np.isfinite(t) & (t > 0)
        si = sdf_obj.compute_surface_interaction(ray, pi.t)
        Ph = np.asarray(si.p).reshape(512, 512, 3)[hit].astype(np.float64)
        m = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        hp.append(Ph[m[hit]])
    hp = np.concatenate(hp, 0)
    rep = {"step": int(step), "spp": args.spp, "learned_roughness": float(r_own.reshape(-1)[0]),
           "gt_roughness": GT_ROUGH, "bright_frac": BRIGHT_FRAC, "cells": {}}
    rep["hit_rough_p10_med_p90"] = [float(np.percentile(r_own.reshape(-1)[0], q)) for q in (10, 50, 90)]
    for name, val in (("A", None), ("B", GT_ROUGH)):
        if val is None:
            params[RKEY] = mi.TensorXf(r_own)
        else:
            params[RKEY] = mi.TensorXf(np.full_like(r_own, val))
        params.update()
        got = float(np.asarray(params[RKEY]).reshape(-1)[0])
        print(name, "roughness applied", got, flush=True)
        rep["cells"][name] = {"roughness": got, "cams": {}}
        for ci in CAMERAS:
            sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
            m = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127
            exr = cv2.imread(os.path.join(REPO, DATA, "images", f"{ci:04d}.exr"),
                             cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
            lum = exr @ np.array([0.2126, 0.7152, 0.0722])
            fg = lum[m]
            thr = np.quantile(fg, 1.0 - BRIGHT_FRAC)
            bright = m & (lum >= thr)
            rest = m & ~bright
            rec = {"psnr": [], "mae": [], "bright_mae": [], "rest_mae": []}
            for s in SEEDS:
                img = render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=128,
                                       power_of_two=False, seed=s, params=pipeline.params)
                prgb = np.asarray(img, dtype=np.float32)[..., :3]
                if prgb.shape[:2] != m.shape[:2]:
                    prgb = cv2.resize(prgb, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
                d = srgb(prgb) - srgb(exr)
                dd = d[m]
                rec["psnr"].append(float(10 * np.log10(1.0 / max(float(np.mean(dd * dd)), 1e-12))))
                rec["mae"].append(float(np.mean(np.abs(dd))))
                rec["bright_mae"].append(float(np.abs(d[bright]).mean()))
                rec["rest_mae"].append(float(np.abs(d[rest]).mean()))
            rep["cells"][name]["cams"][f"{ci:04d}"] = rec
            print(name, ci, "psnr", [round(x, 3) for x in rec["psnr"]],
                  "bright", [round(x, 5) for x in rec["bright_mae"]], flush=True)
    params[RKEY] = mi.TensorXf(r_own); params.update()
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "rough83.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
