"""§4.81 Teapot four-cell base-colour decomposition (zero training).

Cells at the GS surface points, per channel:
  A = GS albedo (identity closure)
  B = GS albedo x (mean_nerf / mean_gs)          (global scale only)
  C = transferred NeRF albedo x (mean_gs / mean_nerf)  (spatial only)
  D = transferred NeRF albedo                    (full swap)
Rendered at the four lythwood cameras, 256 spp, seeds 0/1, on the GS u320
geometry with roughness and environment fixed.
"""
import argparse, json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG_GS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml"
CK_GS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt"
CK_NERF = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/nerfstudio_models/step-000002010.ckpt"
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_lythwood"
OUT = r"D:/projPaperNew/results/teapot_decomp_81"
CAMERAS = [0, 6, 12, 18]
SPP = 256
SEEDS = (0, 1)
BAND = 0.02
TOL = 5e-3
KEY = "principled-bsdf.base_color.volume.data"
W = np.array([0.2126, 0.7152, 0.0722])


def eval_vol(vol, P, n):
    q = np.stack([P[:, 2] * n - 0.5, P[:, 1] * n - 0.5, P[:, 0] * n - 0.5], 1)
    if vol.ndim == 3:
        return ndimage.map_coordinates(vol, q.T, order=1, mode="nearest")
    return np.stack([ndimage.map_coordinates(vol[..., c], q.T, order=1, mode="nearest")
                     for c in range(vol.shape[-1])], -1)


def grad_sdf(sdf, P, n):
    g = np.zeros_like(P)
    h = 0.5 / n
    for i in range(3):
        e = np.zeros(3, np.float32); e[i] = h
        g[:, i] = (eval_vol(sdf, P + e, n) - eval_vol(sdf, P - e, n)) / (2 * h)
    return g


def project(sdf, P, n, iters=4):
    p = P.copy()
    for _ in range(iters):
        d = eval_vol(sdf, p, n)
        g = grad_sdf(sdf, p, n)
        g2 = (g * g).sum(1)
        p = p - np.where(g2 > 1e-12, d / np.maximum(g2, 1e-12), 0.0)[:, None] * g
    return p, np.abs(eval_vol(sdf, p, n)), np.linalg.norm(p - P, axis=1)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)["pipeline"]
    sdf = np.asarray(ck["SamplingIntegrator.sdf.data"], dtype=np.float32)[..., 0]
    alb = np.asarray(ck[KEY], dtype=np.float32)
    return sdf, alb


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=SPP)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sdf_g, alb_g = load(CK_GS)
    sdf_n, alb_n = load(CK_NERF)
    ng, nn = sdf_g.shape[0], sdf_n.shape[0]
    print("gs", sdf_g.shape, alb_g.shape, "nerf", sdf_n.shape, alb_n.shape, flush=True)
    # surface band of the GS geometry
    ii, jj, kk = np.nonzero(np.abs(sdf_g) < BAND)
    P = np.stack([(kk + 0.5) / ng, (jj + 0.5) / ng, (ii + 0.5) / ng], 1).astype(np.float32)
    pn, res, disp = project(sdf_n, P, nn)
    ok = (res < TOL) & (disp < 0.05)
    g_pts = eval_vol(alb_g, P[ok], ng)
    n_pts = eval_vol(alb_n, pn[ok], nn)
    mean_g = g_pts.mean(0); mean_n = n_pts.mean(0)
    print("band", len(P), "valid", int(ok.sum()), "mean_gs", np.round(mean_g, 4),
          "mean_nerf", np.round(mean_n, 4), flush=True)
    # transferred NeRF albedo on the GS grid
    cross = alb_g.copy()
    cross[ii[ok], jj[ok], kk[ok]] = n_pts.astype(np.float32)
    gain_b = (mean_n / mean_g).astype(np.float32)
    gain_c = (mean_g / mean_n).astype(np.float32)
    cells = {"A": alb_g, "B": (alb_g * gain_b).astype(np.float32),
             "C": (cross * gain_c).astype(np.float32), "D": cross}
    # scene
    cfg = yaml.load(open(CFG_GS, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG_GS)) / "nerfstudio_models"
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
    alb_own = np.asarray(params[KEY], dtype=np.float32).copy()
    os.makedirs(OUT, exist_ok=True)
    rep = {"step": int(step), "spp": args.spp, "mean_gs": mean_g.tolist(),
           "mean_nerf": mean_n.tolist(), "gain_b": gain_b.tolist(),
           "gain_c": gain_c.tolist(), "valid": int(ok.sum()), "band": int(len(P)),
           "cells": {}}
    for name, vol in cells.items():
        params[KEY] = mi.TensorXf(vol); params.update()
        rep["cells"][name] = {}
        for ci in CAMERAS:
            sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
            m = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127
            exr = cv2.imread(os.path.join(REPO, DATA, "images", f"{ci:04d}.exr"),
                             cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
            scores = []
            for s in SEEDS:
                img = render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=128,
                                       power_of_two=False, seed=s, params=pipeline.params)
                prgb = np.asarray(img, dtype=np.float32)[..., :3]
                if prgb.shape[:2] != m.shape[:2]:
                    prgb = cv2.resize(prgb, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
                d = srgb(prgb)[m] - srgb(exr)[m]
                scores.append((10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12)),
                               float(np.mean(np.abs(d)))))
            rep["cells"][name][f"{ci:04d}"] = {"psnr": [float(x[0]) for x in scores],
                                               "mae": [float(x[1]) for x in scores]}
            print(name, ci, "psnr", [round(x[0], 3) for x in scores], flush=True)
        params[KEY] = mi.TensorXf(alb_own); params.update()
    json.dump(rep, open(os.path.join(OUT, "cells81.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
