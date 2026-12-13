"""Task 1 (this round): three paired forward images on held-out Teapot views.

Fix the reconstructed NeRF Teapot (SDF / base colour / roughness at step
2319) and render the same held-out cameras with three incident-light queries:

  teacher  - the frozen NeRF emitter (pipeline default)
  shell    - the centre GS shell (gs3) through the same GT-masked camera
  probe    - the K=12 probe prototype sampled from the teacher

Same camera, same background handling, same sampling seed; only the surface
shading light changes.  Outputs the foreground error vs the observation, the
probe-vs-teacher image error, and a highlight comparison (top-1% teacher
luminance pixels).

Usage: python experiments/teapot_three_lights.py
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
GS3 = r"D:/projPaperNew/results/teapot_env_gs3.pt"
import sys
VIEWS = (19, 89, 179)
KP = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SIGSCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
SPP = 16
OUT = r"D:/projPaperNew/results/teapot_three_lights"


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    os.makedirs(OUT, exist_ok=True)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    s = float(pipeline.scene_scale)
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query

    # centre shell
    dsh = torch.load(GS3, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shell = GaussianEnv(*(dsh[k].double().to(dev) for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
    qcfg = QueryConfig(max_depth=3, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=128)
    idx = AngularIndex(shell, (0.0, 0.0, 0.0), 10.0, 0.6, support="sigma3")

    # probe light: k-means probes on the GT surface (training half), teacher tables
    from teapot_probe_prototype import read_vertices
    from probe_light import build_from_teacher
    v = read_vertices(r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply")
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(v))
    fit_v = v[perm[: len(v) // 2]]
    from scipy.cluster.vq import kmeans2
    cen, _ = kmeans2(fit_v, KP, minit="++", seed=0)
    w2c = env.world_transform().inverse()
    probe = build_from_teacher(env, w2c, s, cen, ndir=1024)
    probe.sigma *= SIGSCALE

    cams = pipeline.datamanager.mi_train_dataset.cameras
    report = {"views": list(VIEWS), "spp": SPP, "per_view": {}}
    for view in VIEWS:
        sensor = pipeline.get_mi_sensor(cams, view)
        obs = cv2.imread(os.path.join(DATA, "images", f"{view:04d}.exr"),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        m = cv2.imread(os.path.join(DATA, "masks", f"{view:04d}.png"),
                       cv2.IMREAD_UNCHANGED)[..., 0] > 128
        imgs = {}
        for mode in ("teacher", "shell", "probe"):
            if mode == "teacher":
                env.gs_env = None
            elif mode == "shell":
                env.set_gs(shell, qcfg, s, idx)
            else:
                env.set_gs(probe, qcfg, s, None)
            img = render_aggregate(scene, sensor=sensor, spp=SPP,
                                   spp_per_batch=SPP, seed=0)
            arr = np.asarray(img)[..., :3].astype(np.float64)
            imgs[mode] = arr
            mi.util.write_bitmap(os.path.join(OUT, f"{view:04d}_{mode}.exr"),
                                 mi.Bitmap(img))
        env.gs_env = None
        def fg_mae(a):
            return float(np.abs(a[m] - obs[m]).mean())
        row = {k: fg_mae(imgs[k]) for k in imgs}
        row["probe_vs_teacher"] = float(np.abs(imgs["probe"][m] - imgs["teacher"][m]).mean())
        row["shell_vs_teacher"] = float(np.abs(imgs["shell"][m] - imgs["teacher"][m]).mean())
        # highlight comparison on the top 1% teacher-luminance pixels
        lum = imgs["teacher"].mean(-1)
        thr = np.percentile(lum[m], 99.0)
        hm = m & (lum >= thr)
        row["highlight_n"] = int(hm.sum())
        row["highlight_mean"] = {k: float(imgs[k][hm].mean()) for k in imgs}
        # highlight position: centroid of the top-1% region per mode
        for k in imgs:
            lk = imgs[k].mean(-1)
            hk = m & (lk >= np.percentile(lk[m], 99.0))
            ys, xs = np.nonzero(hk)
            row[f"highlight_centroid_{k}"] = [float(xs.mean()), float(ys.mean())]
        report["per_view"][str(view)] = row
        print(f"view {view}: fgMAE teacher {row['teacher']:.4f} shell {row['shell']:.4f} "
              f"probe {row['probe']:.4f} | probe-teacher {row['probe_vs_teacher']:.4f} "
              f"shell-teacher {row['shell_vs_teacher']:.4f}")
        print(f"  highlight mean t/s/p {np.round([row['highlight_mean'][k] for k in ('teacher','shell','probe')],3)}"
              f" | centroids t {np.round(row['highlight_centroid_teacher'],0)} "
              f"s {np.round(row['highlight_centroid_shell'],0)} p {np.round(row['highlight_centroid_probe'],0)}")
    report["K"]=KP; report["sigma_scale"]=SIGSCALE
    json.dump(report, open(rf"D:/projPaperNew/results/teapot_three_lights_K{KP}_s{SIGSCALE}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
