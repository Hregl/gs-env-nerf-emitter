"""Reconcile §2.88's training-view scalar with Q1 gains at spp 8 vs 64.

Exactly reproduces the original near_controls gain formula on the same five
training images, seed 0, step-1999 object and initial near shell:
  g = sum_v,pixel mask * mean_rgb(P) * mean_rgb(GT)
      / sum_v,pixel mask * mean_rgb(P)^2
Also reports pooled linear RGB LS and per-view gains.  Runs at spp 8 (the
§2.88 control) and spp 64 (Q1), to quantify MC-sampling sensitivity.
"""
import json
import os

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
OUT = r"D:/projPaperNew/results/teapot_q1_gain_sweep/spp_reconcile.json"
VIEWS = (0, 1, 2, 3, 4)
SEED = 0
SPPS = (8, 64)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    cams = pipeline.datamanager.mi_train_dataset.cameras
    files = sorted(f for f in os.listdir(os.path.join(DATA, "images")) if f.endswith(".exr"))
    ck = torch.load(SHELL, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gs = GaussianEnv(*(ck[k].double().to(dev) for k in ("centers", "scales", "quats", "opacities", "sh")))
    idx = AngularIndex(gs, (0.0, 0.0, 0.0), float(ck["meta"]["radius"]), 0.6, support="sigma3")
    k = min(idx.k_bin, max(64, idx.k_req))
    env.set_gs(gs, QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                               fast_topk=True, candidate_k=k), float(pipeline.scene_scale), idx)
    print("init shell k", k, "checkpoint step 1999", flush=True)

    result = {"seed": SEED, "views": VIEWS, "spps": {}}
    for spp in SPPS:
        nums = {"gray": 0.0, "rgb": 0.0}; dens = {"gray": 0.0, "rgb": 0.0}
        per = []
        for v in VIEWS:
            sensor = pipeline.get_mi_sensor(cams, v)
            P = np.asarray(render_aggregate(scene, sensor=sensor, spp=spp,
                                             spp_per_batch=spp, seed=SEED))[..., :3].astype(np.float64)
            G = cv2.imread(os.path.join(DATA, "images", files[v]),
                            cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
            M = cv2.imread(os.path.join(DATA, "masks", files[v].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[..., 0] > 128
            p, g = P[M], G[M]
            py, gy = p.mean(1), g.mean(1)
            row = {"view": v, "mask_pixels": int(M.sum()),
                   "gray_ls": float((py * gy).sum() / max((py * py).sum(), 1e-12)),
                   "rgb_ls": float((p * g).sum() / max((p * p).sum(), 1e-12)),
                   "mean_ratio": float(g.mean() / max(p.mean(), 1e-12))}
            per.append(row)
            nums["gray"] += float((py * gy).sum()); dens["gray"] += float((py * py).sum())
            nums["rgb"] += float((p * g).sum()); dens["rgb"] += float((p * p).sum())
            print(f"spp {spp} view {v}: gray {row['gray_ls']:.6f}, rgb {row['rgb_ls']:.6f}, "
                  f"mean ratio {row['mean_ratio']:.4f}", flush=True)
        summary = {"pooled_gray_ls": nums["gray"] / dens["gray"],
                   "pooled_rgb_ls": nums["rgb"] / dens["rgb"],
                   "mean_per_view_gray_ls": float(np.mean([r["gray_ls"] for r in per])),
                   "mean_per_view_rgb_ls": float(np.mean([r["rgb_ls"] for r in per])),
                   "per_view": per}
        result["spps"][str(spp)] = summary
        print(f"spp {spp} pooled gray {summary['pooled_gray_ls']:.6f}, "
              f"rgb {summary['pooled_rgb_ls']:.6f}", flush=True)
    json.dump(result, open(OUT, "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
