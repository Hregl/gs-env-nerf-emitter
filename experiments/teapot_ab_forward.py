"""§3.1 A/B forward table (A arm only when no Gaussian passes depth validation).

Frozen step-1999 object; fixed-radius near shell A (r = 1.5 GL, 4,608
Gaussians, GT-map initialised).  For every held-out view and two render seeds
we report

  background HDR MAE   linear mean-RGB |pred - obs| over pixels outside the mask
  foreground PSNR      official sRGB PSNR (NerfactoModel.get_image_metrics_and_images,
                       eval_use_mask=True)
  highlight MAE        linear mean-RGB MAE on a fixed highlight mask built from
                       the A arm at spp 64, independent seed 999 (99th percentile
                       of the foreground luminance)

Light B (background Gaussians moved to measured depths) is not built: the depth
check accepts zero Gaussians because no 3D position reproduces the observed
bright components on held-out views (§3.1 depth table).  The brightness-matching
step (and the raw-vs-matched B rows) is therefore not applicable; the A rows
below are the reference the depth-localised branch would need to beat.

Usage: python experiments/teapot_ab_forward.py [n_views] [spp]
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
SHELL_A = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
OUT = r"D:/projPaperNew/results/teapot_ab_forward"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SPP = int(sys.argv[2]) if len(sys.argv) > 2 else 64
SEEDS = (0, 12345)
MASK_SEED, MASK_SPP = 999, 64


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from emitters.vMF import VonMisesFisherEmitter
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS)
    cfg.load_step = 1999
    cfg.pipeline.env_map_path = None
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    t0 = time.time()
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    cams = pipeline.datamanager.eval_dataset.cameras
    dm = pipeline.datamanager
    ed = dm.eval_dataset
    eval_files = [os.path.basename(str(x)) for x in ed._dataparser_outputs.image_filenames]
    test_ids = list(range(len(eval_files)))[:N]
    print("eval files", eval_files[:N], flush=True)

    ck = torch.load(SHELL_A, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    radius = float(ck["meta"]["radius"]) if ck.get("meta") else 1.5
    idx = AngularIndex(gs, (0.0, 0.0, 0.0), radius, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(idx.k_bin, max(64, idx.k_req)))
    env.set_gs(gs, qcfg, s, idx)
    print(f"shell A {os.path.basename(SHELL_A)} n={int(gs.centers.shape[0])} r={radius} "
          f"k={qcfg.candidate_k} setup {time.time()-t0:.1f}s", flush=True)

    def render(sensor, spp, seed):
        return np.asarray(render_aggregate(scene, sensor=sensor, spp=spp,
                                           spp_per_batch=spp, seed=seed))[..., :3].astype(np.float32)

    def obs_of(tid):
        name = eval_files[tid]
        o = cv2.imread(os.path.join(DATA, "images", name),
                       cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[..., 0] > 128
        return o, m

    batches = {}
    for _, b in dm.fixed_indices_eval_dataloader:
        batches[int(b["image_idx"])] = b

    def official_psnr(pred, batch):
        out = {"rgb": torch.as_tensor(pred, dtype=torch.float32, device=pipeline.device)}
        m, _ = pipeline.model.get_image_metrics_and_images(out, batch)
        return float(m["psnr"])

    # fixed highlight mask from the A arm at spp 64, independent seed 999
    masks = {}
    t_m = time.time()
    for k, tid in enumerate(test_ids):
        sensor = pipeline.get_mi_sensor(cams, k)
        T = render(sensor, MASK_SPP, MASK_SEED)
        o, m = obs_of(tid)
        thr = np.percentile(T.mean(-1)[m], 99.0)
        masks[k] = {"obs": o, "mask": m, "hm": m & (T.mean(-1) >= thr)}
        np.save(os.path.join(OUT, os.path.splitext(eval_files[tid])[0] + "_teacher.npy"), T)
    t_mask = time.time() - t_m
    print(f"highlight masks {len(test_ids)} views {t_mask:.1f}s", flush=True)

    rep = {"shell_A": os.path.abspath(SHELL_A), "n_gaussians": int(gs.centers.shape[0]),
           "radius": radius, "spp": SPP, "seeds": list(SEEDS),
           "mask_seed": MASK_SEED, "mask_spp": MASK_SPP,
           "test_ids": test_ids, "round": "3.1", "light_B": None,
           "timing_s": {"setup": t0 and float(time.time() - t0), "mask_build": t_mask},
           "views": {}}
    for seed in SEEDS:
        t_r = time.time()
        for k, tid in enumerate(test_ids):
            sensor = pipeline.get_mi_sensor(cams, k)
            im = render(sensor, SPP, seed)
            np.save(os.path.join(OUT, os.path.splitext(eval_files[tid])[0] + f"_a_s{seed}.npy"), im)
            d = masks[k]
            bg = ~d["mask"]
            row = {
                "bg_mae": float(np.abs(im[bg].mean(-1) - d["obs"][bg].mean(-1)).mean()),
                "fg_mae": float(np.abs(im[d["mask"]] - d["obs"][d["mask"]]).mean()),
                "hl_mae": float(np.abs(im[d["hm"]] - d["obs"][d["hm"]]).mean()),
                "fg_psnr": official_psnr(im, batches[k]),
                "bg_mean_pred": float(im[bg].mean()),
                "bg_mean_obs": float(d["obs"][bg].mean()),
                "fg_mean_pred": float(im[d["mask"]].mean()),
                "n_bg": int(bg.sum()), "n_fg": int(d["mask"].sum()), "n_hl": int(d["hm"].sum()),
            }
            rep["views"].setdefault(str(seed), {})[eval_files[tid]] = row
            print(f"seed {seed} {eval_files[tid]}: bg MAE {row['bg_mae']:.3f} "
                  f"fg PSNR {row['fg_psnr']:.2f} hl MAE {row['hl_mae']:.3f} "
                  f"fg MAE {row['fg_mae']:.3f}", flush=True)
        print(f"seed {seed} render wall clock {time.time()-t_r:.1f}s", flush=True)
        rep["timing_s"][f"render_seed_{seed}"] = float(time.time() - t_r)

    for seed in SEEDS:
        rows = rep["views"][str(seed)]
        rep[f"mean_{seed}"] = {
            "bg_mae": float(np.mean([r["bg_mae"] for r in rows.values()])),
            "fg_psnr": float(np.mean([r["fg_psnr"] for r in rows.values()])),
            "hl_mae": float(np.mean([r["hl_mae"] for r in rows.values()])),
            "fg_mae": float(np.mean([r["fg_mae"] for r in rows.values()])),
        }
        print(f"MEAN seed {seed}: bg HDR MAE {rep[f'mean_{seed}']['bg_mae']:.4f} "
              f"fg PSNR {rep[f'mean_{seed}']['fg_psnr']:.4f} "
              f"hl MAE {rep[f'mean_{seed}']['hl_mae']:.4f} fg MAE {rep[f'mean_{seed}']['fg_mae']:.4f}",
              flush=True)
    rep["timing_s"]["total"] = float(time.time() - t0)
    json.dump(rep, open(os.path.join(OUT, "ab_forward.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "ab_forward.json"), flush=True)


if __name__ == "__main__":
    main()
