"""§3.1 A/B forward table (frozen step-1999 object, effective 64 spp, two seeds).

A  = fixed-radius near shell (r = 1.5 GL, 4,608 Gaussians)
B  = A with the 16 validated lamp Gaussians moved to measured depths
     (0.636-0.917 GL, median 0.778; same count, radiance and angular size)
Bm = B scaled per channel to A's training surface-path mean incident RGB

Per held-out view and seed: background HDR MAE (linear mean RGB, outside the
mask), foreground official sRGB PSNR (NerfactoModel.get_image_metrics_and_images,
eval_use_mask=True), highlight MAE (linear mean RGB on a fixed mask built from A
at spp 64, seed 999), and linear foreground MAE.

Usage: python experiments/teapot_depth_forward.py [n_views] [spp]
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
SHELLS = {
    "A": r"D:/projPaperNew/results/teapot_env_gs_near4k.pt",
    "B": r"D:/projPaperNew/results/teapot_gs_near4k_depthB.pt",
    "Bm": r"D:/projPaperNew/results/teapot_gs_near4k_depthB_matched.pt",
}
OUT = r"D:/projPaperNew/results/teapot_depth_forward"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SPP = int(sys.argv[2]) if len(sys.argv) > 2 else 64
SEEDS = (0, 12345)
MASK_SEED, MASK_SPP = 999, 64


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    t0 = time.time()
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    dm = pipeline.datamanager
    cams = dm.eval_dataset.cameras
    eval_files = [os.path.basename(str(x)) for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    test_ids = list(range(len(eval_files)))[:N]
    print("views", [eval_files[k] for k in test_ids], flush=True)

    gs = {}
    qcfg = {}
    idxs = {}
    for name, path in SHELLS.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        g = GaussianEnv(*(ck[k].double().to("cuda") for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
        gs[name] = g
        radius = float(ck["meta"]["radius"]) if ck.get("meta") else 1.5
        ix = AngularIndex(g, (0.0, 0.0, 0.0), radius, 0.6, support="sigma3")
        qcfg[name] = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                                 fast_topk=True, candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        idxs[name] = ix
        print(f"shell {name}: {int(g.centers.shape[0])} Gaussians r={radius} k={qcfg[name].candidate_k}",
              flush=True)

    def use(name):
        env.set_gs(gs[name], qcfg[name], s, idxs[name])

    def render(sensor, spp, seed):
        return np.asarray(render_aggregate(scene, sensor=sensor, spp=spp,
                                           spp_per_batch=spp, seed=seed))[..., :3].astype(np.float32)

    def obs_of(k):
        name = eval_files[k]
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

    # fixed highlight mask from A at an independent seed
    use("A")
    masks = {}
    t_m = time.time()
    for k in test_ids:
        sensor = pipeline.get_mi_sensor(cams, k)
        T = render(sensor, MASK_SPP, MASK_SEED)
        o, m = obs_of(k)
        thr = np.percentile(T.mean(-1)[m], 99.0)
        masks[k] = {"obs": o, "mask": m, "hm": m & (T.mean(-1) >= thr)}
    print(f"highlight masks {len(test_ids)} views {time.time()-t_m:.1f}s", flush=True)

    rep = {"spp": SPP, "seeds": list(SEEDS), "mask_seed": MASK_SEED, "mask_spp": MASK_SPP,
           "views": [eval_files[k] for k in test_ids], "shells": SHELLS,
           "round": "3.1", "arms": {}}
    for name in SHELLS:
        use(name)
        t_r = time.time()
        rep["arms"][name] = {}
        for seed in SEEDS:
            rows = {}
            for k in test_ids:
                sensor = pipeline.get_mi_sensor(cams, k)
                im = render(sensor, SPP, seed)
                stem = os.path.splitext(eval_files[k])[0]
                np.save(os.path.join(OUT, f"{stem}_{name}_s{seed}.npy"), im)
                d = masks[k]; bg = ~d["mask"]
                row = {
                    "bg_mae": float(np.abs(im[bg].mean(-1) - d["obs"][bg].mean(-1)).mean()),
                    "fg_psnr": official_psnr(im, batches[k]),
                    "hl_mae": float(np.abs(im[d["hm"]] - d["obs"][d["hm"]]).mean()),
                    "fg_mae": float(np.abs(im[d["mask"]] - d["obs"][d["mask"]]).mean()),
                    "bg_mean_pred": float(im[bg].mean()),
                    "bg_mean_obs": float(d["obs"][bg].mean()),
                    "n_bg": int(bg.sum()), "n_fg": int(d["mask"].sum()), "n_hl": int(d["hm"].sum()),
                }
                rows[eval_files[k]] = row
                print(f"{name} seed {seed} {eval_files[k]}: bg MAE {row['bg_mae']:.3f} "
                      f"fg PSNR {row['fg_psnr']:.2f} hl MAE {row['hl_mae']:.3f} "
                      f"fg MAE {row['fg_mae']:.3f}", flush=True)
            rep["arms"][name][str(seed)] = rows
        rep["arms"][name]["render_s"] = float(time.time() - t_r)
        print(f"{name} render wall clock {time.time()-t_r:.1f}s", flush=True)

    rep["means"] = {}
    for name in SHELLS:
        rep["means"][name] = {
            str(seed): {m: float(np.mean([r[m] for r in rep["arms"][name][str(seed)].values()]))
                        for m in ("bg_mae", "fg_psnr", "hl_mae", "fg_mae")}
            for seed in SEEDS}
    for name in ("B", "Bm"):
        rep[f"delta_{name}_minus_A"] = {
            str(seed): {m: float(np.mean([rep["arms"][name][str(seed)][v][m] - rep["arms"]["A"][str(seed)][v][m]
                                          for v in rep["arms"][name][str(seed)]]))
                        for m in ("bg_mae", "fg_psnr", "hl_mae", "fg_mae")}
            for seed in SEEDS}
    for seed in SEEDS:
        for name in SHELLS:
            mm = rep["means"][name][str(seed)]
            print(f"MEAN {name} seed {seed}: bg HDR MAE {mm['bg_mae']:.4f} fg PSNR {mm['fg_psnr']:.4f} "
                  f"hl MAE {mm['hl_mae']:.4f} fg MAE {mm['fg_mae']:.4f}", flush=True)
    for name in ("B", "Bm"):
        for seed in SEEDS:
            dd = rep[f"delta_{name}_minus_A"][str(seed)]
            print(f"DELTA {name}-A seed {seed}: bg {dd['bg_mae']:+.4f} fgPSNR {dd['fg_psnr']:+.4f} "
                  f"hl {dd['hl_mae']:+.4f} fgMAE {dd['fg_mae']:+.4f}", flush=True)
    rep["total_s"] = float(time.time() - t0)
    json.dump(rep, open(os.path.join(OUT, "depth_forward.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "depth_forward.json"))


if __name__ == "__main__":
    main()
