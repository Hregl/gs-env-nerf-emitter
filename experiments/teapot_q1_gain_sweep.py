"""Q1 gain sweep: initial near shell at the shared step-1999 object.

Renders the initial near shell (GT-map initialised, 4,608 Gs, radius 1.5) on
5 training frames and the same 20 held-out frames, with the fixed step-1999
object/material, same pose path, seed 0, effective 64 spp.  Saves linear float
predictions.  Then on those same pixels/batches:
  * select one scalar by linear foreground least squares (dot(P,GT)/dot(P,P));
  * select one scalar by the official Nerfacto sRGB foreground PSNR (mean of
    per-frame PSNRs), using the metric implementation itself;
  * evaluate g=1, g=0.252 and both selected gains on train and held-out.

No training. This closes the initial-shell counterpart of §2.94 and avoids
reusing the fitted-shell predictions.

Usage: python experiments/teapot_q1_gain_sweep.py
"""
import json
import os

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
INIT_CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
INIT_CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
OUT = r"D:/projPaperNew/results/teapot_q1_gain_sweep"
SPP = 64
SEED = 0
GRID = np.concatenate([np.linspace(0.05, 0.5, 46), np.linspace(0.52, 1.5, 99)])


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    os.makedirs(OUT, exist_ok=True)

    cfg = yaml.load(open(INIT_CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = __import__('pathlib').Path(INIT_CKPTS)
    cfg.load_step = 1999
    cfg.pipeline.env_map_path = None
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    cams_train = pipeline.datamanager.mi_train_dataset.cameras
    cams_eval = pipeline.datamanager.eval_dataset.cameras
    dm = pipeline.datamanager

    ck = torch.load(SHELL, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gs = GaussianEnv(*(ck[k].double().to(dev) for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    radius = float((ck.get("meta") or {}).get("radius", 1.5))
    index = AngularIndex(gs, (0.0, 0.0, 0.0), radius, 0.6, support="sigma3")
    k_eff = min(index.k_bin, max(64, index.k_req))
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=k_eff)
    env.set_gs(gs, qcfg, float(pipeline.scene_scale), index)
    print(f"initial shell: n={len(gs)}, radius={radius}, index k={k_eff}, "
          f"k_req={index.k_req}, k_bin={index.k_bin}, effective spp={SPP}")

    def capture_train(v):
        sensor = pipeline.get_mi_sensor(cams_train, v)
        pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP,
                                           spp_per_batch=SPP, seed=SEED))[..., :3].astype(np.float32)
        batch = dm.cached_train[v]
        gt = batch["image"].detach().cpu().numpy().astype(np.float32)
        mask = batch["mask"][..., 0].detach().cpu().numpy() > 0.5
        return pred, gt, mask

    def capture_test(k):
        item = None
        for crb, batch in dm.fixed_indices_eval_dataloader:
            if int(batch["image_idx"]) == k:
                item = batch
                break
        assert item is not None, f"missing test batch {k}"
        sensor = pipeline.get_mi_sensor(cams_eval, int(item["image_idx"]))
        pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP,
                                           spp_per_batch=SPP, seed=SEED))[..., :3].astype(np.float32)
        gt = item["image"].detach().cpu().numpy().astype(np.float32)
        mask = item["mask"][..., 0].detach().cpu().numpy() > 0.5
        return pred, gt, mask, int(item["image_idx"])

    train = []
    for v in range(5):
        pred, gt, mask = capture_train(v)
        train.append({"pred": pred, "gt": gt, "mask": mask})
        np.save(os.path.join(OUT, f"train{v:02d}_pred.npy"), pred)
        print(f"captured train {v}: mask {mask.mean():.3f}, pred mean {pred[mask].mean():.4f}", flush=True)

    test = []
    for k in range(20):
        pred, gt, mask, image_idx = capture_test(k)
        test.append({"pred": pred, "gt": gt, "mask": mask, "image_idx": image_idx})
        np.save(os.path.join(OUT, f"test{k:02d}_pred.npy"), pred)
        print(f"captured test {k} (idx {image_idx}): mask {mask.mean():.3f}, "
              f"pred mean {pred[mask].mean():.4f}", flush=True)

    def official_psnr(pred, gt, mask, gain):
        # match NerfactoModel.get_image_metrics_and_images: HDR mode sRGB,
        # clamp GT, foreground selection before PSNR.
        from nerfstudio.utils.colormaps import linear_to_srgb_torch
        pp = torch.as_tensor(pred * np.float32(gain), dtype=torch.float32, device=pipeline.device)
        gg = torch.as_tensor(gt, dtype=torch.float32, device=pipeline.device)
        mm = torch.as_tensor(mask, dtype=torch.bool, device=pipeline.device)
        sp = linear_to_srgb_torch(pp).clamp(0.0, 1.0)
        sg = linear_to_srgb_torch(gg).clamp(0.0, 1.0)
        mse = ((sp - sg)[mm] ** 2).mean()
        return float((10 * torch.log10(1.0 / mse)).item())

    def mean_metric(dset, gain):
        return float(np.mean([official_psnr(x["pred"], x["gt"], x["mask"], gain) for x in dset]))

    # shared scalar LS over all foreground RGB samples, then official metric grid
    numerator = denominator = 0.0
    for x in train:
        m = x["mask"]
        p = x["pred"][m].astype(np.float64)
        g = x["gt"][m].astype(np.float64)
        numerator += float((p * g).sum())
        denominator += float((p * p).sum())
    g_ls = numerator / max(denominator, 1e-12)
    curve = [(float(g), mean_metric(train, float(g))) for g in GRID]
    g_srgb, p_train_best = max(curve, key=lambda q: q[1])
    print(f"gain selections: g_LS={g_ls:.6f}; g_sRGB_train={g_srgb:.6f} "
          f"(train PSNR={p_train_best:.4f})")

    gains = (1.0, 0.252, g_ls, g_srgb)
    result = {"checkpoint": "step-000001999.ckpt", "light": SHELL,
              "effective_spp": SPP, "seed": SEED,
              "g_ls": g_ls, "g_srgb_train": g_srgb,
              "train": {}, "test": {}, "curves_train": curve,
              "per_frame": {"train": [], "test": []}}
    for label, dset in (("train", train), ("test", test)):
        for gain in gains:
            result[label][str(gain)] = mean_metric(dset, gain)
        for i, x in enumerate(dset):
            row = {"position": i, "image_idx": int(x.get("image_idx", i))}
            for gain in gains:
                row[str(gain)] = official_psnr(x["pred"], x["gt"], x["mask"], gain)
            result["per_frame"][label].append(row)
    print("train means", json.dumps(result["train"], sort_keys=True))
    print("test means", json.dumps(result["test"], sort_keys=True))
    json.dump(result, open(os.path.join(OUT, "q1_gain_sweep.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "q1_gain_sweep.json"))


if __name__ == "__main__":
    main()
