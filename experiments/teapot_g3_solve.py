"""Estimate three positive per-channel shell gains directly from training images.

Frozen step-1999 object, initial near shell (GT-map initialised), five training
views, effective 64 spp.  The official foreground sRGB PSNR
(`NerfactoModel.get_image_metrics_and_images`) is maximised over per-channel
positive gains by coordinate descent.  Timing covers both the prediction
renders and the solve.  The held-out score is measured on the already-saved
linear floats of the 20 test frames (no extra render).

Usage: python experiments/teapot_g3_solve.py
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
INIT_SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
OUT_SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k_g3.pt"
OUT = r"D:/projPaperNew/results/teapot_g3_solve"
SPP = 64
C0 = 0.28209479177387814


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    os.makedirs(OUT, exist_ok=True)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene, dm = pipeline.sdf_scene, pipeline.datamanager
    env = scene.environment(); env.set_guiding_weight(mi.Float(1.0))
    cams = dm.mi_train_dataset.cameras
    ck = torch.load(INIT_SHELL, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    idx = AngularIndex(gs, (0.0, 0.0, 0.0), float(ck["meta"]["radius"]), 0.6, support="sigma3")
    env.set_gs(gs, QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                               fast_topk=True, candidate_k=min(idx.k_bin, max(64, idx.k_req))),
               float(pipeline.scene_scale), idx)

    # ---- cost part 1: five training-view predictions at the evaluation budget
    t_pred0 = time.time()
    train = []
    for v in range(5):
        sensor = pipeline.get_mi_sensor(cams, v)
        pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP,
                                           spp_per_batch=SPP, seed=0))[..., :3].astype(np.float32)
        batch = dm.cached_train[v]
        train.append((pred, batch))
        np.save(os.path.join(OUT, f"train{v:02d}_pred.npy"), pred)
    t_pred = time.time() - t_pred0
    Q1 = r"D:/projPaperNew/results/teapot_q1_gain_sweep"
    heldout = [(np.load(f"{Q1}/test{i:02d}_pred.npy").astype(np.float32), None)
               for i in range(20)]
    test_batches = {}
    for _, b in dm.fixed_indices_eval_dataloader:
        test_batches[int(b["image_idx"])] = b
    heldout = [(p, test_batches[i]) for i, (p, _) in enumerate(heldout)]

    def metric(pred, batch, g):
        pt = torch.as_tensor(pred, dtype=torch.float32, device=pipeline.device)
        gt = torch.as_tensor(np.asarray(g, dtype=np.float32), dtype=torch.float32,
                             device=pipeline.device)
        out = {"rgb": pt * gt}
        m, _ = pipeline.model.get_image_metrics_and_images(out, batch)
        return float(m["psnr"])

    def mean_psnrl(data, g):
        return float(np.mean([metric(p, b, g) for p, b in data]))

    # ---- cost part 2: coordinate descent on three positive per-channel gains
    t_solve0 = time.time()
    g = np.array([1.555, 1.555, 1.555])
    best = mean_psnrl(train, g)
    for it in range(2):
        step = 0.02 if it == 0 else 0.005
        span = 0.6 if it == 0 else 0.06
        for c in range(3):
            lo = max(0.05, g[c] - span); hi = g[c] + span
            for cand in np.arange(lo, hi + 1e-9, step):
                gg = g.copy(); gg[c] = cand
                val = mean_psnrl(train, gg)
                if val > best:
                    best = val; g = gg
    t_solve = time.time() - t_solve0
    print(f"solved gains {np.round(g, 4).tolist()} train PSNR {best:.4f} "
          f"| prediction {t_pred:.1f}s solve {t_solve:.1f}s total {t_pred+t_solve:.1f}s")
    ho = mean_psnrl(heldout, g)
    print(f"held-out official PSNR at solved gains: {ho:.4f}")

    # reference points for the same predictions
    refs = {str(x): {"train": mean_psnrl(train, np.array([x]*3)),
                     "test": mean_psnrl(heldout, np.array([x]*3))}
            for x in (1.0, 1.555)}
    refs["g3_inverted"] = {"scale": [1.227308, 1.227137, 0.931658],
                           "train": mean_psnrl(train, np.array([1.227308, 1.227137, 0.931658])),
                           "test": mean_psnrl(heldout, np.array([1.227308, 1.227137, 0.931658]))}
    print("references:", json.dumps(refs, indent=1))

    # ---- build the shell with the solved gains
    o = dict(ck)
    with torch.no_grad():
        r = (0.5 + C0 * ck["sh"].double()) * torch.tensor(g, dtype=torch.float64).view(1, 1, 3)
        o["sh"] = ((r - 0.5) / C0).float()
    meta = dict(o.get("meta") or {})
    meta.update({"source": "initial near shell scaled by three per-channel gains "
                           "estimated directly from 5 training images (official fg sRGB PSNR)",
                 "gains": g.tolist(), "base_checkpoint": os.path.abspath(INIT_SHELL)})
    o["meta"] = meta
    torch.save(o, OUT_SHELL)
    json.dump({"gains": g.tolist(), "train_psnr": best, "test_psnr": ho,
               "cost_s": {"predictions": t_pred, "solve": t_solve,
                          "total": t_pred + t_solve}, "references": refs,
               "spp": SPP}, open(os.path.join(OUT, "g3_solve.json"), "w"), indent=2)
    print("wrote", OUT_SHELL)


if __name__ == "__main__":
    main()
