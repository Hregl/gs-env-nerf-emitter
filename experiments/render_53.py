"""§5.3.7 native render: V3 entry vs shell kernel vs NeRF on frozen GS object.

Modes: v3 (tools/head_gs_bounded_fast_eval), shell
(tools/head_gs_bounded_shell_eval), q2 (tools/head_gs_bounded_q2_eval),
nerf (NeRF endpoint object), nerf_gs (NeRF light on the GS object).
Records wall time, foreground PSNR/MAE, linear image differences and the
per-frame speedup.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG_GS = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
CFG_NERF = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
NERF_ARM = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
OUT = r"D:/projPaperNew/results/shell_query_53/render"
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["q2", "v3", "shell", "nerf", "nerf_gs"], required=True)
    ap.add_argument("--stem", default="0017")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--spp", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sys.path.insert(0, r"D:/projPaperNew/tools")
    if args.mode == "v3":
        import head_gs_bounded_fast_eval  # noqa
        os.environ["GS_FAST_QUERY"] = "1"
        os.environ["GS_FAST_MODE"] = "v3"
        cfgp = CFG_GS
    elif args.mode == "shell":
        import head_gs_bounded_shell_eval  # noqa
        cfgp = CFG_GS
    elif args.mode == "q2":
        import head_gs_bounded_q2_eval  # noqa
        os.environ["GS_FAST_QUERY"] = "0"
        cfgp = CFG_GS
    elif args.mode == "nerf_gs":
        import head_gs_bounded_q2_eval  # noqa
        os.environ["GS_FAST_QUERY"] = "0"
        cfgp = CFG_GS
    else:
        cfgp = CFG_NERF
    cfg = yaml.load(open(cfgp, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(cfgp).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT) if args.mode != "nerf" else None
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    env = scene.environment()
    if args.mode in ("nerf_gs",):
        ck = torch.load(NERF_ARM, map_location="cpu", weights_only=False)["pipeline"]
        sd = {k[len("_model."):]: v for k, v in ck.items() if k.startswith("_model.")}
        pipeline.model.load_state_dict(sd, strict=True)
        p = pipeline.params
        for k in ("vmf.position", "vmf.std", "vmf.weight"):
            if k in ck and k in p:
                cur = p[k]; t = ck[k].float()
                try:
                    p[k] = mi.TensorXf(t.numpy()) if isinstance(cur, mi.TensorXf) else mi.Float(t.numpy())
                except Exception:
                    pass
        p.update()
        env.gs_env = None
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    j = [k for k in range(len(files)) if files[k][:-4] == args.stem][0]
    batch = dm.cached_train[j]
    obs = batch["image"].float().numpy(); H, W = obs.shape[:2]
    pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
    m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
    mask = m > 127
    sensor = dm.mi_train_sensor_generator(j); idx = int(batch.get("image_idx", j))
    rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed]
    for seed in seeds:
        ts = []
        img = None
        for rep_i in range(2):          # the second render is the timed one
            torch.cuda.synchronize(); t0 = time.perf_counter()
            img = render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=64,
                                   power_of_two=False, seed=seed, params=pipeline.params)
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        d = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
        psnr = float(10 * np.log10(1 / max(float(np.mean(d * d)), 1e-12)))
        rep = {"mode": args.mode, "stem": args.stem, "seed": seed, "spp": args.spp,
               "step": int(step), "wall_s": ts, "wall_s_second": ts[1],
               "fg_psnr": psnr, "fg_mae": float(np.abs(d).mean())}
        np.savez_compressed(os.path.join(OUT, f"{args.mode}_{args.stem}_{seed}.npz"),
                            rgb=prgb, obs=obs, mask=mask)
        json.dump(rep, open(os.path.join(OUT, f"{args.mode}_{args.stem}_{seed}.json"), "w"), indent=1)
        print(json.dumps(rep, indent=1)); print("DONE seed", seed)


if __name__ == "__main__":
    main()
