"""§5.1.5 native screen of the soft-support candidate (64 spp, debug level).

Frame 0017 (the frame on which the §5.1.2 edge replacement gives +1.25 dB),
seeds 1/2: Q2 baseline, C tau=0.1 (raw), C tau=0.1 energy-matched
(scale 1.141), C tau=0.2 (raw).  Foreground sRGB PSNR/MAE.
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
GS_LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_support_51/soft"
STEM = "0017"
SEEDS = (1, 2)
SPP = 64
VARIANTS = [("q2", None, None), ("c010", 0.1, 1.0), ("c010_s1141", 0.1, 1.141),
            ("c020", 0.2, 1.0)]


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_q2_eval  # noqa: F401  Q2 baseline patch
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    j = [k for k in range(len(files)) if files[k][:-4] == STEM][0]
    batch = dm.cached_train[j]
    obs = batch["image"].float().numpy(); H, W = obs.shape[:2]
    pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
    m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                   cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
    mask = m > 127
    rep = {"stem": STEM, "spp": SPP, "seeds": list(SEEDS), "rows": {}}

    def render(seed):
        sensor = dm.mi_train_sensor_generator(j)
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=64,
                               power_of_two=False, seed=seed, params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        if prgb.shape[:2] != (H, W):
            prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
        d = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
        return float(10 * np.log10(1 / max(float(np.mean(d * d)), 1e-12))), float(np.abs(d).mean()), prgb

    for name, tau, scale in VARIANTS:
        if name == "q2":
            import head_gs_bounded_q2_eval as _q2  # noqa: F401  re-apply Q2 patch
            gq = __import__("importlib").import_module("gs_env.query")
            gq.query_indexed = _q2.bounded
        else:
            import head_gs_bounded_soft_eval as _soft
            os.environ["GS_SOFT_TAU"] = str(tau)
            os.environ["GS_SOFT_SCALE"] = str(scale)
            gq = __import__("importlib").import_module("gs_env.query")
            gq.query_indexed = _soft.bounded
        for seed in SEEDS:
            p, mae, img = render(seed)
            rep["rows"][f"{name}|{seed}"] = {"fg_psnr": p, "fg_mae": mae}
            print(name, seed, round(p, 4), round(mae, 5), flush=True)
    for name, _, _ in VARIANTS:
        v = [r["fg_psnr"] for k, r in rep["rows"].items() if k.split("|")[0] == name]
        rep.setdefault("mean", {})[name] = {"fg_psnr": float(np.mean(v)),
                                            "fg_mae": float(np.mean([r["fg_mae"] for k, r in rep["rows"].items() if k.split("|")[0] == name]))}
    json.dump(rep, open(os.path.join(OUT, "screen.json"), "w"), indent=1)
    print(json.dumps(rep["mean"], indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
