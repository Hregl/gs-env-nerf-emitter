"""Refine the Q1 initial-near-shell official PSNR gain sweep from saved floats.

No rerender. Uses the same initial-shell predictions and exact dataloader GT /
mask as teapot_q1_gain_sweep.py; scans g=0.5..5.0 on official per-frame PSNR.
"""
import json
import os

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
PRED_DIR = r"D:/projPaperNew/results/teapot_q1_gain_sweep"
OUT = os.path.join(PRED_DIR, "q1_gain_sweep_official_refined.json")
GRID = np.round(np.arange(1.40, 1.7001, 0.005), 4)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager

    train = []
    for i in range(5):
        p = np.load(os.path.join(PRED_DIR, f"train{i:02d}_pred.npy")).astype(np.float32)
        train.append((p, dm.cached_train[i]))
    test_batches = {}
    for _, b in dm.fixed_indices_eval_dataloader:
        test_batches[int(b["image_idx"])] = b
    test = [(np.load(os.path.join(PRED_DIR, f"test{i:02d}_pred.npy")).astype(np.float32),
             test_batches[i]) for i in range(20)]

    def metric(pred, batch, gain):
        out = {"rgb": torch.as_tensor(pred * np.float32(gain), dtype=torch.float32,
                                       device=pipeline.device)}
        m, _ = pipeline.model.get_image_metrics_and_images(out, batch)
        return float(m["psnr"])

    curves = {}
    selected = {}
    for name, data in (("train", train), ("test", test)):
        vals = [float(np.mean([metric(p, b, float(g)) for p, b in data])) for g in GRID]
        imax = int(np.argmax(vals))
        curves[name] = vals
        selected[name] = {"gain": float(GRID[imax]), "psnr": float(vals[imax])}
        print(name, "best gain %.3f PSNR %.4f" % (GRID[imax], vals[imax]))
        print("  nearby:", [(float(GRID[j]), round(vals[j], 4))
                            for j in range(max(0, imax-3), min(len(GRID), imax+4))])
    per_frame = {"train": [], "test": []}
    gains_report = (0.252, 0.3330927484, 1.0, selected["train"]["gain"])
    for split, data in (("train", train), ("test", test)):
        for i, (p, b) in enumerate(data):
            row = {"position": i, "image_idx": i}
            for g in gains_report:
                row[f"g={g:.4f}"] = metric(p, b, g)
            per_frame[split].append(row)
    rep = {"range": [float(GRID[0]), float(GRID[-1]), float(GRID[1]-GRID[0])],
           "selected": selected, "per_frame": per_frame,
           "curve": {"gain": GRID.tolist(), **curves}}
    for g in gains_report:
        rep.setdefault("at", {})[f"{g:.4f}"] = {
            split: float(np.mean([metric(p, b, g) for p, b in data]))
            for split, data in (("train", train), ("test", test))}
    print("values:", json.dumps(rep["at"], sort_keys=True))
    json.dump(rep, open(OUT, "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
