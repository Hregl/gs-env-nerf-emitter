"""Held-out PSNR for the four paired renders (64x64, spp 1).

Compares results/head_eval/{gs_v3,gs_gs96,nerf_v3,nerf_nerf96} against the GT
eval images, downsampled to 64x64, tonemapped x/(1+x), on the GT foreground
mask (downsampled nearest).
"""
import glob
import json
import os

import cv2
import numpy as np

DATA = os.environ.get(
    "PAIR_EVAL_DATA",
    r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated")
ROOT = os.environ.get(
    "PAIR_EVAL_ROOT",
    r"D:/projPaperNew/third_party/nerf-emitter-main/results/head_eval")
OUT_JSON = os.environ.get("PAIR_EVAL_JSON",
                          r"D:/projPaperNew/results/eval_paired.json")
TAGS = ["gs_v3", "gs_gs96", "nerf_v3", "nerf_nerf96",
        "nerf_lr01b_s10", "nerf_lr01b_s24", "nerf_sdf1e4", "gs_sdf1e4"]
TAGS += [f"{g}_s{s}" for g in ("gs96c", "nerf96c") for s in (10, 32, 64, 96)]
TAGS += [f"{g}_s{s}" for g in ("pair_nerf", "pair_gs") for s in (0, 120, 240)]
TAGS += [f"pair_anneal_{g}_s{s}" for g in ("nerf", "gs") for s in (0, 120, 239)]
TAGS = [t for t in os.environ.get("TAGS", ",".join(TAGS)).split(",") if t]
RES = 64


def main():
    out = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as fh:
            out = json.load(fh)
    for tag in TAGS:
        files = sorted(glob.glob(os.path.join(ROOT, tag, "*.exr")))
        ps, ps_fg = [], []
        for f in files:
            name = os.path.basename(f)
            a = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            b = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)
            m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)
            if a is None or b is None or m is None:
                continue
            a = a[..., ::-1].astype(np.float64)
            b = b[..., ::-1].astype(np.float64)
            m = (m[..., 0] > 128).astype(np.uint8)
            a = cv2.resize(a, (RES, RES), interpolation=cv2.INTER_AREA)
            b = cv2.resize(b, (RES, RES), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (RES, RES), interpolation=cv2.INTER_NEAREST) > 0
            ta = a / (1 + a); tb = b / (1 + b)
            ps.append(10 * np.log10(1 / max(float(((ta - tb) ** 2).mean()), 1e-12)))
            if m.any():
                ps_fg.append(10 * np.log10(1 / max(float(((ta[m] - tb[m]) ** 2).mean()), 1e-12)))
        out[tag] = {"n": len(ps), "psnr": float(np.mean(ps)),
                    "psnr_fg": float(np.mean(ps_fg)),
                    "per_frame_fg": [float(x) for x in ps_fg]}
        print(tag, "n", len(ps), "full %.2f fg %.2f" % (np.mean(ps), np.mean(ps_fg)), flush=True)
    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
