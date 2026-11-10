"""Error maps for the paired reconstructions: the two 90-deg views and the
270-deg frame 17, at the held-out 64x64 render.

Run after the paired eval renders exist:
    OPENCV_IO_ENABLE_OPENEXR=1 python experiments/error_maps_pair.py
"""
import glob
import os

import cv2
import numpy as np

DATA = r"D:/projPaperNew/data/head/data/instant-ngp/head_in_staircase_v2_rotated"
ROOT = r"D:/projPaperNew/third_party/nerf-emitter-main/results/head_eval"
OUT = r"D:/projPaperNew/results/vis_pair"
TAGS = ("pair_nerf_s0", "pair_gs_s0", "pair_nerf_s240", "pair_gs_s240")
FRAMES = {"0069": "90deg_a", "0089": "90deg_b", "0179": "270deg_f17"}


def main():
    os.makedirs(OUT, exist_ok=True)
    for tag in TAGS:
        for stem, label in FRAMES.items():
            pred_path = os.path.join(ROOT, tag, stem + ".exr")
            if not os.path.exists(pred_path):
                print("missing", pred_path)
                continue
            pred = cv2.imread(pred_path, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64)
            gt = cv2.imread(os.path.join(DATA, "images", stem + ".exr"),
                            cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64)
            m = cv2.imread(os.path.join(DATA, "masks", stem + ".png"),
                           cv2.IMREAD_UNCHANGED)[..., 0] > 128
            h = pred.shape[0]
            gt_s = cv2.resize(gt, (h, h), interpolation=cv2.INTER_AREA)
            m_s = cv2.resize(m.astype(np.uint8), (h, h), interpolation=cv2.INTER_NEAREST) > 0
            tp = pred / (1 + pred); tg = gt_s / (1 + gt_s)
            err = np.abs(tp - tg).mean(-1)
            err = np.where(m_s, err, 0)
            psnr = 10 * np.log10(1 / max(float(((tp[m_s] - tg[m_s]) ** 2).mean()), 1e-12))
            vis = np.concatenate([np.clip(tg, 0, 1), np.clip(tp, 0, 1),
                                  np.repeat(np.clip(err / max(err.max(), 1e-9), 0, 1)[..., None], 3, -1)], 1)
            out = os.path.join(OUT, f"{tag}_{label}_psnr{psnr:.1f}.png")
            cv2.imwrite(out, (vis[:, :, ::-1] * 255).astype(np.uint8))
            print(tag, label, "psnr %.2f" % psnr, "->", out, flush=True)


if __name__ == "__main__":
    main()
