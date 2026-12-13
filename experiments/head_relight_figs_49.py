"""§4.49 relight figure: same-frame, same-tone comparison from float dumps.

Rows: observation (GT), complete Head NeRF, GS u320.  Predictions come from
PAIR_EVAL_FLOAT_DIR dumps (linear rgb, effective 512 spp, same flags); every
panel uses one linear->sRGB curve and one exposure.
"""
import argparse, os
import cv2
import numpy as np


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--root", required=True, help="relight_floats root")
    ap.add_argument("--gt", required=True, help="head_in_<env> dir")
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--margin", type=int, default=20)
    args = ap.parse_args()

    rows = [[], [], []]
    H = W = 0
    for f in args.frames:
        idx = int(os.path.splitext(os.path.basename(f))[0])
        stem = os.path.splitext(os.path.basename(f))[0]
        gt = cv2.imread(os.path.join(args.gt, "images", os.path.basename(f)), cv2.IMREAD_UNCHANGED)
        gt = gt[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(args.gt, "masks", stem + ".png"), cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = m[..., 0]
        ys, xs = np.where(m > 127)
        y0, y1 = max(ys.min() - args.margin, 0), min(ys.max() + args.margin + 1, m.shape[0])
        x0, x1 = max(xs.min() - args.margin, 0), min(xs.max() + args.margin + 1, m.shape[1])
        H, W = max(H, y1 - y0), max(W, x1 - x0)
        imgs = [gt]
        for arm in ("nerf", "gs"):
            p = os.path.join(args.root, arm, args.env, "dump", f"{idx:06d}_rgb.npy")
            imgs.append(np.load(p).astype(np.float32))
        for r, im in enumerate(imgs):
            rows[r].append(srgb(im * args.exposure)[y0:y1, x0:x1])
    bands = []
    for row in rows:
        cells = [np.pad(im, ((0, H - im.shape[0]), (0, W - im.shape[1]), (0, 0))) for im in row]
        parts = []
        for i, im in enumerate(cells):
            if i:
                parts.append(np.zeros((H, 2, 3), np.float32))
            parts.append(im)
        bands.append(np.concatenate(parts, axis=1))
    out = np.concatenate(bands, axis=0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("wrote", args.out, out.shape)


if __name__ == "__main__":
    main()
