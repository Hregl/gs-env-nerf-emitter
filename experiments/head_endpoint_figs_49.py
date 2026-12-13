"""§4.49 endpoint figure: same-frame, same-tone novel-view comparison.

Rows: observation (GT), complete Head NeRF, GS u320.  Every panel is the same
linear EXR processed with one exposure and the same linear->sRGB curve; each
frame is cropped to the GT foreground bbox plus margin, padded to a common
cell size, and separated by thin black lines.
"""
import argparse, os
import cv2
import numpy as np


def load_linear(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img[..., :3][..., ::-1].astype(np.float32)  # BGR -> RGB, linear


def to_srgb(x, exposure=1.0):
    x = np.clip(x * exposure, 0.0, 1.0)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def hcat(images, gap=2):
    h = max(im.shape[0] for im in images)
    parts = []
    for i, im in enumerate(images):
        if i:
            parts.append(np.zeros((h, gap, 3), dtype=np.float32))
        if im.shape[0] < h:
            im = np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)))
        parts.append(im)
    return np.concatenate(parts, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--margin", type=int, default=24)
    args = ap.parse_args()

    rows = [[], [], []]
    H = W = 0
    for name in args.frames:
        stem = os.path.splitext(name)[0]
        imgs = [load_linear(os.path.join(args.gt, stem + ".exr")),
                load_linear(os.path.join(args.ref, stem + ".exr")),
                load_linear(os.path.join(args.ours, stem + ".exr"))]
        m = cv2.imread(os.path.join(args.mask, stem + ".png"), cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = m[..., 0]
        ys, xs = np.where(m > 127)
        y0, y1 = max(ys.min() - args.margin, 0), min(ys.max() + args.margin + 1, m.shape[0])
        x0, x1 = max(xs.min() - args.margin, 0), min(xs.max() + args.margin + 1, m.shape[1])
        H, W = max(H, y1 - y0), max(W, x1 - x0)
        for r, im in enumerate(imgs):
            rows[r].append(to_srgb(im, args.exposure)[y0:y1, x0:x1])
    grid = []
    for row in rows:
        cells = [np.pad(im, ((0, H - im.shape[0]), (0, W - im.shape[1]), (0, 0)))
                 for im in row]
        grid.append(hcat(cells))
    out = np.concatenate(grid, axis=0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("wrote", args.out, out.shape)


if __name__ == "__main__":
    main()
