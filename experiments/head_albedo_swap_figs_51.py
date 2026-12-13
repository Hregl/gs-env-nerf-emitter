"""§4.51 swap figure: GT / actual / identity / cross, same frame and tone."""
import argparse, os
import cv2
import numpy as np


def rd(p):
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return a[..., :3][..., ::-1].astype(np.float32)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--cam", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--dec", required=True)
    ap.add_argument("--sw", required=True)
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--margin", type=int, default=16)
    args = ap.parse_args()
    ci = args.cam
    m = cv2.imread(os.path.join(args.gt, "masks", f"{ci:04d}.png"), cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[..., 0]
    ys, xs = np.where(m > 127)
    y0, y1 = max(ys.min() - args.margin, 0), min(ys.max() + args.margin + 1, m.shape[0])
    x0, x1 = max(xs.min() - args.margin, 0), min(xs.max() + args.margin + 1, m.shape[1])
    imgs = [rd(os.path.join(args.gt, "images", f"{ci:04d}.exr")),
            np.mean([rd(f"{args.dec}/{args.arm}/cam{ci:04d}_orig_s{s}.exr") for s in (0, 1)], 0),
            np.mean([rd(f"{args.sw}/{args.arm}/ident/cam{ci:04d}_s{s}.exr") for s in (0, 1)], 0),
            np.mean([rd(f"{args.sw}/{args.arm}/cross/cam{ci:04d}_s{s}.exr") for s in (0, 1)], 0)]
    cells = [srgb(im * args.exposure)[y0:y1, x0:x1] for im in imgs]
    h, w = cells[0].shape[:2]
    parts = []
    for i, im in enumerate(cells):
        if i:
            parts.append(np.zeros((h, 2, 3), np.float32))
        parts.append(im)
    out = np.concatenate(parts, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("wrote", args.out, out.shape)


if __name__ == "__main__":
    main()
