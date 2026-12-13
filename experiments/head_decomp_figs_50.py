"""§4.50 decomposition figure for one arm and one camera.

Row 1: observation | original render (seed mean) | constant-albedo render
Row 2: hit-point albedo | SDF normal | constant-albedo under a uniform light
All radiance panels share one exposure and the same linear->sRGB curve; the
crop is the GT foreground bbox plus margin.
"""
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
    ap.add_argument("--root", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--margin", type=int, default=16)
    args = ap.parse_args()
    R = args.root
    ci = args.cam
    m = cv2.imread(os.path.join(args.gt, "masks", f"{ci:04d}.png"), cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[..., 0]
    ys, xs = np.where(m > 127)
    y0, y1 = max(ys.min() - args.margin, 0), min(ys.max() + args.margin + 1, m.shape[0])
    x0, x1 = max(xs.min() - args.margin, 0), min(xs.max() + args.margin + 1, m.shape[1])
    gt = rd(os.path.join(args.gt, "images", f"{ci:04d}.exr"))
    orig = np.mean([rd(f"{R}/{args.arm}/cam{ci:04d}_orig_s{s}.exr") for s in (0, 1)], 0)
    const = np.mean([rd(f"{R}/{args.arm}/cam{ci:04d}_const_s{s}.exr") for s in (2, 3)], 0)
    uni = np.mean([rd(f"{R}/{args.arm}/cam{ci:04d}_uni_s{s}.exr") for s in (2, 3)], 0)
    alb = rd(f"{R}/{args.arm}/cam{ci:04d}_albedo.exr")
    nrm = rd(f"{R}/{args.arm}/cam{ci:04d}_normal.exr")
    def crop(a):
        return a[y0:y1, x0:x1]
    sheet = [[crop(srgb(gt * args.exposure)),
              crop(srgb(orig * args.exposure)),
              crop(srgb(const * args.exposure))],
             [crop(srgb(alb)), crop((nrm * 0.5 + 0.5).clip(0, 1)), crop(srgb(uni * args.exposure))]]
    h = max(im.shape[0] for row in sheet for im in row)
    w = max(im.shape[1] for row in sheet for im in row)
    rows = []
    for row in sheet:
        cells = [np.pad(im, ((0, h - im.shape[0]), (0, w - im.shape[1]), (0, 0))) for im in row]
        parts = []
        for i, im in enumerate(cells):
            if i:
                parts.append(np.zeros((h, 2, 3), np.float32))
            parts.append(im)
        rows.append(np.concatenate(parts, 1))
    out = np.concatenate([rows[0], np.zeros((3, rows[0].shape[1], 3), np.float32), rows[1]], 0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("wrote", args.out, out.shape)


if __name__ == "__main__":
    main()
