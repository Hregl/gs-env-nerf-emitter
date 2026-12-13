"""§4.53 figure: same capture-light frame, GT / A0 / A1 and the error change.

The error panel is |A1 - GT| - |A0 - GT| in sRGB (blue = A1 closer to GT,
red = A1 farther).  All radiance panels share one exposure and tone curve.
"""
import argparse, os
import cv2
import numpy as np

CAP = r"D:/projPaperNew/results/teapot_alb_smooth_53"


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--margin", type=int, default=10)
    args = ap.parse_args()
    a0 = np.load(os.path.join(CAP, f"a0_view{args.view:04d}.npz"))
    a1 = np.load(os.path.join(CAP, f"a1_view{args.view:04d}.npz"))
    gt, p0, p1, m = a0["gt"], a0["pred"], a1["pred"], a0["mask"]
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - args.margin, 0), min(ys.max() + args.margin + 1, gt.shape[0])
    x0, x1 = max(xs.min() - args.margin, 0), min(xs.max() + args.margin + 1, gt.shape[1])
    g, s0, s1 = srgb(gt * args.exposure), srgb(p0 * args.exposure), srgb(p1 * args.exposure)
    err = (np.abs(s1 - g).mean(-1) - np.abs(s0 - g).mean(-1))
    # diverging map: blue (A1 better) .. white .. red (A1 worse), clipped at +-0.05
    e = np.clip(err / 0.05, -1, 1)
    col = np.zeros((*e.shape, 3), np.float32)
    col[..., 0] = np.clip(e, 0, 1)            # red where worse
    col[..., 2] = np.clip(-e, 0, 1)           # blue where better
    col = 1.0 - 0.7 * (1.0 - col)              # fade to white
    panels = [g, s0, s1, col]
    cells = [p[y0:y1, x0:x1] for p in panels]
    h = max(c.shape[0] for c in cells); w = max(c.shape[1] for c in cells)
    cells = [np.pad(c, ((0, h - c.shape[0]), (0, w - c.shape[1]), (0, 0))) for c in cells]
    parts = []
    for i, c in enumerate(cells):
        if i:
            parts.append(np.zeros((h, 2, 3), np.float32))
        parts.append(c)
    out = np.concatenate(parts, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("wrote", args.out, out.shape)


if __name__ == "__main__":
    main()
