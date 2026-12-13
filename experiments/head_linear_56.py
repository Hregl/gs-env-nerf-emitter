"""§5.6 image-level linearity check for Gn, Un, H, P against the near-only S
render.  Uses un-denoised float32 linear RGB; reports full image, foreground
and the near-lamp component (A - S)."""
import argparse
import json
import os
import sys

import cv2
import numpy as np

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
Y = np.array([0.2126, 0.7152, 0.0722])
OUT = r"D:/projPaperNew/results/head_attribution_56"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
KEYS = ["0104", "0116", "0128", "0166"]
R54 = r"D:/projPaperNew/results/head_radial_54"


def mask_fg(stem, shape):
    p = os.path.join(DATA, "masks", stem + ".png")
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return m > 127


def raw(path, stem, seed=1, key=None):
    z = np.load(path)
    k = key or f"{stem}_{seed}_raw"
    return z[k].astype(np.float64) if k in z else None


def err(x, y, m):
    num = np.abs(x[m] - y[m]).sum()
    den = max(np.abs(y[m]).sum(), 1e-30)
    return {"rel_l1": float(num / den), "abs_mean": float(np.abs(x[m] - y[m]).mean()),
            "den": float(den), "n": int(m.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="gs", choices=["gs", "nerf"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--rawsuffix", default="",
                    help="read every light from raw56/{host}_{tag}{suffix}_lin.npz "
                         "(float32 linearity batch, e.g. 32)")
    args = ap.parse_args()
    h = args.host
    suffix = args.tag
    rs = args.rawsuffix
    q = np.load(os.path.join(R54, "q_calib_gs.npz"))["q"]
    build = json.load(open(os.path.join(OUT, "build56.json")))
    g = np.asarray(build["g"]); hh = np.asarray(build["h"])
    rep = {"host": h, "g": g.tolist(), "h": hh.tolist(), "frames": {}}
    for stem in KEYS:
        S = raw(os.path.join(OUT, "raw56", f"{h}_S{rs}_lin.npz"), stem)
        if S is None:
            print("missing S", stem); continue
        fg = mask_fg(stem, S.shape[:2])
        src = {}
        for tag in ("A", "B", "F", "P", "Gn", "Un", "H"):
            if rs:
                p = os.path.join(OUT, "raw56", f"{h}_{tag}{rs}_lin.npz")
            else:
                p = os.path.join(OUT, "eval", f"{h}_{tag}_lin.npz")
            src[tag] = raw(p, stem)
        A, B, F, P = src["A"], src["B"], src["F"], src["P"]
        lamp = np.abs(A - S).max(-1) > 1e-6
        lamp_soft = np.abs(A - S) @ Y > 1e-4
        rec = {}
        for tag, ref, ratio in (("Gn", A, g), ("Un", B, 1 / g), ("H", F, 1 / hh),
                                ("P", A, hh)):
            if src[tag] is None:
                continue
            target = S + (ref - S) * ratio[None, None, :]
            e = {}
            for name, m in (("all", np.ones_like(fg)), ("fg", fg), ("lamp", lamp),
                            ("fg_lamp", fg & lamp)):
                e[name] = err(src[tag], target, m)
            e["lamp_soft"] = err(src[tag], target, lamp_soft)
            rec[tag] = e
        rep["frames"][stem] = rec
        print(stem, {t: {k: f"{v['rel_l1']:.2e}" for k, v in d.items()}
                     for t, d in rec.items()})
    json.dump(rep, open(os.path.join(OUT, f"linear56{suffix}.json"), "w"), indent=1)
    print("WROTE linear56.json")


if __name__ == "__main__":
    main()
