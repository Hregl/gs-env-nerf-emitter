"""§4.7: zero-training base-colour x1.10 intervention.

Compares the fresh g=1 evaluation (same official entry point and flags as the
endpoint run) with the g=1.10 checkpoint on the three relight environments:
  - per-env official PSNR and paired delta;
  - four-region signed luminance residual and squared-error change
    (contour ring, interior low 20 / mid 60 / high 20 by GT luminance).

Outputs: results/teapot_bc110/summary.json
"""
import json
import os

import cv2
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_"
OUT = r"D:/projPaperNew/results/teapot_bc110"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
RING = 5
REGIONS = ("contour", "low20", "mid60", "high20")


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def halves(path):
    im = cv2.imread(path)[..., ::-1].astype(np.float32) / 255.0
    w = im.shape[1] // 2
    return im[:, :w], im[:, w:]


def main():
    rep = {"ring_px": RING, "gain": 1.10, "envs": {}}
    for env in ENVS:
        res = {a: {r: {"n": 0, "sse": 0.0, "sum": 0.0} for r in REGIONS}
               for a in ("g100", "g110")}
        ps = {"g100": [], "g110": []}
        for i in range(20):
            gt, p1 = halves(os.path.join(OUT, "g100", env, f"{i:06d}-masked-img.png"))
            gt2, p2 = halves(os.path.join(OUT, "g110", env, f"{i:06d}-masked-img.png"))
            assert np.abs(gt - gt2).max() < 1e-6
            m = cv2.imread(os.path.join(DATA + env, "masks", f"{i:04d}.png"),
                           cv2.IMREAD_UNCHANGED)[..., 0] > 128
            y = lum(gt)
            er = cv2.erode(m.astype(np.uint8), np.ones((2 * RING + 1, 2 * RING + 1), np.uint8)) > 0
            interior = m & er
            q20, q80 = np.quantile(y[interior], [0.2, 0.8])
            regs = {"contour": m & ~er,
                    "low20": interior & (y <= q20),
                    "mid60": interior & (y > q20) & (y <= q80),
                    "high20": interior & (y > q80)}
            for arm, pred in (("g100", p1), ("g110", p2)):
                ps[arm].append(float(10 * np.log10(
                    1.0 / max(((pred[m] - gt[m]) ** 2).mean(), 1e-20))))
                for r, rm in regs.items():
                    d = res[arm][r]
                    d["n"] += int(rm.sum())
                    d["sse"] += float(((pred[rm] - gt[rm]) ** 2).sum())
                    d["sum"] += float(lum(pred[rm] - gt[rm]).sum())
        env_rep = {"psnr_g100": float(np.mean(ps["g100"])),
                   "psnr_g110": float(np.mean(ps["g110"])),
                   "delta": float(np.mean(ps["g110"]) - np.mean(ps["g100"])),
                   "regions": {}}
        for r in REGIONS:
            a, b = res["g100"][r], res["g110"][r]
            env_rep["regions"][r] = {
                "share": a["n"] / sum(res["g100"][x]["n"] for x in REGIONS),
                "g100_signed_lum": a["sum"] / max(a["n"], 1),
                "g110_signed_lum": b["sum"] / max(b["n"], 1),
                "g100_sse": a["sse"], "g110_sse": b["sse"],
                "sse_delta": b["sse"] - a["sse"],
                "sse_delta_frac": (b["sse"] - a["sse"]) / a["sse"] if a["sse"] else None}
        rep["envs"][env] = env_rep
        print(env, "g100", round(env_rep["psnr_g100"], 4), "g110", round(env_rep["psnr_g110"], 4),
              "delta", round(env_rep["delta"], 4))
        for r in REGIONS:
            x = env_rep["regions"][r]
            print(" ", r, {k: round(v, 4) for k, v in x.items()})
    rep["mean_delta"] = float(np.mean([rep["envs"][e]["delta"] for e in ENVS]))
    print("mean delta", round(rep["mean_delta"], 4))
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    main()
