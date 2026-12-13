"""§4.6 analysis v2: relight gap by pixel class.

GS render: our float render (eval.py protocol).  NeRF render: the final
checkpoint is gone (the directory keeps only step-2010), so the only surviving
prediction is the official eval's 8-bit `-masked-img.png` (GT | prediction
side by side in sRGB); it is marked approximate, and the official metric stays
the main number.  Both are compared with the GT EXRs.

Regions per frame: contour ring (5-px inner band of the foreground), then the
interior split by GT sRGB luminance quantiles (low 20%, mid 60%, high 20%).
Per region: pixel share, signed luminance residual of each arm, sum of squared
sRGB errors and (GS - NeRF) difference.

Outputs: results/teapot_relight_pixelclass/summary_v2.json
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_"
FLOAT = r"D:/projPaperNew/results/teapot_relight_pixelclass"
GSMET = REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1"
NFMET = REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
RING = 5
REGIONS = ("contour", "low20", "mid60", "high20")


def srgb(x):
    lim = 0.0031308
    y = np.where(x > lim, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055, 12.92 * x)
    return np.clip(y, 0, 1)


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def load_exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    rep = {"ring_px": RING, "nerf_source": "official 8-bit -masked-img.png (step-2319 checkpoint no longer on disk)",
           "envs": {}}
    for env in ENVS:
        gsa = np.load(os.path.join(FLOAT, f"gs_{env}.npz"))
        idxs = gsa["image_idx"]
        res = {r: {"n": 0, "sse_gs": 0.0, "sse_nerf": 0.0,
                   "sum_gs": 0.0, "sum_nerf": 0.0} for r in REGIONS}
        ps = {"gs": [], "nerf": []}
        for k, i in enumerate(idxs):
            stem = f"{int(i):04d}"
            png = cv2.imread(os.path.join(NFMET, env, f"{int(i):06d}-masked-img.png"))
            if png is None:
                raise FileNotFoundError(os.path.join(NFMET, env, f"{int(i):06d}-masked-img.png"))
            png = png[..., ::-1].astype(np.float32) / 255.0
            h, w = png.shape[:2]
            gt = png[:, :w // 2][..., :3]   # the eval's own GT (8-bit sRGB)
            n = png[:, w // 2:][..., :3]    # NeRF prediction (8-bit sRGB, approximate)
            m = cv2.imread(os.path.join(DATA + env, "masks", stem + ".png"),
                           cv2.IMREAD_UNCHANGED)[..., 0] > 128
            g = srgb(gsa["rgb"][k].astype(np.float32))
            y = lum(gt)
            er = cv2.erode(m.astype(np.uint8), np.ones((2 * RING + 1, 2 * RING + 1), np.uint8)) > 0
            ring = m & ~er
            interior = m & er
            vals = y[interior]
            q20, q80 = np.quantile(vals, [0.2, 0.8])
            regs = {"contour": ring,
                    "low20": interior & (y <= q20),
                    "mid60": interior & (y > q20) & (y <= q80),
                    "high20": interior & (y > q80)}
            for arm, im in (("gs", g), ("nerf", n)):
                se = ((im[m] - gt[m]) ** 2)
                ps[arm].append(float(10 * np.log10(1.0 / max(se.mean(), 1e-20))))
            for r, rm in regs.items():
                d = res[r]
                d["n"] += int(rm.sum())
                d["sse_gs"] += float(((g[rm] - gt[rm]) ** 2).sum())
                d["sse_nerf"] += float(((n[rm] - gt[rm]) ** 2).sum())
                d["sum_gs"] += float(lum(g[rm] - gt[rm]).sum())
                d["sum_nerf"] += float(lum(n[rm] - gt[rm]).sum())
        npx = sum(res[r]["n"] for r in REGIONS)
        mg = json.load(open(os.path.join(GSMET, env, "metric.json")))["results"]["psnr"]
        mn = json.load(open(os.path.join(NFMET, env, "metric.json")))["results"]["psnr"]
        env_rep = {"pixels": npx,
                   "psnr_gs_float": float(np.mean(ps["gs"])),
                   "psnr_nerf_png_approx": float(np.mean(ps["nerf"])),
                   "psnr_gap_png_approx": float(np.mean(ps["gs"]) - np.mean(ps["nerf"])),
                   "psnr_gs_official": mg, "psnr_nerf_official": mn,
                   "psnr_gap_official": mg - mn, "regions": {}}
        for r in REGIONS:
            d = res[r]
            env_rep["regions"][r] = {
                "share": d["n"] / npx,
                "gs_signed_lum_residual": d["sum_gs"] / max(d["n"], 1),
                "nerf_signed_lum_residual": d["sum_nerf"] / max(d["n"], 1),
                "sse_gs": d["sse_gs"], "sse_nerf": d["sse_nerf"],
                "sse_diff_gs_minus_nerf": d["sse_gs"] - d["sse_nerf"]}
        tot = sum(env_rep["regions"][r]["sse_diff_gs_minus_nerf"] for r in REGIONS)
        for r in REGIONS:
            x = env_rep["regions"][r]
            x["share_of_sse_gap"] = x["sse_diff_gs_minus_nerf"] / tot if tot else None
        rep["envs"][env] = env_rep
        print(env, {k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in env_rep.items() if k != "regions"})
        for r in REGIONS:
            print(" ", r, {k: round(v, 4) for k, v in env_rep["regions"][r].items()})
    json.dump(rep, open(os.path.join(FLOAT, "summary_v2.json"), "w"), indent=2)
    print("wrote", os.path.join(FLOAT, "summary_v2.json"))


if __name__ == "__main__":
    main()
