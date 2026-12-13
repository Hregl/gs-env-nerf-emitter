"""§4.2 zero-training roughness sweep on the GS u320 Teapot checkpoint.

Compares the trained roughness (0.3097) with the NeRF-recovered value (0.2436)
and the dataset GT (0.2000) while keeping SDF, base colour, cameras, sampling
and evaluation fixed.

Main criterion: the three-environment relight (eval.py defaults, effective
512 spp).  Secondary: the fixed 0129/0139 highlight and silhouette crops from
results/teapot_prediff_compare/selection.json, rendered with the same 256 spp
+ denoise protocol for each variant, plus the relight PNGs written by eval.py.

Outputs: results/teapot_rough_sweep/{metrics.json, figure_crops.png,
figure_relight.png}
"""
import json
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
OUT = r"D:/projPaperNew/results/teapot_rough_sweep"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
ARMS = [
    ("GS 0.3097", "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"),
    ("GS 0.2436", "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320_r2436"),
    ("GS 0.2000", "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320_r2000"),
]
NOVEL = {
    "GS 0.3097": REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/novel256",
    "GS 0.2436": OUT + "/novel256_r2436",
    "GS 0.2000": OUT + "/novel256_r2000",
}
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
NERF_DIR = REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/novel_view"
SEL = r"D:/projPaperNew/results/teapot_prediff_compare/selection.json"


def srgb(x):
    limit = 0.0031308
    y = np.where(x > limit, 1.055 * np.maximum(x, 0.0) ** (1 / 2.4) - 0.055, 12.92 * x)
    return np.clip(y, 0, 1)


def load_exr(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    # ---- relight metrics
    rep = {"arms": {}, "envs": list(ENVS)}
    for name, exp in ARMS:
        base = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1")
        row = {}
        for e in ENVS:
            p = os.path.join(base, e, "metric.json")
            if not os.path.exists(p):
                row[e] = None
                continue
            d = json.load(open(p))["results"]
            row[e] = {k: d[k] for k in ("psnr", "ssim", "lpips")}
        vals = [row[e]["psnr"] for e in ENVS if row[e]]
        rep["arms"][name] = {"experiment": exp, "relight": row,
                             "mean_psnr": float(np.mean(vals)) if len(vals) == 3 else None}
        print(name, {e: (None if row[e] is None else round(row[e]["psnr"], 4)) for e in ENVS},
              "mean", None if rep["arms"][name]["mean_psnr"] is None
              else round(rep["arms"][name]["mean_psnr"], 4), flush=True)
    if len(rep["arms"]) == 3 and all(v["mean_psnr"] is not None for v in rep["arms"].values()):
        ref = rep["arms"]["GS 0.3097"]["mean_psnr"]
        rep["gain_vs_trained"] = {
            "GS 0.2436": rep["arms"]["GS 0.2436"]["mean_psnr"] - ref,
            "GS 0.2000": rep["arms"]["GS 0.2000"]["mean_psnr"] - ref,
        }
        rep["gain_per_env"] = {
            name: {e: rep["arms"][name]["relight"][e]["psnr"] - rep["arms"]["GS 0.3097"]["relight"][e]["psnr"]
                   for e in ENVS}
            for name in ("GS 0.2436", "GS 0.2000")}
    json.dump(rep, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)

    # ---- fixed crops
    sel = json.load(open(SEL))
    rows = [r for r in sel["rows"]]
    vmax = float(sel.get("error_vmax", 0.2242))
    have_variants = all(os.path.exists(os.path.join(d, "0129.exr")) for d in NOVEL.values()
                        if d != NOVEL["GS 0.3097"])
    if not have_variants:
        print("variant EXRs missing; skipped crop figure")
        return
    cache = {}

    def get(f):
        if f not in cache:
            gt = srgb(load_exr(os.path.join(DATA, "images", f + ".exr")))
            m = cv2.imread(os.path.join(DATA, "masks", f + ".png"), cv2.IMREAD_UNCHANGED)[..., 0] > 128
            imgs = {"GT": gt, "NeRF": srgb(load_exr(os.path.join(NERF_DIR, f + ".exr")))}
            for name in NOVEL:
                imgs[name] = srgb(load_exr(os.path.join(NOVEL[name], f + ".exr")))
            errs = {k: np.abs(v - gt).mean(-1) * m for k, v in imgs.items() if k != "GT"}
            cache[f] = (gt, m, imgs, errs)
        return cache[f]

    def crop(im, cy, cx, half):
        y0 = max(0, cy - half); y1 = min(im.shape[0], cy + half)
        x0 = max(0, cx - half); x1 = min(im.shape[1], cx + half)
        return im[y0:y1, x0:x1]

    cols = ["GT", "NeRF", "GS 0.3097", "GS 0.2436", "GS 0.2000",
            "err 0.3097", "err 0.2436", "err 0.2000"]
    fig, axes = plt.subplots(len(rows), len(cols),
                             figsize=(2.6 * len(cols), 2.6 * len(rows)), constrained_layout=True)
    pcm = None
    for r, (f, region, cy, cx, half) in enumerate(rows):
        cy, cx, half = int(cy), int(cx), int(half)
        gt, m, imgs, errs = get(f)
        ax = axes[r]
        ax[0].imshow(crop(gt, cy, cx, half))
        for c, key in enumerate(("NeRF", "GS 0.3097", "GS 0.2436", "GS 0.2000"), start=1):
            ax[c].imshow(crop(imgs[key], cy, cx, half))
        for c, key in enumerate(("GS 0.3097", "GS 0.2436", "GS 0.2000"), start=5):
            mm = np.ma.masked_where(~crop(m, cy, cx, half).astype(bool), crop(errs[key], cy, cx, half))
            pcm = ax[c].imshow(mm, cmap="inferno", vmin=0, vmax=vmax)
            ax[c].set_facecolor("0.85")
            # white box marks the fixed crop in the error panel? kept clean
        for c in range(len(cols)):
            ax[c].set_xticks([]); ax[c].set_yticks([])
            if r == 0:
                ax[c].set_title(cols[c], fontsize=9)
        ax[0].set_ylabel(f"{f} {region}", fontsize=9)
    fig.colorbar(pcm, ax=axes[:, 5:].ravel().tolist(), shrink=0.5,
                 label="mean |sRGB error| (shared scale)")
    fig.suptitle("Roughness sweep on the fixed u320 checkpoint: fixed 0129/0139 crops "
                 "(highlight / silhouette), same sampling and evaluation", fontsize=11)
    fig.savefig(os.path.join(OUT, "figure_crops.png"), dpi=150)
    plt.close(fig)

    # ---- relight image grid (eval.py writes GT | prediction side by side)
    fig, axes = plt.subplots(len(ENVS), len(ARMS),
                             figsize=(2.9 * len(ARMS), 2.9 * len(ENVS)), constrained_layout=True)
    for r, e in enumerate(ENVS):
        for c, (name, exp) in enumerate(ARMS):
            p = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1", e, "000000-img.png")
            if os.path.exists(p):
                axes[r, c].imshow(cv2.imread(p)[..., ::-1])
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(name, fontsize=9)
            if c == 0:
                axes[r, c].set_ylabel(e, fontsize=9)
    fig.suptitle("Relight frame 0000 (GT | prediction) for the roughness sweep", fontsize=11)
    fig.savefig(os.path.join(OUT, "figure_relight.png"), dpi=150)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
