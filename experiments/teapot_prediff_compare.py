"""Figure: GT | complete NeRF | GS u320 | shared-scale error maps.

Frames are chosen by the per-frame PSNR difference (GS - NeRF) among the 20
held-out frames: the minimum, the median and the maximum.  Predicted and GT
EXRs are linear; they are converted with the metric's own
linear_to_srgb (clamp tonemapper), the GT is clamped to [0,1], and errors are
masked to the foreground and displayed on one shared colour scale.

Also writes two zoom panels for the worst and median frames: a specular
highlight crop (brightest GT foreground pixel) and a silhouette crop (largest
GT foreground-mask edge gradient).

Outputs (results/teapot_prediff_compare/):
  figure_psnr_frames.png, figure_zoom.png, selection.json
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
NERF_DIR = REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/novel_view"
GS_DIR = (REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
          "/sdf-nerfacto/v1/novel256")
GS_JSON = GS_DIR + "/official.json"
REF_JSON = r"D:/projPaperNew/results/teapot_metric_lock/complete_exr_official.json"
OUT = r"D:/projPaperNew/results/teapot_prediff_compare"
FRAMES = ["0009", "0019", "0029", "0039", "0049", "0059", "0069", "0079", "0089",
          "0099", "0109", "0119", "0129", "0139", "0149", "0159", "0169", "0179",
          "0189", "0198"]


def srgb(x):
    limit = 0.0031308
    y = np.where(x > limit, 1.055 * np.maximum(x, 0.0) ** (1 / 2.4) - 0.055, 12.92 * x)
    return np.clip(y, 0, 1)


def load_exr(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    return im[..., :3][..., ::-1].astype(np.float32)  # BGR -> RGB, linear


def main():
    os.makedirs(OUT, exist_ok=True)
    gs = json.load(open(GS_JSON))
    ref = json.load(open(REF_JSON))
    gs_psnr = {os.path.splitext(r["file"])[0]: r["psnr"] for r in gs["per_frame"]}
    ref_psnr = dict(zip(FRAMES, ref["psnr"]))
    diff = {f: gs_psnr[f] - ref_psnr[f] for f in FRAMES}
    order = sorted(FRAMES, key=lambda f: diff[f])
    pick = {"min": order[0], "median": order[len(order) // 2], "max": order[-1]}

    data = {}
    for f in set(pick.values()):
        gt = srgb(load_exr(os.path.join(DATA, "images", f + ".exr")))
        m = cv2.imread(os.path.join(DATA, "masks", f + ".png"), cv2.IMREAD_UNCHANGED)[..., 0] > 128
        n = srgb(load_exr(os.path.join(NERF_DIR, f + ".exr")))
        g = srgb(load_exr(os.path.join(GS_DIR, f + ".exr")))
        nerr = np.abs(n - gt).mean(-1) * m
        gerr = np.abs(g - gt).mean(-1) * m

        def fg(img):
            out = np.full_like(img, 0.85)
            out[m] = img[m]
            return out

        data[f] = {"gt": fg(gt), "gtraw": gt, "mask": m, "nerf": fg(n), "gs": fg(g),
                   "nerr": nerr, "gerr": gerr}
    vmax = float(np.percentile(np.concatenate([
        np.concatenate([data[f]["nerr"][data[f]["mask"]], data[f]["gerr"][data[f]["mask"]]])
        for f in data]), 99.5))
    vmax = max(vmax, 0.02)

    # --- Figure A: three frames, five columns
    cols = ["GT", "complete NeRF", f"GS u320"]
    fig, axes = plt.subplots(3, 5, figsize=(17, 10.4), constrained_layout=True)
    for r, key in enumerate(("min", "median", "max")):
        f = pick[key]
        d = data[f]
        ax = axes[r]
        ax[0].imshow(d["gt"])
        ax[1].imshow(d["nerf"])
        ax[2].imshow(d["gs"])
        for c, (im, name) in enumerate(((d["nerr"], "NeRF |err|"), (d["gerr"], "GS |err|"))):
            m = np.ma.masked_where(~d["mask"], im)
            pcm = ax[3 + c].imshow(m, cmap="inferno", vmin=0, vmax=vmax)
            ax[3 + c].set_facecolor("0.85")
        titles = [f"GT {f}", f"NeRF {ref_psnr[f]:.2f} dB", f"GS {gs_psnr[f]:.2f} dB",
                  f"NeRF error (shared scale)", f"GS error"]
        for c in range(5):
            ax[c].set_xticks([]); ax[c].set_yticks([])
            ax[c].set_title(titles[c], fontsize=10)
        ax[0].set_ylabel(f"$\\Delta$ = {diff[f]:+.2f} dB", fontsize=11)
    fig.colorbar(pcm, ax=axes[:, 3:].ravel().tolist(), shrink=0.6,
                 label="mean |sRGB error| per pixel (foreground only)")
    fig.suptitle("Teapot held-out novel views, foreground only (the official metric is "
                 "foreground-only): GT, complete NeRF, GS u320 - frames at min / median / max "
                 "of the per-frame PSNR difference", fontsize=12)
    fig.savefig(os.path.join(OUT, "figure_psnr_frames.png"), dpi=150)
    plt.close(fig)

    # --- Figure B: highlight and silhouette crops for worst and median frames
    def crops(f):
        d = data[f]
        lum = d["gtraw"].mean(-1)
        ys, xs = np.nonzero(d["mask"])
        hy, hx = ys[np.argmax(lum[ys, xs])], xs[np.argmax(lum[ys, xs])]
        # silhouette: mask boundary with the largest GT luminance gradient
        mask_u8 = d["mask"].astype(np.uint8) * 255
        edge = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8)) - cv2.erode(mask_u8, np.ones((7, 7), np.uint8))
        gy, gx = np.gradient(lum)
        gmag = np.hypot(gy, gx)
        ey, ex = np.nonzero(edge > 0)
        k = np.argmax(gmag[ey, ex])
        sy, sx = ey[k], ex[k]
        return {"highlight": (hy, hx, 80), "silhouette": (sy, sx, 110)}

    def crop(im, cy, cx, half):
        y0 = max(0, cy - half); y1 = min(im.shape[0], cy + half)
        x0 = max(0, cx - half); x1 = min(im.shape[1], cx + half)
        return im[y0:y1, x0:x1], (y0, y1, x0, x1)

    rows = []
    for key in ("min", "median"):
        f = pick[key]
        for region, (cy, cx, half) in crops(f).items():
            rows.append((f, region, cy, cx, half))
    fig, axes = plt.subplots(len(rows), 5, figsize=(17, 3.4 * len(rows)), constrained_layout=True)
    for r, (f, region, cy, cx, half) in enumerate(rows):
        d = data[f]
        ax = axes[r]
        gtc, box = crop(d["gt"], cy, cx, half)
        ax[0].imshow(gtc)
        ax[1].imshow(crop(d["nerf"], cy, cx, half)[0])
        ax[2].imshow(crop(d["gs"], cy, cx, half)[0])
        for c, src in enumerate(("nerr", "gerr")):
            im = crop(d["nerr"] if src == "nerr" else d["gerr"], cy, cx, half)[0]
            msk = crop(d["mask"], cy, cx, half)[0]
            m = np.ma.masked_where(~msk, im)
            pcm = ax[3 + c].imshow(m, cmap="inferno", vmin=0, vmax=vmax)
            ax[3 + c].set_facecolor("0.85")
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        ax[0].set_title(f"{f} {region}", fontsize=10)
        ax[1].set_title("NeRF", fontsize=10)
        ax[2].set_title("GS u320", fontsize=10)
        ax[3].set_title("NeRF error", fontsize=10)
        ax[4].set_title("GS error", fontsize=10)
        ax[0].set_ylabel(f"$\\Delta$ {diff[f]:+.2f} dB", fontsize=10)
    fig.colorbar(pcm, ax=axes[:, 3:].ravel().tolist(), shrink=0.5, label="mean |sRGB error|")
    fig.suptitle("Zoom: specular highlight and silhouette (worst and median PSNR-difference frames)",
                 fontsize=12)
    fig.savefig(os.path.join(OUT, "figure_zoom.png"), dpi=150)
    plt.close(fig)

    json.dump({"picked": pick, "diff": diff, "gs_psnr": gs_psnr, "nerf_psnr": ref_psnr,
               "error_vmax": vmax, "rows": [list(map(str, r)) for r in rows]},
              open(os.path.join(OUT, "selection.json"), "w"), indent=2)
    print("picked", pick, "vmax", round(vmax, 4))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
