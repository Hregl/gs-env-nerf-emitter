"""§4.4 combine: did replacing the 0129 lobe normals remove the extra highlight?

Compares three renders of frame 0129 at 64 spp, seed 0, no denoise:
  none - original checkpoint
  gs   - override cells set to the SDF (GS) normal (hook neutrality control)
  gt   - override cells set to the nearest GT mesh normal

Main readout: signed luminance residual (render - GT, sRGB) and MAE inside the
lobe and control pixel sets (from results/teapot_0129_paths/paths.npz).

Outputs: results/teapot_0129_normals/{summary.json, figure.png}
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
OUT = r"D:/projPaperNew/results/teapot_0129_normals"
FRAME = "0129"


def srgb(x):
    limit = 0.0031308
    y = np.where(x > limit, 1.055 * np.maximum(x, 0.0) ** (1 / 2.4) - 0.055, 12.92 * x)
    return np.clip(y, 0, 1)


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def load_exr(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    z = np.load(r"D:/projPaperNew/results/teapot_0129_paths/paths.npz")
    lobe_pts = z["lobe"]
    ctrl_pts = z["control"]
    px, py = z["px"], z["py"]

    def pixset(mask_pts):
        m = np.zeros((512, 512), bool)
        m[py[mask_pts], px[mask_pts]] = True
        return m

    lobe, ctrl = pixset(lobe_pts), pixset(ctrl_pts)
    m = cv2.imread(os.path.join(DATA, "masks", FRAME + ".png"), cv2.IMREAD_UNCHANGED)[..., 0] > 128
    gt = srgb(load_exr(os.path.join(DATA, "images", FRAME + ".exr")))
    imgs = {k: srgb(np.load(os.path.join(OUT, f"render_{k}.npz"))["rgb"]) for k in ("none", "gs", "gt")}
    y_gt = lum(gt)
    rep = {"frame": FRAME, "spp": 64}
    rep["identity_hook"] = {
        "max_abs": float(np.abs(imgs["gs"] - imgs["none"]).max()),
        "mean_abs": float(np.abs(imgs["gs"] - imgs["none"])[m].mean()),
    }
    for k in imgs:
        r = lum(imgs[k]) - y_gt
        rep[k] = {
            "lobe_signed_mean": float(r[lobe].mean()),
            "lobe_mae": float(np.abs(r[lobe]).mean()),
            "control_signed_mean": float(r[ctrl].mean()),
            "control_mae": float(np.abs(r[ctrl]).mean()),
        }
    # deltas vs the original arm
    for k in ("gs", "gt"):
        rep[k]["delta_vs_none"] = {
            "lobe_signed_mean": rep[k]["lobe_signed_mean"] - rep["none"]["lobe_signed_mean"],
            "lobe_mae": rep[k]["lobe_mae"] - rep["none"]["lobe_mae"],
            "control_signed_mean": rep[k]["control_signed_mean"] - rep["none"]["control_signed_mean"],
            "control_mae": rep[k]["control_mae"] - rep["none"]["control_mae"],
        }
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=2)

    # figure around the error peak
    ys, xs = np.nonzero(lobe)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    half = 90
    y0, y1 = max(0, cy - half), min(512, cy + half)
    x0, x1 = max(0, cx - half), min(512, cx + half)
    fig, axes = plt.subplots(1, 6, figsize=(21, 4), constrained_layout=True)
    panels = [("GT", gt), ("original", imgs["none"]),
              ("GS normals (control)", imgs["gs"]), ("GT normals", imgs["gt"])]
    for ax, (t, im) in zip(axes[:4], panels):
        ax.imshow(im[y0:y1, x0:x1]); ax.set_title(t, fontsize=10)
    for ax, k in zip(axes[4:], ("none", "gt")):
        r = (lum(imgs[k]) - y_gt)[y0:y1, x0:x1] * m[y0:y1, x0:x1]
        v = 0.15
        pc = ax.imshow(np.ma.masked_where(~m[y0:y1, x0:x1], r), cmap="coolwarm", vmin=-v, vmax=v)
        ax.set_facecolor("0.85"); ax.set_title(f"signed residual: {k}", fontsize=10)
    fig.colorbar(pc, ax=axes[4:].tolist(), shrink=0.8, label="luminance residual (sRGB)")
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
    fig.savefig(os.path.join(OUT, "figure.png"), dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
