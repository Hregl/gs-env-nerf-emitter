"""SS5.12 figures: per-frame SU-J/SU-SL, UC/UO conditional effects,
CT/CZ reachability and key-frame raw/den contour error maps."""
import json, os, sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = r"D:/projPaperNew"
OUT = ROOT + "/results/head_shared_512"
DATA = ROOT + "/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
HOSTS = ["gs", "nerf"]
CB = {"gs": "#0072B2", "nerf": "#E69F00", "SU": "#0072B2", "J": "#E69F00",
      "SL": "#009E73", "UC": "#CC79A7", "UO": "#D55E00"}


def rd(p):
    return json.load(open(p, encoding="utf-8"))


def main():
    sc = rd(OUT + "/scores512.json")
    an = rd(OUT + "/analysis512.json")
    # ---- overview figure ----
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    x = np.arange(len(FRAMES))
    ax = axes[0, 0]
    for h in HOSTS:
        ax.plot(x, sc["summary"][h]["SU-J"]["psnr"]["values"], "-o", ms=4,
                color=CB[h], label=f"{h} SU-J")
        ax.plot(x, sc["summary"][h]["SU-SL"]["psnr"]["values"], "--s", ms=3,
                color=CB[h], alpha=0.55, label=f"{h} SU-SL")
    ax.axhline(0, color="0.4", lw=1)
    ax.axhline(0.2, color="0.7", lw=1, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(FRAMES, rotation=60, fontsize=7)
    ax.set_ylabel("official PSNR difference (dB)")
    ax.set_title("Per-frame SU-J and SU-SL (16 internal frames)")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.25)
    ax = axes[0, 1]
    for h in HOSTS:
        ax.plot(x, sc["summary"][h]["UO-J"]["psnr"]["values"], "-o", ms=4,
                color=CB[h], label=f"{h} UO-J")
        ax.plot(x, sc["summary"][h]["SU-UC"]["psnr"]["values"], "--s", ms=3,
                color=CB[h], alpha=0.6, label=f"{h} SU-UC")
    ax.axhline(0, color="0.4", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(FRAMES, rotation=60, fontsize=7)
    ax.set_ylabel("official PSNR difference (dB)")
    ax.set_title("UC/UO conditional effects: UO-J and SU-UC")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.25)
    ax = axes[1, 0]
    w = 0.35
    vals_ct = [sc["summary"][h]["CT-J"]["psnr"]["mean"] for h in HOSTS]
    vals_cz = [sc["summary"][h]["CZ-J"]["psnr"]["mean"] for h in HOSTS]
    ax.bar(np.arange(2) - w / 2, vals_ct, w, color="#0072B2", label="CT-J")
    ax.bar(np.arange(2) + w / 2, vals_cz, w, color="#D55E00", label="CZ-J")
    ax.axhline(0, color="0.4", lw=1); ax.axhline(0.2, color="0.7", ls=":")
    ax.set_xticks([0, 1]); ax.set_xticklabels(HOSTS)
    ax.set_ylabel("mean official PSNR difference (dB)")
    ax.set_title("Reachability: CT-J vs CZ-J means")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
    ax = axes[1, 1]
    for h in HOSTS:
        fd = an["formal_diag"]["hosts"][h]
        ct_frac = []
        cz_frac = []
        for f in FRAMES:
            e = fd["per_frame_seed"][f"{f}_1"]
            cr = max(int(e["C_rows"]), 1)
            ct_frac.append(e["CT_rows"] / cr)
            cz_frac.append(e["CZ_rows"] / cr)
        ax.plot(x, ct_frac, "-o", ms=4, color=CB[h],
                label=f"{h} CT rows / C rows (seed1)")
        ax.plot(x, cz_frac, "--s", ms=3, color=CB[h], alpha=0.6,
                label=f"{h} CZ rows / C rows (seed1)")
    ax.set_xticks(x); ax.set_xticklabels(FRAMES, rotation=60, fontsize=7)
    ax.set_ylabel("fraction of C rows")
    ax.set_title("CT/CZ literal-touch row fractions")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.25)
    fig.tight_layout()
    p1 = OUT + "/fig512.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # ---- key-frame contour raw/den error maps ----
    def load_npz(host, tag):
        return np.load(os.path.join(OUT, "eval", f"{host}_{tag}256_lin.npz"))

    key_frames = ["0128", "0078"]
    fig, axes = plt.subplots(len(HOSTS) * len(key_frames), 2,
                             figsize=(11, 4.0 * len(HOSTS) * len(key_frames)))
    row = 0
    for h in HOSTS:
        zsu = load_npz(h, "SU")
        for f in key_frames:
            img = cv2.imread(os.path.join(DATA, "images", f + ".exr"), cv2.IMREAD_UNCHANGED)
            gt = img[..., :3][..., ::-1].astype(np.float64)
            m = cv2.imread(os.path.join(DATA, "masks", f + ".png"), cv2.IMREAD_GRAYSCALE)
            if m.shape != gt.shape[:2]:
                m = cv2.resize(m, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
            fg = m > 127
            lum_gt = gt @ Y
            raws = []; dens = []
            for seed in (1, 1001):
                raws.append((zsu[f"{f}_{seed}_raw"].astype(np.float64) - gt) @ Y)
                dens.append((zsu[f"{f}_{seed}_den"].astype(np.float64) - gt) @ Y)
            er = np.mean(raws, axis=0)
            ed = np.mean(dens, axis=0)
            for col, (e, name) in enumerate(((er, "raw"), (ed, "den"))):
                ax = axes[row, col] if len(HOSTS) * len(key_frames) > 1 else axes[col]
                vmax = float(np.percentile(np.abs(e), 99.0))
                vmax = max(vmax, 1e-6)
                im = ax.imshow(e, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
                ax.contour(fg.astype(float), levels=[0.5], colors="black", linewidths=0.6)
                ax.set_title(f"{h} frame {f} SU {name} luminance error vs GT (mean seeds)")
                ax.set_xticks([]); ax.set_yticks([])
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            row += 1
        zsu.close()
    fig.tight_layout()
    p2 = OUT + "/fig512_contours.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    print("[plot512] wrote", p1, p2)


if __name__ == "__main__":
    main()
