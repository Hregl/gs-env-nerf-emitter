"""§5.5 figures: level/spatial effects, T-F-P groups, error maps."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"D:/projPaperNew/results/head_capacity_55"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
C = {"A": "#257de0", "B": "#f47230", "G": "#00b894", "U": "#8e44ad",
     "T": "#e67e22", "F": "#c0392b", "P": "#7f8c8d"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def load(n):
    p = os.path.join(OUT, n)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_level():
    a = load("analysis55.json")
    if not a:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.2))
    for ax, h in zip(axs, ("gs", "nerf")):
        hp = a["hosts"].get(h)
        if not hp:
            continue
        keys = ["B-A", "G-A", "U-A", "B-G", "B-U"]
        vals = [hp["paired"][k]["mean"] for k in keys]
        ax.bar(range(len(keys)), vals, color=[C["B"], C["G"], C["U"], C["B"], C["U"]])
        for i, v in enumerate(vals):
            ax.text(i, v + np.sign(v) * 0.01, f"{v:+.3f}", ha="center", fontsize=7.5)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(
            ["B-A\n(dim+shape)", "G-A\n(dim only)", "U-A\n(shape only)",
             "B-G\n(shape)", "B-U\n(level)"], fontsize=7)
        ax.set_ylabel("paired PSNR delta (dB)")
        ax.set_title(h.upper() + " object", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_level_spatial.png")); plt.close(fig)


def fig_tfp():
    a = load("analysis55.json")
    if not a:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.2))
    for ax, h in zip(axs, ("gs", "nerf")):
        hp = a["hosts"].get(h)
        if not hp or "T-A" not in hp["paired"]:
            continue
        keys = ["T-A", "F-A", "P-A", "F-T", "F-P"]
        vals = [hp["paired"][k]["mean"] for k in keys]
        err = np.array([[hp["paired"][k]["mean"] - hp["paired"][k]["lo"],
                         hp["paired"][k]["hi"] - hp["paired"][k]["mean"]] for k in keys]).T
        ax.bar(range(len(keys)), vals, color=[C["T"], C["F"], C["P"], C["T"], C["P"]])
        ax.errorbar(range(len(keys)), vals, yerr=err, fmt="none", ecolor="k", capsize=3)
        ax.axhline(0, color="k", lw=0.7); ax.axhline(0.2, color="0.6", lw=0.8, ls=":")
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(
            ["T-A", "F-A", "P-A", "F-T", "F-P"], fontsize=7.5)
        ax.set_title(h.upper() + " object", fontsize=9)
        ax.set_ylabel("paired PSNR delta (dB)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_tfp.png")); plt.close(fig)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def fig_maps():
    stems = [s for s in ("0104", "0116", "0041", "0178")
             if os.path.exists(os.path.join(OUT, "eval", "gs_A_lin.npz"))]
    if not stems:
        return
    zs = {}
    for L in ("A", "F"):
        p = os.path.join(OUT, "eval", f"gs_{L}_lin.npz")
        if os.path.exists(p):
            zs[L] = np.load(p)
    if len(zs) < 2:
        return
    fig, axs = plt.subplots(len(stems), 3, figsize=(9.0, 2.4 * len(stems)))
    for i, stem in enumerate(stems):
        imgs = {}
        for j, L in enumerate(("A", "F")):
            k = f"{stem}_1_den"
            if k not in zs[L]:
                continue
            imgs[L] = _srgb(zs[L][k][..., :3].astype(np.float32))
            axs[i, j].imshow(imgs[L]); axs[i, j].axis("off")
            axs[i, j].set_title(f"{stem} {L}", fontsize=8)
        if len(imgs) < 2:
            continue
        d = np.abs(imgs["F"] - imgs["A"]).max(-1)
        im = axs[i, 2].imshow(d, cmap="magma", vmin=0, vmax=max(float(np.percentile(d, 99.5)), 1e-3))
        axs[i, 2].set_title(f"{stem} |F-A|", fontsize=8); axs[i, 2].axis("off")
        plt.colorbar(im, ax=axs[i, 2], fraction=0.04)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_error_maps.png")); plt.close(fig)


def main():
    fig_level(); fig_tfp(); fig_maps()
    print("FIGS55 DONE")


if __name__ == "__main__":
    main()
