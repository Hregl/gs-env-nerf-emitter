"""§5.6 figures: corrected factorial, candidate deltas, 180-degree frames, 0128."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"D:/projPaperNew/results/head_attribution_56"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
C = {"A": "#257de0", "Gn": "#00b894", "Un": "#8e44ad", "B": "#f47230",
     "F": "#c0392b", "P": "#7f8c8d", "H": "#16a085", "M": "#2c3e50"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def bar(ax, keys, vals, labels, color, ci=None):
    x = np.arange(len(keys))
    ax.bar(x, vals, color=[color[k] for k in keys])
    if ci is not None:
        e = np.array([[v - c[0], c[1] - v] for v, c in zip(vals, ci)]).T
        ax.errorbar(x, vals, yerr=e, fmt="none", ecolor="k", capsize=3, lw=0.8)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.01 if v >= 0 else -0.01), f"{v:+.3f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)


def main():
    a = json.load(open(os.path.join(OUT, "analysis56.json")))
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.4))
    for ax, h in zip(axs, ("gs", "nerf")):
        hp = a["hosts"][h]
        f = hp.get("factorial_B") or {}
        g = hp.get("factorial_F") or {}
        names = ["level", "spatial", "interaction"]
        vals = [f.get(n, {}).get("mean", np.nan) for n in names] + \
               [g.get(n, {}).get("mean", np.nan) for n in names]
        x = np.arange(6)
        ax.bar(x, vals, color=["#f47230"] * 3 + ["#c0392b"] * 3)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v + 0.01 * np.sign(v), f"{v:+.3f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=7)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(["B level", "B spatial", "B inter.", "F level",
                            "F spatial", "F inter."], fontsize=7)
        ax.set_ylabel("paired PSNR delta (dB)")
        ax.set_title(h.upper() + " object", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig56_factorial.png")); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.4))
    for ax, h in zip(axs, ("gs", "nerf")):
        hp = a["hosts"][h]
        keys = ["Gn-A", "Un-A", "B-A", "P-A", "H-A", "F-A", "M-A"]
        vals = [hp["paired"][k]["mean"] if k in hp["paired"] else np.nan for k in keys]
        ci = [hp["paired"][k]["ci95"] if k in hp["paired"] else (np.nan, np.nan) for k in keys]
        cols = {"Gn-A": C["Gn"], "Un-A": C["Un"], "B-A": C["B"], "P-A": C["P"],
                "H-A": C["H"], "F-A": C["F"], "M-A": C["M"]}
        bar(ax, keys, vals, keys, cols, ci)
        ax.set_ylabel("paired PSNR delta vs A (dB)")
        ax.set_title(h.upper() + " object", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig56_candidates.png")); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.4))
    frames = ["0104", "0116", "0128", "0141"]
    for ax, h in zip(axs, ("gs", "nerf")):
        hp = a["hosts"][h]
        w = 0.25
        for i, k in enumerate(["F-A", "H-A", "M-A"]):
            d = hp["paired"].get(k, {}).get("key", {})
            vals = [d.get(f, np.nan) for f in frames]
            ax.bar(np.arange(4) + (i - 1) * w, vals, width=w, label=k,
                   color=C[k.split("-")[0]])
        ax.axhline(0, color="k", lw=0.7); ax.set_xticks(range(4)); ax.set_xticklabels(frames)
        ax.set_ylabel("paired PSNR delta (dB)"); ax.set_title(h.upper() + " 180-deg views", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig56_180.png")); plt.close(fig)

    # 0128 A/F display and difference
    try:
        zA = np.load(os.path.join(OUT, "eval", "gs_A_lin.npz"))
        zF = np.load(os.path.join(OUT, "eval", "gs_F_lin.npz"))
        def srgb(x):
            x = np.clip(x, 0, 1)
            return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                                    1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)
        ia = srgb(zA["0128_1_den"][..., :3].astype(np.float32))
        iff = srgb(zF["0128_1_den"][..., :3].astype(np.float32))
        d = np.abs(iff - ia).max(-1)
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2))
        axs[0].imshow(ia); axs[0].set_title("0128 A", fontsize=8); axs[0].axis("off")
        axs[1].imshow(iff); axs[1].set_title("0128 F", fontsize=8); axs[1].axis("off")
        im = axs[2].imshow(d, cmap="magma", vmax=max(float(np.percentile(d, 99.5)), 1e-3))
        axs[2].set_title("|F-A| sRGB", fontsize=8); axs[2].axis("off")
        plt.colorbar(im, ax=axs[2], fraction=0.04)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig56_0128.png")); plt.close(fig)
    except Exception as ex:
        print("0128 figure skipped", repr(ex))
    print("FIGS56 DONE")


if __name__ == "__main__":
    main()
