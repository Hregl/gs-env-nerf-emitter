"""§5.4 figures."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"D:/projPaperNew/results/head_radial_54"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
C = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "L": "#8e44ad"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def load(n):
    return json.load(open(os.path.join(OUT, n)))


def fig_profile():
    z = np.load(os.path.join(OUT, "q_calib_gs.npz"))
    band = z["q_band"]          # (3, 13)
    ids = np.arange(4605, 4618)
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.1))
    bottom = np.zeros(13)
    for b, (lab, col) in enumerate((("R1", C["A"]), ("R2", C["B"]), ("R3", C["C"]))):
        share = band[b] / np.maximum(band.sum(0), 1e-30)
        ax[0].bar(ids, share, bottom=bottom, color=col, label=lab, width=0.75)
        bottom += share
    ax[0].set_xticks(ids[::2]); ax[0].tick_params(axis="x", labelsize=7, rotation=45)
    ax[0].set_ylabel("radial share of q_j"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("radial distribution of the per-row response", fontsize=9)
    for x in (4612,):
        ax[0].axvline(x - 0.5, color="k", lw=0.8, ls=":")
    total = band.sum(1)
    ax[1].bar(["R1", "R2", "R3"], total, color=[C["A"], C["B"], C["C"]], width=0.5)
    for i, v in enumerate(total):
        ax[1].text(i, v * 1.02, f"{v:.4f}", ha="center", fontsize=8)
    ax[1].set_ylabel("sum q over the 13 rows")
    ax[1].set_title("band totals", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_q_profile.png")); plt.close(fig)


def fig_integral():
    L = load("lights.json")
    z = np.load(os.path.join(OUT, "q_calib_gs.npz"))
    band = z["q_band"]
    import torch
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    w = 0.2
    for i, kind in enumerate("ABCL"):
        e = None
        ck = torch.load(os.path.join(OUT, "lights", f"{kind}.pt"), map_location="cpu",
                        weights_only=False)
        e = torch.clamp(0.5 + 0.28209479177387814 * ck["sh"].double()[:, 0, :], min=0)[4605:].numpy()
        vals = [float((band[b] @ e) @ np.array([0.2126, 0.7152, 0.0722]))
                for b in range(3)]
        ax.bar(np.arange(3) + (i - 1.5) * w, vals, w, color=C[kind], label=kind)
    ax.set_xticks(range(3)); ax.set_xticklabels(["R1", "R2", "R3"])
    ax.set_ylabel("near-lamp integral (luminance x sr)")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.set_title("radial energy distribution of the four lights", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_integral.png")); plt.close(fig)


def fig_frames():
    a = load("analysis.json")
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.3))
    for ax, host in zip(axs, ("gs", "nerf")):
        rows = a["hosts"][host]["per_frame_rows"]
        stems = sorted(rows["A"])
        x = np.arange(len(stems)); w = 0.27
        for i, (pair, col) in enumerate((("C-A", C["C"]), ("B-A", C["B"]), ("L-A", C["L"]))):
            aa, bb = pair.split("-")
            d = [rows[aa][s]["psnr"] - rows[bb][s]["psnr"] for s in stems]
            ax.bar(x + (i - 1) * w, d, w, color=col, label=pair)
        ax.axhline(0, color="k", lw=0.7)
        ax.axhline(0.2, color="0.55", lw=0.8, ls=":")
        ax.set_xticks(x); ax.set_xticklabels(stems, rotation=60, fontsize=6.5)
        ax.set_ylabel("foreground PSNR delta (dB)")
        ax.set_title(host.upper() + " object (seed mean); dotted = +0.20 bar", fontsize=9)
        ax.legend(frameon=False, fontsize=7.5, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_frames.png")); plt.close(fig)


def fig_groups():
    a = load("analysis.json")
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2))
    for ax, host in zip(axs, ("gs", "nerf")):
        g = a["hosts"][host]["groups"]
        groups = sorted(g["A"], key=float)
        x = np.arange(len(groups)); w = 0.2
        for i, L in enumerate("ABCL"):
            ax.bar(x + (i - 1.5) * w, [g[L][k] for k in groups], w, color=C[L], label=L)
        ax.set_xticks(x); ax.set_xticklabels([f"{float(k):.0f} deg" for k in groups], fontsize=8)
        ax.set_ylabel("foreground PSNR (dB)"); ax.set_title(host.upper(), fontsize=9)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_groups.png")); plt.close(fig)


def fig_corering():
    a = load("analysis.json")
    h = a["hosts"]["gs"]["core_ring"]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    x = np.arange(3); w = 0.2
    for i, L in enumerate("ABCL"):
        vals = [h[f"{L}_core"], h[f"{L}_ring15"], h[f"{L}_ring5"]]
        ax.bar(x + (i - 1.5) * w, vals, w, color=C[L], label=L)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(["core", "ring 15 px", "ring 5 px"])
    ax.set_ylabel("linear luminance MSE")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.set_title("lamp-region linear MSE (both hosts identical)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_core_ring.png")); plt.close(fig)


def main():
    fig_profile(); fig_integral(); fig_frames(); fig_groups(); fig_corering()
    print("FIGS54 DONE")


if __name__ == "__main__":
    main()
