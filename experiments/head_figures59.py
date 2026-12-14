"""§5.9 figures (validated palette: blue #257de0, orange #f47230, aqua #00b894)."""
import argparse
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK JP", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 10})
INK = "#152f47"
GRAY = "#4a6379"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
TAGS = ["A256", "O256", "Z256", "L256", "D256", "S256", "J256", "N256"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=r"D:/projPaperNew/results/head_direction_59/summary59.json")
    ap.add_argument("--outdir", default=r"D:/projPaperNew/results/head_direction_59")
    args = ap.parse_args()
    s = json.load(open(args.summary))
    # Figure 1: absolute official PSNR by mode and host
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    x = np.arange(len(TAGS))
    gs = [s["scores"]["gs"]["means"][t]["psnr"] for t in TAGS]
    ne = [s["scores"]["nerf"]["means"][t]["psnr"] for t in TAGS]
    ax.plot(x, gs, color=BLUE, lw=2, marker="o", ms=8, label="GS 物体宿主", zorder=3)
    ax.plot(x, ne, color=ORANGE, lw=2, marker="s", ms=8, label="NeRF 物体宿主", zorder=3)
    for i in range(len(TAGS)):
        ax.annotate(f"{gs[i]:.2f}", (i, gs[i]), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=INK, fontsize=8)
        ax.annotate(f"{ne[i]:.2f}", (i, ne[i]), textcoords="offset points",
                    xytext=(0, -16), ha="center", color=INK, fontsize=8)
    ax.set_xticks(x, TAGS, color=INK)
    ax.set_ylabel("官方 PSNR（dB，256 spp，双种子均值）", color=INK)
    ax.set_ylim(min(min(gs), min(ne)) - 0.35, max(max(gs), max(ne)) + 0.35)
    ax.grid(axis="y", alpha=0.18)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bfd0dd")
    ax.tick_params(colors=GRAY, length=0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("§5.9 各模式官方 PSNR（16 内部帧 × 2 种子）", loc="left",
                 color=INK, fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_psnr59.png"), dpi=180,
                facecolor="white")
    plt.close(fig)
    # Figure 2: paired contrasts per host
    keys = ["J-D", "J-S", "J-A", "D-A", "S-A", "J-N", "zero_marginal", "lit_marginal"]
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)
    for ax, h, col, title in ((axs[0], "gs", BLUE, "GS 物体宿主"),
                              (axs[1], "nerf", ORANGE, "NeRF 物体宿主")):
        sc = s["scores"][h]
        y = np.arange(len(keys))
        for i, k in enumerate(keys):
            if k not in sc:
                continue
            fr = np.array([sc[k]["frame_db"][f] for f in sc[k]["frame_db"]])
            ax.scatter(fr, np.full_like(fr, i) + np.linspace(-0.18, 0.18, len(fr)),
                       s=16, color=col, alpha=0.35, edgecolors="none", zorder=2)
            m = sc[k]["mean"]["psnr"]
            ax.scatter([m], [i], s=70, color=AQUA, marker="D", zorder=4)
        ax.axvline(0, color=INK, lw=1.0)
        ax.set_yticks(y, keys, color=INK)
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold")
        ax.set_xlabel("官方 PSNR 变化（dB）", color=INK)
        ax.grid(axis="x", alpha=0.18)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#bfd0dd")
        ax.tick_params(colors=GRAY, length=0)
    fig.suptitle("§5.9 配对逐帧对比（小点：16 帧；菱形：均值）", x=0.01,
                 ha="left", color=INK, fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(args.outdir, "fig_contrasts59.png"), dpi=180,
                facecolor="white")
    plt.close(fig)
    print("[figures59] wrote fig_psnr59.png fig_contrasts59.png")


if __name__ == "__main__":
    main()
