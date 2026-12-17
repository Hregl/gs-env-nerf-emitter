"""§5.10 figures (same validated palette as §5.9: blue #257de0, orange #f47230,
aqua #00b894)."""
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
TAGS = ["A", "O", "N", "D", "S", "J", "M", "ME", "MC", "JE", "JC", "JEC", "Q"]


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bfd0dd")
    ax.tick_params(colors=GRAY, length=0)
    ax.grid(axis="y", alpha=0.18)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=r"D:/projPaperNew/results/head_coverage_510/analysis510.json")
    ap.add_argument("--outdir", default=r"D:/projPaperNew/results/head_coverage_510")
    args = ap.parse_args()
    s = json.load(open(args.analysis))
    # Figure 1: absolute official PSNR
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    x = np.arange(len(TAGS))
    gs = [s["scores"]["gs"][t]["psnr"]["mean"] for t in TAGS]
    ne = [s["scores"]["nerf"][t]["psnr"]["mean"] for t in TAGS]
    ax.plot(x, gs, color=BLUE, lw=2, marker="o", ms=7, label="GS 物体宿主", zorder=3)
    ax.plot(x, ne, color=ORANGE, lw=2, marker="s", ms=7, label="NeRF 物体宿主", zorder=3)
    for i in range(len(TAGS)):
        ax.annotate(f"{gs[i]:.2f}", (i, gs[i]), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=INK, fontsize=7.5)
        ax.annotate(f"{ne[i]:.2f}", (i, ne[i]), textcoords="offset points",
                    xytext=(0, -15), ha="center", color=INK, fontsize=7.5)
    ax.set_xticks(x, TAGS, color=INK)
    ax.set_ylabel("官方 PSNR（dB，256 spp，双种子均值）", color=INK)
    ax.set_ylim(min(min(gs), min(ne)) - 0.45, max(max(gs), max(ne)) + 0.45)
    style(ax)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("§5.10 各模式官方 PSNR（16 内部帧 × 2 种子）", loc="left",
                 color=INK, fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_psnr510.png"), dpi=180, facecolor="white")
    plt.close(fig)
    # Figure 2: host-difference decomposition factors (M and J series)
    keys = [("mE0", "E0=b-a"), ("mE1", "E1=d-c"), ("mC0", "C0=c-a"),
            ("mC1", "C1=d-b"), ("mE", "E_M"), ("mC", "C_M"),
            ("mInt", "Int_M"), ("jE", "E_J"), ("jC", "C_J"), ("jInt", "Int_J")]
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    y = np.arange(len(keys))
    means = [s["host_diff"]["psnr"][k]["mean"] for k, _ in keys]
    lo = [m - s["host_diff"]["psnr"][k]["ci_boot"][0] for m, (k, _) in zip(means, keys)]
    hi = [s["host_diff"]["psnr"][k]["ci_boot"][1] - m for m, (k, _) in zip(means, keys)]
    cols = [BLUE] * 6 + [ORANGE] * 3 + [AQUA]
    ax.barh(y, means, color=cols, alpha=0.85, height=0.62)
    ax.errorbar(means, y, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.2,
                capsize=3, zorder=4)
    ax.axvline(0, color=INK, lw=1.0)
    ax.set_yticks(y, [lab for _, lab in keys], color=INK)
    ax.set_xlabel("宿主差异 H(x) = x_NeRF − x_GS（dB，PSNR 配对）", color=INK)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#bfd0dd")
    ax.tick_params(colors=GRAY, length=0)
    ax.grid(axis="x", alpha=0.18)
    ax.set_title("§5.10 N−O 宿主差异分解（误差线：bootstrap 95%）", loc="left",
                 color=INK, fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_decomposition510.png"), dpi=180,
                facecolor="white")
    plt.close(fig)
    # Figure 3: Q vs S/D/A/N paired contrasts both hosts
    pairs = ["Q-S", "Q-D", "Q-A", "Q-N", "Q-J", "J-S", "J-D", "J-A"]
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    width = 0.36
    x = np.arange(len(pairs))
    gs_m = [s["contrasts"]["gs"][p]["psnr"]["mean"] for p in pairs]
    ne_m = [s["contrasts"]["nerf"][p]["psnr"]["mean"] for p in pairs]
    ax.bar(x - width / 2, gs_m, width, color=BLUE, label="GS 宿主")
    ax.bar(x + width / 2, ne_m, width, color=ORANGE, label="NeRF 宿主")
    for i, p in enumerate(pairs):
        for off, h, m in ((-width / 2, "gs", gs_m[i]), (width / 2, "nerf", ne_m[i])):
            ax.plot([i + off, i + off], s["contrasts"][h][p]["psnr"]["ci_boot"],
                    color=INK, lw=1.1)
    ax.axhline(0, color=INK, lw=1.0)
    ax.set_xticks(x, pairs, color=INK)
    ax.set_ylabel("配对 PSNR 变化（dB）", color=INK)
    style(ax)
    ax.legend(frameon=False)
    ax.set_title("§5.10 Q 与 S/D/A/N 的配对对比（误差线：bootstrap 95%）", loc="left",
                 color=INK, fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_Q510.png"), dpi=180, facecolor="white")
    plt.close(fig)
    print("[figures510] wrote fig_psnr510.png fig_decomposition510.png fig_Q510.png")


if __name__ == "__main__":
    main()
