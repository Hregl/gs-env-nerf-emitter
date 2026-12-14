"""§5.8 figures: (a) per-frame A/O gap vs spp, (b) time-quality vs full N.

Series identity is encoded by hue and direct labels; the printed tables in
summary58.json are the table view.  Reference categorical slots 1-3
(blue/orange/aqua) passed the palette validator; the orange and aqua contrast
warning is relieved by always-visible direct labels.
"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"D:/projPaperNew"
OUT = ROOT + "/results/head_sampling_58"
INK = "#191919"
MUTED = "#666666"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 11,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED})


def load():
    s = json.load(open(f"{OUT}/scores58.json"))
    return s


def fig_gap(s):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.4))
    fig.subplots_adjust(left=.075, right=.97, top=.80, bottom=.13, wspace=.22)
    fig.text(.045, .935, "增加采样几乎不缩小 A 与 O 的差距", size=19,
             weight="bold", color=INK)
    fig.text(.045, .885, "官方 PSNR（16 内部帧 × 2 种子均值）。A 为纯 GS 光，"
             "O 仅把椭圆内物体命中查询换成 NeRF，N256 为完整 NeRF 光参考。",
             size=11, color=MUTED)
    for ax, host, label in zip(axes, ("gs", "nerf"),
                               ("GS 训练的物体", "NeRF 训练的物体")):
        a = s[host]["absolute_mean"]
        spp = np.array([256, 1024, 4096])
        ya = [a["A256"]["psnr"], a["A1024"]["psnr"], a["A4096"]["psnr"]]
        yo = [a["O256"]["psnr"], a["O1024"]["psnr"]]
        yn = a["N256"]["psnr"]
        ax.plot(spp, ya, "-o", color=ORANGE, lw=2, ms=8, mec="white", mew=2,
                label="A 纯 GS 光", zorder=3)
        ax.plot(spp[:2], yo, "-o", color=AQUA, lw=2, ms=8, mec="white", mew=2,
                label="O 椭圆内物体->NeRF", zorder=4)
        ax.axhline(yn, color=BLUE, ls="--", lw=2, zorder=2)
        ax.text(4300, yn, "N256", color=BLUE, va="center", ha="left",
                fontsize=10, weight="bold")
        for x, y in zip(spp, ya):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                        xytext=(0, 9), ha="center", color=ORANGE, fontsize=9)
        for x, y in zip(spp[:2], yo):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                        xytext=(0, -16), ha="center", color=AQUA, fontsize=9)
        ax.annotate(f"{yn:.2f}", (4300, yn), textcoords="offset points",
                    xytext=(0, 8), ha="left", color=BLUE, fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks([256, 1024, 4096], ["256", "1024", "4096"])
        ax.set_xlim(210, 4300)
        ax.set_xlabel("每像素采样数 spp")
        ax.set_ylabel("官方 PSNR (dB)")
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        g2 = s[host]["O256-A256"]["mean"]["psnr"]
        g1 = s[host]["O1024-A1024"]["mean"]["psnr"]
        d = s[host]["gap_shrink"]["mean"]["psnr"]
        ax.set_title(f"{label}    G256 {g2:+.2f} dB · G1024 {g1:+.2f} dB · "
                     f"D {d:+.2f} dB", size=12, color=INK, loc="left", pad=10)
    axes[0].legend(loc="lower left", frameon=False, fontsize=10)
    fig.text(.045, .035, "曲线不强制 1/spp；A4096 不是外推点。主比较 D=G256-G1024。"
             "  §5.8   基线 f37a720", size=9, color=MUTED)
    p = f"{OUT}/fig_gap58.png"
    fig.savefig(p, dpi=160, facecolor="white")
    return p


def fig_time(s):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.4))
    fig.subplots_adjust(left=.075, right=.97, top=.80, bottom=.14, wspace=.22)
    fig.text(.045, .935, "纯 GS 4096 spp 更快，但只在 GS 宿主上接近完整 NeRF",
             size=19, weight="bold", color=INK)
    fig.text(.045, .885, "每图平均耗时（传感器→渲染→累积→一次降噪，预热后）"
             "对官方 PSNR。N256 为完整 NeRF 光 256 spp。", size=11, color=MUTED)
    for ax, host, label in zip(axes, ("gs", "nerf"),
                               ("GS 训练的物体", "NeRF 训练的物体")):
        a = s[host]["absolute_mean"]
        t = s[host]["times_s"]
        tags = ["A256", "A1024", "A4096"]
        ax.plot([t[k]["mean"] for k in tags], [a[k]["psnr"] for k in tags],
                "-o", color=ORANGE, lw=2, ms=8, mec="white", mew=2,
                label="A 纯 GS 光")
        tags = ["O256", "O1024"]
        ax.plot([t[k]["mean"] for k in tags], [a[k]["psnr"] for k in tags],
                "-o", color=AQUA, lw=2, ms=8, mec="white", mew=2,
                label="O 椭圆内物体->NeRF")
        ax.plot([t["N256"]["mean"]], [a["N256"]["psnr"]], "o", color=BLUE,
                ms=9, mec="white", mew=2, label="N256 完整 NeRF 光", zorder=5)
        for k in ("A256", "A1024", "A4096"):
            ax.annotate(k, (t[k]["mean"], a[k]["psnr"]),
                        textcoords="offset points", xytext=(7, 7),
                        color=ORANGE, fontsize=9)
        for k in ("O256", "O1024"):
            ax.annotate(k, (t[k]["mean"], a[k]["psnr"]),
                        textcoords="offset points", xytext=(-6, -16),
                        ha="right", color=AQUA, fontsize=9)
        ax.annotate("N256", (t["N256"]["mean"], a["N256"]["psnr"]),
                    textcoords="offset points", xytext=(-8, 8), ha="right",
                    color=BLUE, fontsize=9, weight="bold")
        ax.set_xscale("log")
        ax.set_xlabel("每图耗时 (s, log)")
        ax.set_ylabel("官方 PSNR (dB)")
        ax.grid(alpha=.25)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        sp = s[host]["N256_over_A_time"]["A4096"]
        d = s[host]["A4096-N256"]["mean"]["psnr"]
        ax.set_title(f"{label}    加速 {sp:.2f}× · A4096-N256 {d:+.2f} dB",
                     size=12, color=INK, loc="left", pad=10)
    axes[0].legend(loc="upper left", frameon=False, fontsize=10)
    fig.text(.045, .035, "耗时仅含六种正式模式；峰值显存见 summary58.json。"
             "  §5.8   基线 f37a720", size=9, color=MUTED)
    p = f"{OUT}/fig_time58.png"
    fig.savefig(p, dpi=160, facecolor="white")
    return p


if __name__ == "__main__":
    s = load()
    print(fig_gap(s))
    print(fig_time(s))
