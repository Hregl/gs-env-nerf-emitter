"""§5.3 figures."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"D:/projPaperNew/results/shell_query_53"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
C = {"v3": "#257de0", "shell": "#f47230", "dir": "#00b894", "nerf": "0.45",
     "q2": "#8e44ad"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def load(n):
    p = os.path.join(OUT, n)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_geometry():
    R, B = 1.5, 0.6
    th_dir = np.degrees(np.arcsin((B + 0.1293) / R))
    th_exit = th_dir - np.degrees(np.arcsin(B / R))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    circ = plt.Circle((0, 0), R, fill=False, color="0.35", lw=1.5)
    ax.add_patch(circ)
    ax.add_patch(plt.Circle((0, 0), B, fill=True, color="#257de0", alpha=0.12))
    ax.plot([0], [0], "k.", ms=4)
    ax.text(0.02, -0.12, "object/origin bound B", fontsize=7.5, color="#257de0")
    ax.annotate("", xy=(R * np.cos(np.radians(60)), R * np.sin(np.radians(60))),
                xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.text(R * 0.55, R * 0.62, "ray", fontsize=8, color="0.3")
    for ang, lab, col, w in ((60 - th_dir, "original direction cone (29.1 deg)", "0.55", 1.4),
                             (60 - th_exit, "exit-point cone (5.5 deg)", C["shell"], 2.0)):
        a0 = np.radians(ang)
        ax.plot([0, R * np.cos(a0)], [0, R * np.sin(a0)], color=col, lw=w, ls="--")
    a = np.radians(np.linspace(60 - th_dir, 60, 60))
    ax.plot(R * 0.35 * np.cos(a), R * 0.35 * np.sin(a), color="0.55", lw=1.2)
    a = np.radians(np.linspace(60 - th_exit, 60, 60))
    ax.plot(R * 0.35 * np.cos(a), R * 0.35 * np.sin(a), color=C["shell"], lw=1.6)
    ax.set_aspect("equal"); ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("shell-exit index: search cone shrinks 29.1 -> 5.5 deg", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_geometry.png")); plt.close(fig)


def fig_candidates():
    r = load("shell_index.json")
    if not r:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0))
    keys = ["64x32", "128x64", "256x128"]
    means = [r["index"][k]["count_mean"] for k in keys]
    maxs = [r["index"][k]["count_max"] for k in keys]
    ax[0].bar(range(3), means, color=C["shell"], label="mean", width=0.5)
    ax[0].plot(range(3), maxs, "k_", ms=18, label="max")
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(keys)
    ax[0].set_ylabel("shell candidates"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("candidate count by index resolution", fontsize=9)
    ax[1].bar(range(3), [r["index"][k]["bytes"] / 1e6 for k in keys], color=C["dir"], width=0.5)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(keys)
    ax[1].set_ylabel("table size (MB)")
    ax[1].set_title("padded candidate table memory", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_candidates.png")); plt.close(fig)


def fig_scaling():
    b = load("benchmark.json")
    if not b:
        return
    sets = b["sets"]["obj"]
    sizes = [int(s) for s in sets]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1))
    for k, lab in (("v3", "V3 (PyTorch)"), ("cuda", "shell CUDA"), ("cuda_dir", "direction index")):
        ys = [sets[str(n)][k]["median"] for n in sizes]
        ax[0].plot(sizes, ys, "-o", ms=3, color=C.get(k.split("_")[0], "0.5"), label=lab)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("rays"); ax[0].set_ylabel("complete forward (ms)")
    ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("forward scaling", fontsize=9)
    xs, ys = [], []
    for n in sizes:
        if "cuda_fb" in sets[str(n)]:
            xs.append(n); ys.append(sets[str(n)]["cuda_fb"]["median"])
    ax[1].plot(xs, ys, "-o", color=C["shell"], label="shell fwd + PyTorch bwd (V4)")
    if all("cuda_fb_c4" in sets[str(n)] for n in xs):
        ax[1].plot(xs, [sets[str(n)]["cuda_fb_c4"]["median"] for n in xs], "-s",
                   color=C["dir"], label="shell fwd + C4 CUDA bwd")
    ax[1].plot(xs, [sets[str(n)]["v3_fb"]["median"] for n in xs], "-o",
               color=C["v3"], label="V3 fwd + bwd")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("rays"); ax[1].set_ylabel("forward + backward (ms)")
    ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("forward+backward", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_scaling.png")); plt.close(fig)


def fig_memory():
    s = load("stage.json")
    if not s:
        return
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    vals = [s["peak_MB_v3"], s["peak_MB_shell"]]
    ax.bar([0, 1], vals, color=[C["v3"], C["shell"]], width=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["V3", "shell CUDA"])
    ax.set_ylabel("incremental peak (MB)")
    ax.set_title("query memory, 65,536 rays", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_memory.png")); plt.close(fig)


def fig_render():
    sm = os.path.join(OUT, "render_summary.json")
    if not os.path.exists(sm):
        return
    rows = json.load(open(sm))["frames"]
    stems = sorted(rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    w = 0.26
    for i, stem in enumerate(stems):
        for j, mode in enumerate(("v3", "shell", "nerf_gs")):
            d = rows[stem].get(mode)
            if not d:
                continue
            t = d["wall_s"]
            ax.bar(i + (j - 1) * w, t, w, color=[C["v3"], C["shell"], C["nerf"]][j],
                   label=mode.upper() if i == 0 else None)
    ax.set_xticks(range(len(stems))); ax.set_xticklabels(["frame " + s for s in stems],
                                                         fontsize=7.5, rotation=30)
    ax.set_yscale("log"); ax.set_ylabel("render wall (s, 64 spp)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("native render, frozen GS object, seed mean", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_render.png")); plt.close(fig)


def fig_step():
    rep = load("step.json")
    if not rep:
        return
    rows = rep.get("rows", {})
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.0))
    names = list(rows)
    x = np.arange(len(names))
    ax[0].bar(x, [rows[n]["total"] for n in names], color=[C["v3"], C["v3"], C["shell"]][:len(names)])
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set_ylabel("training step (s)")
    ax[0].set_title("full step", fontsize=9)
    ax[1].bar(x, [rows[n]["fwd_q"] for n in names], 0.38, color=C["v3"], label="forward query")
    ax[1].bar(x + 0.38, [rows[n]["bwd_q"] for n in names], 0.38, color=C["shell"], label="backward query")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, fontsize=8)
    ax[1].set_ylabel("query time (s)"); ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("query composition of the step", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_step.png")); plt.close(fig)


def main():
    fig_geometry(); fig_candidates(); fig_scaling(); fig_memory(); fig_render(); fig_step()
    print("FIGS53 DONE")


if __name__ == "__main__":
    main()
