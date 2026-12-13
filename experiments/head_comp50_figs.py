"""§5.0 figures from the saved artefacts."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"D:/projPaperNew/results/head_compositing_50"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def load(n):
    return json.load(open(os.path.join(OUT, n)))


def fig_k_profile():
    g = load("geom.json")
    seeds = g["seeds"]
    Ks = [1, 2, 3, 4, 6, 8, 10, 13]
    z = np.array([[seeds[s]["K"][str(k)]["zero_frac"] for k in Ks]
                  for s in seeds])
    m = np.array([[seeds[s]["K"][str(k)]["mean"] for k in Ks]
                  for s in seeds])
    r = load("refit.json")
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
    ax[0].plot(Ks, z.mean(0) * 100, "-o", color=C1, ms=4, label="ellipse, near-only")
    ax[0].fill_between(Ks, z.min(0) * 100, z.max(0) * 100, color=C1, alpha=0.15)
    # object rays (near-only) from objcmp trunc
    tr = load("objcmp.json")["trunc"]
    ko = [1, 2, 3, 4, 8, 13]
    ax[0].plot(ko, [tr[str(k)]["zero_frac"] * 100 for k in ko], "-s",
               color=C2, ms=4, label="object rays, near-only")
    ax[0].axvline(2, color="0.6", lw=0.8, ls=":")
    ax[0].set_xlabel("compositing depth K")
    ax[0].set_ylabel("zero-radiance rays (%)")
    ax[0].legend(frameon=False, fontsize=7.5)
    ax[1].plot(Ks, m.mean(0), "-o", color=C1, ms=4, label="ellipse, near-only")
    ax[1].fill_between(Ks, m.min(0), m.max(0), color=C1, alpha=0.15)
    ax[1].plot(ko, [tr[str(k)]["mean"] for k in ko], "-s", color=C2, ms=4,
               label="object rays, near-only")
    ax[1].axvline(2, color="0.6", lw=0.8, ls=":")
    ax[1].set_xlabel("compositing depth K")
    ax[1].set_ylabel("mean luminance")
    ax[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_K_curves.png"))
    plt.close(fig)


def fig_heatmaps():
    z = np.load(os.path.join(OUT, "ellipse_rays.npz"))
    X, Y = z["X"], z["Y"]
    fig, axs = plt.subplots(1, 5, figsize=(12.5, 2.7))
    for ax, k in zip(axs, (2, 4, 8, 13)):
        v = z[f"lum_K{k}"]
        sc = ax.scatter(X, Y, c=np.clip(v, 0, 2000), s=1.5, cmap="inferno",
                        vmin=0, vmax=2000, linewidths=0)
        ax.set_title(f"K={k}", fontsize=9)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    v2 = z["lum_K2"]; v13 = z["lum_K13"]
    lost = (v2 <= 0) & (v13 > 0)
    axs[4].scatter(X, Y, c=np.where(lost, 1, 0), s=1.5, cmap="coolwarm_r",
                   vmin=0, vmax=1, linewidths=0)
    axs[4].set_title("zero at K=2, lit at K=13", fontsize=8.5)
    axs[4].set_aspect("equal"); axs[4].set_xticks([]); axs[4].set_yticks([])
    cb = fig.colorbar(sc, ax=axs[:4], fraction=0.015, pad=0.01)
    cb.set_label("luminance")
    fig.savefig(os.path.join(FIG, "fig_lamp_heatmaps.png"), bbox_inches="tight")
    plt.close(fig)


def fig_obs_obj():
    o = load("obscmp.json"); oc = load("objcmp.json")
    names_o = ["q0k2", "q1k2", "q2k2", "q2k4", "q2k8", "zero_op_k2", "zero_op_k8"]
    names_b = ["q0k2", "q2k2", "q2k2", "q2k4", "q2k8", "zero_op_k2", "zero_op_k8"]
    labels = ["Q0 K2\n(deployed)", "Q1 K2\n(brute)", "Q2 K2", "Q2 K4",
              "Q2 K8", "no-zero-op\nK2", "no-zero-op\nK8"]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1))
    ax[0].bar(range(len(names_o)), [o[n]["mae"] for n in names_o],
              color=[C1, C3, C3, C3, C3, C2, C2])
    ax[0].set_xticks(range(len(names_o))); ax[0].set_xticklabels(labels, fontsize=6.8)
    ax[0].set_ylabel("MAE vs observation")
    ax[0].set_title("camera lamp rays (11,119)", fontsize=9)
    ax[1].bar(range(len(names_b)), [oc[n]["mae_vs_nerf_nonboundary"] for n in names_b],
              color=[C1, C3, C3, C3, C3, C2, C2])
    ax[1].set_xticks(range(len(names_b))); ax[1].set_xticklabels(labels, fontsize=6.8)
    ax[1].set_ylabel("MAE vs NeRF light (diag.)")
    ax[1].set_title("object-surface rays (160k)", fontsize=9)
    for a in ax:
        a.tick_params(axis="x", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_obs_object.png"))
    plt.close(fig)


def fig_refit():
    r = load("refit.json")
    Ks = [2, 4, 8, 13]
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.0))
    ax[0].plot(Ks, [r["folds"][str(k)]["holdout_mae"] for k in Ks], "-o", color=C1)
    ax[0].set_xlabel("depth K (refit)"); ax[0].set_ylabel("held-out camera MAE")
    ax[0].set_title("camera fit target", fontsize=9)
    ax[1].plot(Ks, [r["folds"][str(k)]["object_mae_vs_nerf_nb"] for k in Ks],
               "-o", color=C2, label="refit")
    ax[1].plot(Ks, [r["baseline_obj"][str(k)]["mae_vs_nerf_nb"] for k in Ks],
               "-s", color="0.45", label="deployed emission")
    ax[1].set_xlabel("depth K"); ax[1].set_ylabel("object MAE vs NeRF (diag.)")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("object-side diagnostic", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_refit.png"))
    plt.close(fig)


def fig_boundary():
    b = load("boundary_full.json"); ro = load("ringobs.json")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.0))
    names = ["rim_in", "rim_out"]
    x = np.arange(2); w = 0.35
    ax[0].bar(x - w / 2, [b[n]["13"]["mean_boundary"] for n in names], w,
              color=C1, label="boundary rule on")
    ax[0].bar(x + w / 2, [b[n]["13"]["mean_no"] for n in names], w,
              color=C2, label="rule off")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["inside rim\n(0.9-1.0)",
                                                "outside rim\n(1.0-1.1)"], fontsize=8)
    ax[0].set_ylabel("mean luminance (K=13)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("synthetic rings, full model", fontsize=9)
    vals = [ro["obs_mean"], ro["K13"]["model_boundary_mean"],
            ro["K13"]["model_no_boundary_mean"]]
    ax[1].bar(range(3), vals, color=["0.35", C1, C2])
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["observation", "rule on", "rule off"],
                                                     fontsize=8)
    ax[1].set_ylabel("mean luminance")
    ax[1].set_title("camera pixels outside the ellipse (224)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_boundary.png"))
    plt.close(fig)


def fig_speed():
    s = load("speed.json")
    names = ["fwd_q0_k2", "fwd_q2_k2", "fwd_q0_k8", "fwd_q2_k8", "fwd_q1_k2"]
    labels = ["Q0 K2", "Q2 K2", "Q0 K8", "Q2 K8", "Q1 brute K2"]
    vals = [s["per_mray_us"][n] for n in names]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.bar(range(len(names)), vals, color=[C1, C3, C1, C3, C2])
    ax.set_yscale("log")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("us per ray (log)")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.1, f"{v:,.0f}", ha="center", fontsize=7.5)
    ax.set_title("forward query, 200k rays (Q1: 32k)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_speed.png"))
    plt.close(fig)


def main():
    fig_k_profile(); fig_heatmaps(); fig_obs_obj(); fig_refit(); fig_boundary(); fig_speed()
    # entry-pair figure when available
    p = os.path.join(OUT, "entrypair.json")
    if os.path.exists(p):
        e = load("entrypair.json")
        stems = list(e["frames"].keys())
        fig, axs = plt.subplots(2, 4, figsize=(11, 5.4))
        for i, stem in enumerate(stems[:2]):
            z = np.load(os.path.join(OUT, f"entrypair_{stem}.npz"))
            m = z["mask"]
            for j, (img, name) in enumerate(((z["q0"], "Q0 render"),
                                             (z["q2"], "Q2 render"),
                                             (z["obs"], "observation"))):
                axs[i, j].imshow(np.clip(img, 0, 1)); axs[i, j].set_title(f"{stem} {name}", fontsize=8)
                axs[i, j].axis("off")
            d = np.abs(np.clip(z["q2"], 0, 1) - np.clip(z["q0"], 0, 1)).max(-1)
            axs[i, 3].imshow(d, cmap="magma"); axs[i, 3].set_title(f"{stem} |Q2-Q0|", fontsize=8)
            axs[i, 3].axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_entrypair.png"))
        plt.close(fig)
    print("FIGS DONE")


if __name__ == "__main__":
    main()
