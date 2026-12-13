"""§5.1 figures from radial.json / energy.json / values_*.npz."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"D:/projPaperNew/results/head_support_51"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
C = {"A": "#257de0", "B": "#f47230", "D0.05": "#00b894", "D0.2": "#8e44ad",
     "obs": "0.2", "nerf": "0.45"}
TAUS = (0.025, 0.05, 0.10, 0.20)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def load(n):
    return json.load(open(os.path.join(OUT, n)))


def radial_curves():
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.2))
    z = np.load(os.path.join(OUT, "values_cam.npz"))
    r = z["r"]; pos = z["pos"]
    bins = np.linspace(0, 1.6, 33); mid = 0.5 * (bins[1:] + bins[:-1])
    for key, lab, col in (("obs", "observation", C["obs"]), ("A", "Q2 (A)", C["A"]),
                          ("D0.05", "D tau=0.05", C["D0.05"]),
                          ("D0.2", "D tau=0.2", C["D0.2"])):
        v = z[key].astype(np.float64)
        m = [v[(r >= a) & (r < b)].mean() if ((r >= a) & (r < b)).any() else np.nan
             for a, b in zip(bins[:-1], bins[1:])]
        ax[0].plot(mid, m, "-o", ms=3, color=col, label=lab)
    ax[0].set_title("camera ROI: mean luminance vs r", fontsize=9)
    ax[0].set_xlabel("normalized radius r"); ax[0].set_ylabel("mean luminance")
    ax[0].legend(frameon=False, fontsize=7.5)
    z = np.load(os.path.join(OUT, "values_obj_gs.npz"))
    r = z["r"]; w = z["w"].astype(np.float64)
    for key, lab, col in (("nerf", "NeRF light (diag.)", C["nerf"]),
                          ("A", "Q2 (A)", C["A"]),
                          ("D0.05", "D tau=0.05", C["D0.05"]),
                          ("D0.2", "D tau=0.2", C["D0.2"])):
        v = z[key].astype(np.float64)
        m = []
        for a, b in zip(bins[:-1], bins[1:]):
            s = (r >= a) & (r < b)
            m.append((v[s] * w[s]).sum() / max(w[s].sum(), 1e-12) if s.any() else np.nan)
        ax[1].plot(mid, m, "-o", ms=3, color=col, label=lab)
    ax[1].set_title("object rays (GS endpoint): weighted mean", fontsize=9)
    ax[1].set_xlabel("normalized radius r")
    ax[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_radial_curves.png"))
    plt.close(fig)


def region_energy():
    rep = load("radial.json")
    regions = list(rep["camera"]["regions_A"].keys())
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.2))
    x = np.arange(len(regions))
    sets = [("camera obs", [rep["camera"]["regions_A"][k].get("ref_energy", 0) for k in regions], "0.2"),
            ("camera Q2", [rep["camera"]["regions_A"][k].get("pred_energy", 0) for k in regions], C["A"])]
    for i, (lab, vals, col) in enumerate(sets):
        vals = np.array(vals); vals = vals / max(vals.sum(), 1e-12)
        ax[0].bar(x + (i - 0.5) * 0.38, vals, 0.38, color=col, label=lab)
    ax[0].set_xticks(x); ax[0].set_xticklabels([k.split()[0] for k in regions], fontsize=7.5)
    ax[0].set_ylabel("energy share (camera)"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("camera ROI energy by radial region", fontsize=9)
    for i, host in enumerate(("gs",)):
        rr = rep["object"][host]["regions_A"]
        vals_a = np.array([rr[k].get("pred_energy", 0) for k in regions])
        vals_n = np.array([rr[k].get("ref_energy", 0) for k in regions])
        ax[1].bar(x - 0.19, vals_n / max(vals_n.sum(), 1e-12), 0.38, color=C["nerf"], label="NeRF (diag.)")
        ax[1].bar(x + 0.19, vals_a / max(vals_a.sum(), 1e-12), 0.38, color=C["A"], label="Q2 (A)")
    ax[1].set_xticks(x); ax[1].set_xticklabels([k.split()[0] for k in regions], fontsize=7.5)
    ax[1].set_ylabel("energy share (object, solid-angle weighted)")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("object-path energy by radial region", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_region_energy.png"))
    plt.close(fig)


def region_error():
    rep = load("radial.json")
    regions = list(rep["camera"]["regions_A"].keys())
    x = np.arange(len(regions))
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.2))
    for i, (key, lab, col) in enumerate((("regions_A", "A (Q2)", C["A"]),
                                        ("regions_D0.05", "D tau=0.05", C["D0.05"]))):
        vals = [rep["camera"][key][k].get("mae", 0) for k in regions]
        ax[0].bar(x + (i - 0.5) * 0.38, vals, 0.38, color=col, label=lab)
    ax[0].set_xticks(x); ax[0].set_xticklabels([k.split()[0] for k in regions], fontsize=7.5)
    ax[0].set_ylabel("MAE vs observation"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("camera error by region", fontsize=9)
    for i, (key, lab, col) in enumerate((("regions_A", "A (Q2)", C["A"]),
                                        ("regions_D0.05", "D tau=0.05", C["D0.05"]))):
        vals = [rep["object"]["gs"][key][k].get("mae_w", rep["object"]["gs"][key][k].get("mae", 0))
                for k in regions]
        ax[1].bar(x + (i - 0.5) * 0.38, vals, 0.38, color=col, label=lab)
    ax[1].set_xticks(x); ax[1].set_xticklabels([k.split()[0] for k in regions], fontsize=7.5)
    ax[1].set_ylabel("MAE vs NeRF (diag.)")
    ax[1].set_title("object error by region", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_region_error.png"))
    plt.close(fig)


def variants():
    rep = load("radial.json")
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.2))
    names = ["A", "B"] + [f"C{t}" for t in TAUS] + [f"D{t}" for t in TAUS]
    labels = ["A", "B"] + [f"C {t}" for t in TAUS] + [f"D {t}" for t in TAUS]
    vals = [rep["camera"][f"overall_{n}"]["mae"] for n in names]
    ax[0].bar(range(len(names)), vals, color=[C["A"], C["B"]] + [C["D0.05"]] * 4 + [C["D0.2"]] * 4)
    ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(labels, fontsize=7)
    ax[0].set_ylabel("MAE vs observation")
    ax[0].set_title("camera ROI", fontsize=9)
    vals = [rep["object"]["gs"][f"overall_{n}"]["mae_w"] for n in names]
    ax[1].bar(range(len(names)), vals, color=[C["A"], C["B"]] + [C["D0.05"]] * 4 + [C["D0.2"]] * 4)
    ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(labels, fontsize=7)
    ax[1].set_ylabel("weighted MAE vs NeRF (diag.)")
    ax[1].set_title("object rays (GS endpoint)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_variants.png"))
    plt.close(fig)
    # energy-matched
    e = load("energy.json")
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.0))
    keys = ["A", "B_s", "C_s", "D_s"]
    labels2 = ["A", "B matched", "C matched", "D matched"]
    for i, name in enumerate(("cam", "obj_gs")):
        taus = list(e["variants"][name].keys())
        for j, t in enumerate(taus):
            row = e["variants"][name][t]
            ax[i].plot(range(len(keys)), [row[k]["mae"] for k in keys], "-o",
                       color=[C["D0.05"], C["D0.2"], "0.5", "0.7"][j], label=f"tau={t}")
        ax[i].set_xticks(range(len(keys))); ax[i].set_xticklabels(labels2, fontsize=8)
        ax[i].set_ylabel("MAE"); ax[i].legend(frameon=False, fontsize=7)
        ax[i].set_title("energy-matched: " + ("camera" if name == "cam" else "object"), fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_energy.png"))
    plt.close(fig)


def mix_fig():
    p = os.path.join(OUT, "mix", "mix.json")
    if not os.path.exists(p):
        return
    e = load(os.path.join("mix", "mix.json"))
    modes = ["base_q2", "full_nerf", "core_nerf", "edge_nerf", "out_nerf"]
    labels = ["Q2 base", "NeRF all", "core<0.9 ->N", "edge 0.9-1.3 ->N",
              "out 1.0-1.3 ->N"]
    vals = [e["summary"][m]["fg_psnr"] for m in modes]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.bar(range(len(modes)), vals, color=[C["A"], C["nerf"], C["D0.05"], C["D0.05"], C["D0.05"]])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(modes))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("foreground sRGB PSNR (64 spp)")
    ax.set_title("native region replacement (2 frames x 2 seeds)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_mix_modes.png"))
    plt.close(fig)


def soft_fig():
    p = os.path.join(OUT, "soft", "screen.json")
    if not os.path.exists(p):
        return
    r = load(os.path.join("soft", "screen.json"))["mean"]
    names = ["q2", "c010", "c010_s1141", "c020"]
    labels = ["Q2", "C tau=0.1", "C 0.1 x1.141", "C tau=0.2"]
    vals = [r[n]["fg_psnr"] for n in names]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.bar(range(4), vals, color=[C["A"], C["D0.05"], C["B"], C["D0.2"]])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(min(vals) - 0.6, max(vals) + 0.25)
    ax.set_ylabel("fg sRGB PSNR (64 spp)")
    ax.set_title("soft support native screen, frame 0017 x 2 seeds", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_soft_screen.png"))
    plt.close(fig)


def main():
    radial_curves(); region_energy(); region_error(); variants(); mix_fig(); soft_fig()
    print("FIGS51 DONE")


if __name__ == "__main__":
    main()
