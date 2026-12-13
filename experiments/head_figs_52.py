"""§5.2 figures from benchmark/profile/precision/cuda/render/step JSONs."""
import json, os, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
OUT = r"D:/projPaperNew/results/fast_query_52"
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
C = {"q2": "#257de0", "v1": "#f47230", "v2": "#00b894", "v3": "#8e44ad", "cu": "#e74c3c"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})
def load(n):
    p = os.path.join(OUT, n)
    return json.load(open(p)) if os.path.exists(p) else None
def fig_fwd():
    b = load("benchmark.json")
    if not b: return
    sizes = [int(s) for s in b["sets"]["obj"].keys()]
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.2))
    for setname in ("obj", "stress"):
        for v in ("q2", "v1", "v2", "v3"):
            ys = [b["sets"][setname][str(n)][v]["median"] for n in sizes]
            ax[0].plot(sizes, ys, "-o", ms=3, color=C[v], label=v.upper() if setname == "obj" else None)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("rays"); ax[0].set_ylabel("forward (ms)")
    ax[0].set_title("forward time (object solid, stress dashed)", fontsize=9)
    ax[0].legend(frameon=False, fontsize=8)
    for v in ("q2", "v3"):
        ys = [b["sets"]["obj"][str(n)][v]["us_per_ray"] for n in sizes]
        ax[1].plot(sizes, ys, "-o", ms=3, color=C[v], label=v.upper())
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("rays"); ax[1].set_ylabel("us per ray")
    ax[1].set_title("per-ray cost", fontsize=9); ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_fwd.png")); plt.close(fig)
def fig_bwd():
    b = load("benchmark.json");
    if not b: return
    sizes = [8192, 32768, 65536]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.0))
    for v, key in (("q2", "q2_fwd_bwd"), ("v3", "v3_fwd_bwd")):
        ys = [b["sets"]["obj"][str(n)][key]["median"] for n in sizes]
        ax[0].plot(sizes, ys, "-o", color=C[v], label=f"{v.upper()} fwd+bwd")
    ys = [b["sets"]["obj"][str(n)]["v4_bwd_only"]["median"] for n in sizes]
    ax[0].plot(sizes, ys, "-s", color=C["cu"], label="V4 sparse bwd only")
    ys = [b["sets"]["obj"][str(n)]["v4_fwd_plus_bwd"]["median"] for n in sizes]
    ax[0].plot(sizes, ys, "--", color=C["cu"], label="V4 fwd+sparse bwd")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("rays"); ax[0].set_ylabel("ms")
    ax[0].set_title("backward cost", fontsize=9); ax[0].legend(frameon=False, fontsize=7)
    sp = [b["sets"]["obj"][str(n)]["q2_fwd_bwd"]["median"] / b["sets"]["obj"][str(n)]["v3_fwd_bwd"]["median"] for n in sizes]
    ax[1].bar(range(len(sizes)), sp, color=C["v3"])
    ax[1].set_xticks(range(len(sizes))); ax[1].set_xticklabels([f"{s//1024}k" for s in sizes])
    ax[1].set_ylabel("speedup vs Q2"); ax[1].set_title("forward+backward speedup", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_bwd.png")); plt.close(fig)
def fig_mem():
    b = load("benchmark.json");
    if not b: return
    sizes = [int(s) for s in b["sets"]["obj"].keys()]
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for v in ("q2", "v3"):
        ys = [b["sets"]["obj"][str(n)][v]["delta_peak_MB"] for n in sizes]
        ax.plot(sizes, ys, "-o", color=C[v], label=v.upper())
    ax.set_xscale("log"); ax.set_xlabel("rays"); ax.set_ylabel("incremental peak (MB)")
    ax.legend(frameon=False); ax.set_title("query peak memory (object rays)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_mem.png")); plt.close(fig)
def fig_prec():
    p = load("precision.json")
    b = load("benchmark.json")
    if not p or not b: return
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    pts = []
    for setname in p["sets"]:
        for n, row in p["sets"][setname].items():
            for key, lab, col in (("f32_vs_f64", "f32", C["cu"]), ("mixed_vs_f64", "mixed", C["v1"])):
                r = row[key]["rel_l1"]
                pts.append((n, r, lab, col))
    # speed: 65536 q2/v3
    for (n, r, lab, col) in pts:
        ax.scatter(float(n), max(r, 1e-16), color=col, s=12, alpha=0.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("rays"); ax.set_ylabel("relative L1 vs float64")
    ax.set_title("precision error (red: all-f32, orange: mixed)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_precision.png")); plt.close(fig)
def fig_stage():
    p = load("profile.json");
    if not p: return
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    names = ["select", "hit", "density/compose", "other"]
    q2 = [p["q2_select_ms"], 0, p["q2_composite_ms"], 0]
    v3 = [p["v3_select_ms"], p["v3_hit_far_ms"] + p["v3_hit_near_ms"],
          p["v3_compose_ms"] + p["v3_merge_ms"],
          max(p["v3_total_ms"] - p["v3_select_ms"] - p["v3_hit_far_ms"] - p["v3_hit_near_ms"] - p["v3_compose_ms"] - p["v3_merge_ms"], 0)]
    x = np.arange(len(names))
    ax.bar(x - 0.2, q2, 0.4, color=C["q2"], label="Q2 entry")
    ax.bar(x + 0.2, v3, 0.4, color=C["v3"], label="FastQuery V3")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("ms (65,536 rays)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("stage decomposition", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_stage.png")); plt.close(fig)
def fig_native():
    rows = {}
    for p in glob.glob(os.path.join(OUT, "render", "*.json")):
        r = json.load(open(p)); rows[r["mode"]] = r
    if not rows: return
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    modes = [m for m in ("q2", "fast", "nerf") if m in rows]
    vals = [rows[m]["wall_s"][-1] for m in modes]
    ax.bar(range(len(modes)), vals, color=[C["q2"], C["v3"], "0.45"][:len(modes)])
    for i, v in enumerate(vals): ax.text(i, v + 0.3, f"{v:.1f} s", ha="center", fontsize=8)
    ax.set_xticks(range(len(modes))); ax.set_xticklabels([m.upper() for m in modes], fontsize=8)
    ax.set_ylabel("render wall (s)"); ax.set_title("native render, frame 0017, 64 spp, seed 1", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_native_render.png")); plt.close(fig)
def fig_nerfq():
    r = load("nerf_query.json")
    if not r: return
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    names = ["gs_q2", "gs_fast", "nerf"]; labs = ["GS Q2", "GS fast (V3)", "NeRF"]
    vals = [r["us_per_ray"][n] for n in names]
    ax.bar(range(3), vals, color=[C["q2"], C["v3"], "0.45"])
    for i, v in enumerate(vals): ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("us per ray (200k rays)")
    ax.set_title("query-level comparison, same rays", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_nerf_query.png")); plt.close(fig)
def fig_step():
    import re
    rows = {}
    for tag in ("q2", "fast", "fast2"):
        p = os.path.join(OUT, f"step_{tag}.log")
        if not os.path.exists(p): continue
        txt = open(p, encoding="utf-8", errors="ignore").read()
        m = re.findall(r"render=([\d.]+)s backward=([\d.]+)s total=([\d.]+)s peak=([\d.]+)GB", txt)
        if m: rows[tag] = [float(x) for x in m[-1]]
    if not rows: return
    tags = ["q2", "fast"]
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0))
    x = np.arange(2)
    ax[0].bar(x - 0.2, [rows[t][0] for t in tags], 0.4, color=C["q2"], label="Q2")
    ax[0].bar(x + 0.2, [rows[t][0] for t in tags], 0.4, color=C["v3"], label="fast")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["Q2", "fast"])
    ax[0].set_ylabel("render wall (s)"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("one real training step: render", fontsize=9)
    ax[1].bar(x - 0.2, [rows[t][1] for t in tags], 0.4, color=C["q2"])
    ax[1].bar(x + 0.2, [rows[t][1] for t in tags], 0.4, color=C["v3"])
    ax[1].set_xticks(x); ax[1].set_xticklabels(["Q2", "fast"])
    ax[1].set_ylabel("backward wall (s)")
    ax[1].set_title("one real training step: backward", fontsize=9)
    for a, v in zip(ax, ([rows[t][2] for t in tags], [rows[t][3] for t in tags])):
        for i, y in enumerate(v):
            a.text(i, y * 0.5, f"{y:.0f}", ha="center", color="w", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_step.png")); plt.close(fig)

def main():
    fig_fwd(); fig_bwd(); fig_mem(); fig_prec(); fig_stage(); fig_native()
    fig_nerfq(); fig_step()
    print("FIGS52 DONE")
if __name__ == "__main__": main()
