"""§5.3.7 summarize the render matrix."""
import glob, json, os, sys
import numpy as np
OUT = r"D:/projPaperNew/results/shell_query_53/render"
def main():
    rows = {}
    for p in glob.glob(os.path.join(OUT, "*.json")):
        r = json.load(open(p))
        rows.setdefault((r["mode"], r["stem"]), {})[r["seed"]] = r
    stems = sorted({k[1] for k in rows})
    rep = {"frames": {}, "summary": {}}
    for stem in stems:
        fr = {}
        for mode in ("v3", "shell", "nerf_gs"):
            d = rows.get((mode, stem))
            if not d:
                continue
            fr[mode] = {"wall_s": float(np.mean([v["wall_s_second"] for v in d.values()])),
                        "fg_psnr": float(np.mean([v["fg_psnr"] for v in d.values()])),
                        "fg_mae": float(np.mean([v["fg_mae"] for v in d.values()])),
                        "seeds": sorted(d)}
        pa = os.path.join(OUT, f"shell_{stem}_1.npz")
        pb = os.path.join(OUT, f"v3_{stem}_1.npz")
        if os.path.exists(pa) and os.path.exists(pb):
            a = np.load(pa); b = np.load(pb)
            d = np.abs(a["rgb"] - b["rgb"])
            m = a["mask"]
            fr["shell_vs_v3"] = {"max": float(d.max()),
                                 "p99": float(np.percentile(d, 99)),
                                 "p99_9": float(np.percentile(d, 99.9)),
                                 "mean": float(d.mean()),
                                 "fg_max": float(d[m].max()),
                                 "bg_mean": float(d[~m].mean())}
        if "v3" in fr and "shell" in fr:
            fr["speedup"] = fr["v3"]["wall_s"] / fr["shell"]["wall_s"]
        if "nerf_gs" in fr and "shell" in fr:
            fr["speedup_vs_nerf"] = fr["nerf_gs"]["wall_s"] / fr["shell"]["wall_s"]
        rep["frames"][stem] = fr
        print(stem, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in fr.items() if k != "shell_vs_v3"}), flush=True)
    for mode in ("v3", "shell", "nerf_gs"):
        vals = [rep["frames"][s][mode]["wall_s"] for s in stems if mode in rep["frames"][s]]
        if vals:
            rep["summary"][mode] = float(np.mean(vals))
    rep["summary"]["speedup_v3_over_shell"] = rep["summary"]["v3"] / rep["summary"]["shell"]
    rep["summary"]["speedup_nerf_over_shell"] = rep["summary"]["nerf_gs"] / rep["summary"]["shell"]
    json.dump(rep, open(r"D:/projPaperNew/results/shell_query_53/render_summary.json", "w"), indent=1)
    print(json.dumps(rep["summary"], indent=1)); print("DONE")
if __name__ == "__main__":
    main()
