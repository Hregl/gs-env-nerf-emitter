"""§5.12 clean timing summary for A/J/SU/N on independent processes."""
import argparse, glob, json, os
import numpy as np

ROOT = r"D:/projPaperNew"
OUT = ROOT + "/results/head_shared_512"
BASES = ["A", "J", "SU", "N"]
HOSTS = ["gs", "nerf"]


def parse_dir(d, frames_expected):
    logs = {}
    lp = os.path.join(d, "logs", "timing511.jsonl")
    if os.path.exists(lp):
        for line in open(lp, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            logs.setdefault(r.get("kind"), []).append(r)
    out = {}
    for h in HOSTS:
        for b in BASES:
            t = b + "256"
            jp = os.path.join(d, f"{h}_{t}.json")
            if not os.path.exists(jp):
                continue
            j = json.load(open(jp, encoding="utf-8"))
            frames = {}
            vals = {k: [] for k in ("wall_s", "hot_total_s", "render_s",
                                    "denoise_s", "sensor_s")}
            nerfq = []
            for f in frames_expected:
                s = j.get("frames", {}).get(f, {}).get("seeds", {}).get("1")
                if s is None:
                    frames[f] = None
                    continue
                rec = {k: float(s.get(k, 0.0)) for k in vals}
                rec.update({"peak_mib": int(s.get("peak_mib", 0)),
                            "peak_full_mib": int(s.get("peak_full_mib", 0)),
                            "nerf_queries": int(s.get("nerf_queries", 0)),
                            "nerf_rays": int(s.get("nerf_rays", 0))})
                frames[f] = rec
                for k in vals:
                    vals[k].append(rec[k])
                nerfq.append(rec["nerf_queries"])
            complete = all(frames.get(f) is not None for f in frames_expected)
            stats = {}
            for k, v in vals.items():
                v = np.asarray(v, float)
                stats[k] = {
                    "mean": float(v.mean()) if len(v) else None,
                    "median": float(np.median(v)) if len(v) else None,
                    "p90": float(np.percentile(v, 90)) if len(v) else None,
                    "max": float(v.max()) if len(v) else None,
                    "min": float(v.min()) if len(v) else None,
                    "n": int(len(v)),
                }
            proc = [r for r in logs.get("process_end", [])
                    if r.get("host") == h and r.get("tags") == [t] and
                    os.path.abspath(r.get("outdir", "")) == os.path.abspath(d)]
            load = [r for r in logs.get("process_load", [])
                    if r.get("host") == h and r.get("tags") == [t] and
                    r.get("clean") is True]
            pe = proc[-1] if proc else {}
            lo = load[-1] if load else {}
            out[f"{h}_{b}"] = {
                "host": h, "base": b, "tag": t, "path": jp,
                "frames_expected": frames_expected,
                "frames": frames, "complete": bool(complete),
                "stats": stats, "nerf_queries_per_frame": dict(zip(frames_expected, nerfq)),
                "process_peak_gpu_mib": pe.get("process_peak_gpu_mib"),
                "process_peak_rss_mib": pe.get("process_peak_rss_mib"),
                "process_wall_s": pe.get("seconds"),
                "cold_load_s": lo.get("seconds"),
                "cold_index_build_s": lo.get("index_build_s"),
                "cold_import_plus_load_s": lo.get("import_plus_load_s"),
                "clean": bool(j.get("clean_timing")),
                "light_sha256": j.get("light_sha256"),
            }
    return out


def summarize(d, frames):
    r = parse_dir(d, frames)
    ratios = {}
    for h in HOSTS:
        if all(f"{h}_{b}" in r for b in BASES):
            a = r[f"{h}_A"]; j = r[f"{h}_J"]; s = r[f"{h}_SU"]; n = r[f"{h}_N"]
            def ratio(x, y, k="hot_total_s"):
                if x["stats"][k]["mean"] is None or not y["stats"][k]["mean"]:
                    return None
                return float(x["stats"][k]["mean"] / y["stats"][k]["mean"])
            ratios[h] = {
                "SU_over_A_hot_mean": ratio(s, a, "hot_total_s"),
                "SU_over_A_hot_p90": ratio(s, a, "hot_total_s") if False else (
                    float(s["stats"]["hot_total_s"]["p90"] /
                          a["stats"]["hot_total_s"]["p90"])
                    if a["stats"]["hot_total_s"]["p90"] else None),
                "SU_over_A_wall_mean": ratio(s, a, "wall_s"),
                "N_over_SU_hot_mean": ratio(n, s, "hot_total_s"),
                "N_over_SU_hot_p90": (
                    float(n["stats"]["hot_total_s"]["p90"] /
                          s["stats"]["hot_total_s"]["p90"])
                    if s["stats"]["hot_total_s"]["p90"] else None),
                "N_over_A_hot_mean": ratio(n, a, "hot_total_s"),
                "gates": {
                    "SU_hot_le_1p25": bool(s["stats"]["hot_total_s"]["mean"] is not None and
                                           s["stats"]["hot_total_s"]["mean"] <=
                                           1.25 * a["stats"]["hot_total_s"]["mean"]),
                    "N_over_SU_ge_1p5": bool(n["stats"]["hot_total_s"]["mean"] is not None and
                                             n["stats"]["hot_total_s"]["mean"] >=
                                             1.5 * s["stats"]["hot_total_s"]["mean"]),
                },
            }
    return r, ratios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT + "/timing512.json")
    args = ap.parse_args()
    f4 = ["0004", "0078", "0116", "0128"]
    all_frames = ("0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 "
                  "0141 0154 0166 0178 0191").split()
    res = {}
    r4, ratios4 = summarize(OUT + "/timing_clean", f4)
    res["clean4"] = {"dir": OUT + "/timing_clean", "frames": f4,
                     "records": r4, "ratios": ratios4}
    if os.path.isdir(OUT + "/timing_clean16"):
        r16, ratios16 = summarize(OUT + "/timing_clean16", all_frames)
        res["clean16"] = {"dir": OUT + "/timing_clean16", "frames": all_frames,
                          "records": r16, "ratios": ratios16}
    prim = res.get("clean16") if "clean16" in res else res["clean4"]
    res["primary_source"] = "clean16" if "clean16" in res else "clean4"
    gates = {}
    if prim["ratios"]:
        gates = {k: bool(all(prim["ratios"][h]["gates"][k] for h in HOSTS
                             if h in prim["ratios"])) for k in
                 ("SU_hot_le_1p25", "N_over_SU_ge_1p5")}
    res["gates"] = gates
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("[timing512] primary", res["primary_source"], "gates", gates)
    for key in ("clean4", "clean16"):
        if key in res:
            for h, v in res[key]["ratios"].items():
                print(key, h, v)


if __name__ == "__main__":
    main()
