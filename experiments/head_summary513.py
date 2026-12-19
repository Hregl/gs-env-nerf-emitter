"""§5.13 aggregation: six-system performance table, paired contrasts and plots.

Reads the native eval JSONs, clean timing JSONs, score513.json, training logs
and validation witnesses. Writes results/head_paired_513/summary513.json,
summary513.md and plots under results/head_paired_513/plots/.
Never reads or renders any sealed frame.
"""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np

ROOT = Path("D:/projPaperNew")
RES = ROOT / "results/head_paired_513"
EVAL = RES / "eval"
TIMING = RES / "timing"
LOGS = RES / "logs"
PLOTS = RES / "plots"
ARMS = ["N", "A", "J", "SF", "SU", "Nold"]
METRICS = ["psnr", "ssim", "lpips", "fg_srgb_mae", "fg_srgb_psnr",
           "fg_srgb_psnr_raw", "mape"]
PRETRAIN_S = 118.81884384155273
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()


def jload(p):
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf8"))


def eval_means(ev):
    out = {}
    for m in METRICS:
        vals = []
        for f in FRAMES:
            for s in ("1", "1001"):
                z = ev["frames"].get(f, {}).get("seeds", {}).get(s)
                if z and m in z and z[m] is not None:
                    vals.append(float(z[m]))
        out[m] = float(np.mean(vals)) if vals else None
        if m == "psnr":
            out["n_values"] = len(vals)
    return out


def eval_groups(ev):
    out = {}
    for g in (0, 1, 2, 3):
        fs = FRAMES[g * 4:(g + 1) * 4]
        vals = []
        for f in fs:
            for s in ("1", "1001"):
                z = ev["frames"].get(f, {}).get("seeds", {}).get(s)
                if z and "psnr" in z:
                    vals.append(float(z["psnr"]))
        out[str(g)] = float(np.mean(vals)) if vals else None
    return out


def eval_seeds(ev):
    out = {}
    for s in ("1", "1001"):
        vals = [float(ev["frames"][f]["seeds"][s]["psnr"]) for f in FRAMES
                if f in ev["frames"] and s in ev["frames"][f].get("seeds", {})]
        out[s] = float(np.mean(vals)) if vals else None
    return out


def training_stats(arm):
    if arm == "Nold":
        return {"training_time_s": None, "training_time_note": "historical model, no new training",
                "train_peak_mib": None, "process_elapsed_s": None, "pretrain_shared_s": None}
    rows = []
    p = LOGS / f"train_{arm}_steps.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if 2000 <= int(r["step"]) <= 2319:
                    rows.append(r)
    wall = [float(r["wall_s"]) for r in rows]
    prog = jload(LOGS / f"progress_{arm}.json") or {}
    peak = prog.get("gpu_peak_mib")
    if peak is None:
        ck = jload(LOGS / f"train_{arm}_checkpoints.json") or {}
        peaks = [v.get("gpu_peak_mib", 0) for v in ck.values() if isinstance(v, dict)]
        peak = max(peaks) if peaks else None
    return {
        "training_time_s": float(sum(wall)) if wall else None,
        "mi_steps": len(rows),
        "step_wall_mean_s": float(np.mean(wall)) if wall else None,
        "step_wall_min_s": float(np.min(wall)) if wall else None,
        "step_wall_max_s": float(np.max(wall)) if wall else None,
        "train_peak_mib": int(peak) if peak is not None else None,
        "process_elapsed_s": prog.get("elapsed_s"),
        "pretrain_shared_s": PRETRAIN_S,
        "estimated_standalone_train_s": (PRETRAIN_S + float(sum(wall))) if wall else None,
    }


def fmt(x, n=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        if not np.isfinite(x):
            return "—"
        return f"{x:.{n}f}"
    return str(x)


def make_plots(summary, evals, timings, scores):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"error": repr(exc)}
    PLOTS.mkdir(parents=True, exist_ok=True)
    # Fixed color order (Okabe-Ito-inspired, distinct in normal and CVD vision)
    colors = {"N": "#0072B2", "A": "#E69F00", "J": "#009E73",
              "SF": "#D55E00", "SU": "#CC79A7", "Nold": "#7B3294"}
    paths = {}
    arms = [a for a in ARMS if a in summary["systems"]]

    # 1. PSNR per system
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(arms))
    vals = [summary["systems"][a]["eval_means"].get("psnr") for a in arms]
    valid = [v for v in vals if v is not None]
    if not valid:
        return paths
    ax.bar(x, vals, color=[colors[a] for a in arms], width=0.62)
    for i, v in enumerate(vals):
        if v is not None:
            ax.text(i, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, arms)
    ax.set_ylabel("PSNR (dB, internal 16 views × 2 seeds)")
    ax.set_ylim(min(valid) - 1.5, max(valid) + 1.2)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    p = PLOTS / "psnr_systems.png"; fig.savefig(p, dpi=160); plt.close(fig)
    paths["psnr_systems"] = str(p)

    # 2. Hot render mean
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    vals = [summary["systems"][a]["timing"]["stats"]["hot_total_s"]["mean"] if summary["systems"][a]["timing"] else None for a in arms]
    fin = [v if v is not None else 0 for v in vals]
    ax.bar(x, fin, color=[colors[a] for a in arms], width=0.62)
    for i, v in enumerate(vals):
        if v is not None:
            ax.text(i, v * 1.03, f"{v:.2f}s", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, arms)
    ax.set_yscale("log")
    ax.set_ylabel("Hot render time per frame (s, log)")
    ax.grid(axis="y", alpha=0.25, which="both")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    p = PLOTS / "timing_hot_systems.png"; fig.savefig(p, dpi=160); plt.close(fig)
    paths["timing_hot_systems"] = str(p)

    # 3. PSNR differences vs N per frame (paired)
    if "N" in evals and "SF" in evals:
        fig, ax = plt.subplots(figsize=(8.0, 3.8))
        idx = np.arange(len(FRAMES))
        for arm in [a for a in ("SF", "SU", "J", "A") if a in evals]:
            diffs = []
            for f in FRAMES:
                def pmean(ev):
                    z = []
                    for s in ("1", "1001"):
                        z.append(float(ev["frames"][f]["seeds"][s]["psnr"]))
                    return float(np.mean(z))
                diffs.append(pmean(evals[arm]) - pmean(evals["N"]))
            ax.plot(idx, diffs, marker="o", ms=4, lw=1.6, color=colors[arm], label=arm)
        if "Nold" in evals:
            diffs = []
            for f in FRAMES:
                def pmean(ev):
                    z = []
                    for s in ("1", "1001"):
                        z.append(float(ev["frames"][f]["seeds"][s]["psnr"]))
                    return float(np.mean(z))
                diffs.append(pmean(evals["Nold"]) - pmean(evals["N"]))
            ax.plot(idx, diffs, marker="s", ms=4, lw=1.6, color=colors["Nold"], label="Nold")
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(idx, FRAMES, rotation=45, fontsize=7)
        ax.set_ylabel("PSNR − N per frame (dB)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=3, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        p = PLOTS / "psnr_delta_vs_N_per_frame.png"; fig.savefig(p, dpi=160); plt.close(fig)
        paths["psnr_delta_vs_N_per_frame"] = str(p)

    # 4. Training step wall vs u
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    any_curve = False
    for arm in [a for a in ARMS if a != "Nold"]:
        rows = []
        pp = LOGS / f"train_{arm}_steps.jsonl"
        if pp.exists():
            for ln in pp.read_text(encoding="utf8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if 2000 <= int(r["step"]) <= 2319:
                        rows.append(r)
        if rows:
            u = [int(r["step"]) - 1999 for r in rows]
            w = [float(r["wall_s"]) for r in rows]
            ax.plot(u, w, lw=1.2, color=colors[arm], label=arm)
            any_curve = True
    if any_curve:
        ax.set_xlabel("Completed Mitsuba updates u")
        ax.set_ylabel("Step wall (s)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=5, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        p = PLOTS / "training_step_wall.png"; fig.savefig(p, dpi=160); plt.close(fig)
        paths["training_step_wall"] = str(p)
    else:
        plt.close(fig)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--append-results-doc", action="store_true")
    args = ap.parse_args()
    scores = jload(RES / "scores513.json")
    summary = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "scope": "§5.13 internal development views (16 frames x 2 render seeds); "
                        "one training seed; sealed 20 views and relighting remain closed",
               "systems": {}, "paired": {}, "answers": {}, "artifacts": {}}
    evals = {}
    for arm in ARMS:
        ev = jload(EVAL / f"{arm}256.json")
        tm = jload(TIMING / f"{arm}_timing.json")
        replay = jload(EVAL / f"replay_{arm}.json")
        if ev:
            evals[arm] = ev
            em = eval_means(ev)
            rec = {
                "eval_means": em,
                "eval_seeds_psnr": eval_seeds(ev),
                "eval_groups_psnr": eval_groups(ev),
                "nerf_queries_total": ev.get("nerf_queries_total"),
                "run513": ev.get("run513"),
                "eval_process_wall_s": ev.get("eval_process_wall_s"),
                "replay_psnr_diff": (replay or {}).get("official_metric_replay_diff", {}).get("psnr", {}).get("diff"),
                "replay_raw_rel_l1": (replay or {}).get("raw_replay_diff", {}).get("rel_l1"),
                "replay_den_rel_l1": (replay or {}).get("den_replay_diff", {}).get("rel_l1"),
            }
        else:
            rec = {"eval_means": {}, "missing": True}
        rec["timing"] = tm
        rec["training"] = training_stats(arm)
        summary["systems"][arm] = rec
    if scores:
        summary["paired_from_score513"] = scores.get("paired")
        for key, val in (scores.get("paired") or {}).items():
            if "psnr" in val:
                p = val["psnr"]
                summary["paired"][key] = {
                    "psnr_mean": p.get("mean"), "psnr_ci": p.get("ci"),
                    "psnr_render_seeds": p.get("render_seeds"),
                    "psnr_groups": p.get("groups"), "psnr_win_frames": p.get("positive"),
                    "all_metrics": val,
                }
    # focused answers
    def sysm(a, m):
        return summary["systems"].get(a, {}).get("eval_means", {}).get(m)
    def hot(a):
        t = summary["systems"].get(a, {}).get("timing")
        return t["stats"]["hot_total_s"]["mean"] if t else None
    ans = {}
    for cmp_arm in ("SF", "SU", "J", "A"):
        key = f"{cmp_arm}-N"
        pr = summary["paired"].get(key)
        sn = summary["systems"]
        ans[f"{cmp_arm}_vs_N"] = {
            "psnr_delta": sysm(cmp_arm, "psnr") - sysm("N", "psnr")
            if (sysm(cmp_arm, "psnr") is not None and sysm("N", "psnr") is not None) else None,
            "paired": pr,
            "hot_speed_ratio_N_over_arm": (hot("N") / hot(cmp_arm)) if (hot("N") and hot(cmp_arm)) else None,
        }
    for cmp_arm in ("SF", "SU"):
        key = f"{cmp_arm}-Nold"
        pr = summary["paired"].get(key)
        ans[f"{cmp_arm}_vs_Nold"] = {
            "psnr_delta": sysm(cmp_arm, "psnr") - sysm("Nold", "psnr")
            if (sysm(cmp_arm, "psnr") is not None and sysm("Nold", "psnr") is not None) else None,
            "paired": pr,
            "hot_speed_ratio_Nold_over_arm": (hot("Nold") / hot(cmp_arm)) if (hot("Nold") and hot(cmp_arm)) else None,
        }
    summary["answers"] = ans
    # best GS by eval mean psnr
    gs = [a for a in ("A", "J", "SF", "SU") if sysm(a, "psnr") is not None]
    summary["best_gs_by_psnr"] = max(gs, key=lambda a: sysm(a, "psnr")) if gs else None
    summary["artifacts"] = make_plots(summary, evals, {}, scores)

    # tables markdown
    lines = ["### 5.13 six-system internal table", "",
             "| system | PSNR | SSIM | LPIPS | fg sRGB MAE | hot render s/frame | train wall (320 MI) s | train peak MiB | render peak MiB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        s = summary["systems"][arm]
        em = s["eval_means"]
        tm = s["timing"] or {}
        tr = s["training"]
        hotv = tm.get("stats", {}).get("hot_total_s", {}).get("mean") if tm else None
        rpeak = tm.get("peak_mib") if tm else None
        lines.append(f"| {arm} | {fmt(em.get('psnr'))} | {fmt(em.get('ssim'))} | "
                     f"{fmt(em.get('lpips'))} | {fmt(em.get('fg_srgb_mae'))} | "
                     f"{fmt(hotv,3)} | {fmt(tr.get('training_time_s'),1)} | "
                     f"{tr.get('train_peak_mib')} | {rpeak} |")
    lines += ["", "### 5.13 paired PSNR contrasts (SF-N, SF-Nold, SU-N, SU-Nold, J-A, SF-J, SU-J)", "",
              "| contrast | mean dB | 95% CI | seed1/seed1001 | groups 0/90/180/270 | win frames |",
              "|---|---|---|---|---|---|"]
    for key in ["SF-N", "SF-Nold", "SU-N", "SU-Nold", "J-A", "SF-J", "SU-J"]:
        p = summary["paired"].get(key)
        if not p:
            lines.append(f"| {key} | — | — | — | — | — |")
            continue
        ci = p["psnr_ci"]
        lines.append(f"| {key} | {fmt(p['psnr_mean'])} | [{fmt(ci[0])}, {fmt(ci[1])}] | "
                     f"{fmt(p['psnr_render_seeds'][0])}/{fmt(p['psnr_render_seeds'][1])} | "
                     f"{'/'.join(fmt(x,3) for x in p['psnr_groups'])} | {p['psnr_win_frames']}/16 |")
    md = "\n".join(lines) + "\n"
    (RES / "summary513.md").write_text(md, encoding="utf8")
    (RES / "summary513.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print(md)
    print("wrote", RES / "summary513.json")
    if args.append_results_doc:
        doc = ROOT / "docs/RESULTS.md"
        txt = doc.read_text(encoding="utf8")
        if "### 5.13" in txt or "## 5.13" in txt:
            raise SystemExit("docs/RESULTS.md already contains 5.13")
        with open(doc, "a", encoding="utf8") as f:
            f.write("\n\n" + md)
        print("appended docs/RESULTS.md")


if __name__ == "__main__":
    main()
