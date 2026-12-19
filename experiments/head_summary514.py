"""§5.14 summary tables, Nold historical check, paired/relight/typical-worst figures.

All figures use saved linear outputs (novel denoised EXR or relight raw float
arrays) with one fixed global exposure multiplier (1.0) and one fixed sRGB
error color scale [0, 0.25]; no per-image normalization is applied.
Selection rules are fixed in this script before inspecting frame images:
  novel typical = frame whose SF seed-averaged PSNR is closest to the 20-frame
                  SF seed-averaged median (ties resolved by TEST order);
  novel worst   = frame with the lowest SF seed-averaged PSNR;
  relight env typical/worst = same rule on SF seed-0 PSNR within that env.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path
import numpy as np

ROOT = Path("D:/projPaperNew")
RES = ROOT / "results" / "head_generalization_514"
FIG = RES / "figures"
EXPORT = RES / "export"
TEST = ["0009","0019","0029","0039","0049","0059","0069","0079","0089","0099",
        "0109","0119","0129","0139","0149","0159","0169","0179","0189","0198"]
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]
ARMS = ["Nold", "N", "A", "J", "SF", "SU"]
MET = ["psnr", "ssim", "lpips", "fg_srgb_mae"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
ARM_COLOR = dict(zip(ARMS, PALETTE))
EXPOSURE = 1.0
ERR_VMAX = 0.25
ERR_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def dump(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")


def load_exr_rgb(path):
    import cv2
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise RuntimeError(("cannot read", path))
    a = np.asarray(a, dtype=np.float32)
    if a.ndim != 3 or a.shape[2] < 3:
        raise RuntimeError(("bad EXR shape", path, a.shape))
    return np.ascontiguousarray(a[..., 2::-1])


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def display_rgb(lin):
    return srgb(np.clip(np.asarray(lin, np.float32) * EXPOSURE, 0, 1))


def load_mask_bool(path):
    import cv2
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise RuntimeError(("cannot read mask", path))
    if m.ndim == 3:
        m = m[..., 0]
    return m > 127


def display_masked(lin, mask, bg=0.115):
    d = display_rgb(lin)
    out = np.full_like(d, bg)
    out[mask] = d[mask]
    return out


def err_map(pred_rgb_lin, gt_rgb_lin, mask):
    d = np.abs(display_rgb(pred_rgb_lin) - display_rgb(gt_rgb_lin)).mean(-1)
    d = np.clip(d / ERR_VMAX, 0, 1)
    return np.where(mask, d, np.nan)


def arm_means(rows):
    return {k: float(np.mean([float(r[k]) for r in rows])) for k in MET}


def nold_historical_check(novel_scores):
    hist = read(ROOT / "results" / "head_metric_lock" / "novel256" / "official.json")
    exp = read(EXPORT / "novel" / "Nold.json")
    s0 = [r for r in exp["rows"] if int(r["seed"]) == 0]
    if [r["frame"] for r in s0] != TEST:
        raise RuntimeError("Nold seed0 frames not TEST order")
    got_mean = arm_means(s0)
    hist_mean = {k: float(hist["mean"][k]) for k in ("psnr", "ssim", "lpips")}
    pf = dict((str(x[0]).replace(".exr", ""), float(x[1])) for x in hist["per_frame"])
    per_frame = []
    for r in s0:
        st = r["frame"]
        d = float(r["psnr"]) - pf[st]
        per_frame.append({"frame": st, "seed": 0, "replayed_psnr": float(r["psnr"]),
                          "historical_psnr": pf[st], "diff_db": d,
                          "abs_diff_db": abs(d)})
    diffs = {k: got_mean[k] - hist_mean[k] for k in hist_mean}
    out = {
        "historical_ref": str(ROOT / "results" / "head_metric_lock" / "novel256" / "official.json"),
        "historical_sha256": __import__("hashlib").sha256(
            (ROOT / "results" / "head_metric_lock" / "novel256" / "official.json").read_bytes()).hexdigest(),
        "replayed_export": str(EXPORT / "novel" / "Nold.json"),
        "replayed_seed0_mean": got_mean, "historical_mean": hist_mean,
        "mean_diff": diffs,
        "per_frame": per_frame,
        "max_abs_per_frame_psnr_diff_db": max(x["abs_diff_db"] for x in per_frame),
        "thresholds": {"psnr_mean_db": 0.01, "ssim_mean": 1e-4, "lpips_mean": 1e-4},
        "pass": bool(abs(diffs["psnr"]) <= 0.01 and abs(diffs["ssim"]) <= 1e-4
                     and abs(diffs["lpips"]) <= 1e-4),
        "note": "compare re-evaluated Nold seed 0 against historical single-seed reference; "
                "new formal dual-seed mean is not directly compared with historical single-seed mean",
    }
    return out


def select_typical_worst(frames, vals):
    vals = np.asarray(vals, float)
    med = float(np.median(vals))
    typical_i = int(np.argmin([abs(v - med) for v in vals]))
    worst_i = int(np.argmin(vals))
    return {"median_value": med, "typical_frame": frames[typical_i],
            "typical_value": float(vals[typical_i]),
            "worst_frame": frames[worst_i], "worst_value": float(vals[worst_i]),
            "rule": "typical=closest to 20-frame median; worst=lowest; ties by fixed frame order"}


def build_summary(novel, scores):
    out = {"round": "5.14", "novel": {}, "relight": {}, "selections": {},
           "display": {"exposure_multiplier": EXPOSURE, "error_vmax_srgb_mean_abs": ERR_VMAX,
                       "error_ramp": ERR_RAMP, "normalization": "none (no per-image normalization)"}}
    # system means
    systems = {}
    cold = read(RES / "cold_start514.json") if (RES / "cold_start514.json").exists() else None
    for arm in ARMS:
        d = read(EXPORT / "novel" / f"{arm}.json")
        rows = d["rows"]
        m = arm_means(rows)
        m_raw = {k.replace("raw_", "raw_"): float(np.mean([float(r[k]) for r in rows]))
                 for k in ("raw_psnr", "raw_ssim", "raw_lpips", "raw_fg_srgb_mae")}
        m.update(m_raw)
        tr = [float(x["hot_total_s"]) for x in d["timing"]]
        m["hot_mean_s"] = float(np.mean(tr)); m["hot_median_s"] = float(np.median(tr))
        m["hot_p90_s"] = float(np.percentile(tr, 90)); m["hot_min_s"] = float(min(tr))
        m["hot_max_s"] = float(max(tr))
        td = read(RES / "timing" / f"novel_timing_{arm}.json")
        m["peak_gpu_mib"] = int(td["peak_gpu_mib"]); m["peak_render_mib"] = int(td["peak_render_mib"])
        m["setup_load_s"] = float(td["setup_s"])
        m["host_peak_rss_mib"] = float(td["host_peak_rss_mib"])
        m["process_wall_s"] = float(td["process_wall_s"])
        if cold is not None:
            m["cold_start_s"] = float(cold["arms"][arm]["cold_start_s"])
            m["cold_start_definition"] = cold["definition"]
        else:
            m["cold_start_s"] = None
        # Raw novel_timing_*.json's mislabeled cold_start_s field stored total
        # process elapsed; it is preserved raw but never used as cold start here.
        systems[arm] = m
    out["novel"]["systems"] = systems
    out["novel"]["paired"] = novel["paired"]
    out["novel"]["paired_summary"] = {
        pair: {k: {"mean": novel["paired"][pair][k]["mean"],
                   "median": novel["paired"][pair][k]["median"],
                   "ci": novel["paired"][pair][k]["ci"],
                   "positive": novel["paired"][pair][k]["positive"],
                   "wins_better": int(sum(
                       1 for v in novel["paired"][pair][k]["per_frame"].values()
                       if ((float(v) > 0) if k in ("psnr", "ssim") else (float(v) < 0)))),
                   "groups": novel["paired"][pair][k]["groups"],
                   "render_seeds": novel["paired"][pair][k]["render_seeds"]}
               for k in MET}
        for pair in novel["paired"]
    }
    out["novel"]["hot_speedup"] = novel.get("hot_speedup")
    out["novel"]["comparability_review"] = novel.get("comparability_review")
    out["novel"]["Nold_seed0_minus_legacy"] = novel.get("Nold_seed0_minus_legacy")
    out["novel"]["historical_check"] = nold_historical_check(novel)
    # relight summary if present
    if "relight" in scores:
        out["relight"] = scores["relight"]
    out["relight"]["comparability_review"] = scores.get("comparability_review")
    # selections based only on SF PSNR
    dsf = read(EXPORT / "novel" / "SF.json")
    by_fs = {}
    for r in dsf["rows"]:
        by_fs.setdefault(r["frame"], []).append(float(r["psnr"]))
    sf_vals = [float(np.mean(by_fs[f])) for f in TEST]
    out["selections"]["novel_typical_worst"] = select_typical_worst(TEST, sf_vals)
    rel_sel = {}
    for env in ENVS:
        de = read(EXPORT / env / "SF.json")
        vals = [float(r["psnr"]) for r in sorted(de["rows"], key=lambda z: z["frame"])]
        rel_sel[env] = select_typical_worst([f"{i:04d}" for i in range(20)], vals)
    out["selections"]["relight_typical_worst"] = rel_sel
    return out


def make_figures(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, colors
    fig_font = next((f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC",
                                 "SimHei", "Noto Sans CJK JP"]
                     if f in {k.name for k in font_manager.fontManager.ttflist}), None)
    rc = {"axes.unicode_minus": False, "font.size": 9, "axes.edgecolor": "#c2c2c2",
          "axes.linewidth": 0.8, "text.color": "#191919", "axes.labelcolor": "#666666",
          "xtick.color": "#666666", "ytick.color": "#666666"}
    if fig_font:
        rc["font.family"] = fig_font
    plt.rcParams.update(rc)
    FIG.mkdir(parents=True, exist_ok=True)
    sel = summary["selections"]["novel_typical_worst"]
    frames = TEST
    # 1. paired per-frame PSNR difference + bootstrap CI for pre-registered contrasts
    pairs_line = ["SF-Nold", "SU-Nold", "SF-N"]
    pair_col = dict(zip(pairs_line, PALETTE[:3]))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=170)
    ax = axes[0]
    x = np.arange(20)
    for gi in range(4):
        ax.axvspan(gi * 5 - 0.5, gi * 5 + 4.5, color="#f3f6f9" if gi % 2 == 0 else "#ffffff", zorder=0)
    ax.axhline(0, color="#191919", lw=0.9)
    for p in pairs_line:
        ys = [summary["novel"]["paired"][p]["psnr"]["per_frame"][f] for f in frames]
        ax.plot(x, ys, marker="o", ms=3.4, lw=1.6, color=pair_col[p], label=p.replace("-", " − "), zorder=2)
        ax.annotate(p.replace("-", "−"), (x[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color="#191919")
    ax.set_xticks(x); ax.set_xticklabels(frames, rotation=55, fontsize=7)
    ax.set_ylabel("PSNR 配对差（dB；每帧先平均两个种子）")
    ax.set_title("A  逐帧配对 PSNR 差", loc="left", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", color="#e7e7e7", lw=0.7); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    ax2 = axes[1]
    ax2.axvline(0, color="#191919", lw=0.9)
    for i, p in enumerate(pairs_line):
        st = summary["novel"]["paired"][p]["psnr"]
        m = st["mean"]; lo, hi = st["ci"]
        ax2.errorbar(m, 2 - i, xerr=np.array([[m - lo], [hi - m]]), fmt="o", capsize=4,
                     color=pair_col[p], lw=1.7, ms=5)
        ax2.text(m, 2 - i + 0.30, f"{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]", ha="center",
                 fontsize=8, color="#191919")
    ax2.set_yticks([2, 1, 0], [p.replace("-", " − ") for p in pairs_line])
    ax2.set_ylim(-0.55, 2.95)
    ax2.set_xlabel("配对 PSNR 均值差（dB，95% 分层 bootstrap 区间）")
    ax2.set_title("B  预注册对比的均值与区间", loc="left", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", color="#e7e7e7", lw=0.7); ax2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "novel_paired.png", bbox_inches="tight"); plt.close(fig)
    # 2. primary SF-Nold paired CI across four metrics (small multiples, one series)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.6), dpi=170)
    labels = {"psnr": "PSNR（dB）", "ssim": "SSIM", "lpips": "LPIPS（越低越好）",
              "fg_srgb_mae": "前景 sRGB MAE（越低越好）"}
    for ax, met in zip(axes.ravel(), MET):
        st = summary["novel"]["paired"]["SF-Nold"][met]
        m, (lo, hi) = st["mean"], st["ci"]
        ax.axvline(0, color="#191919", lw=0.9)
        ax.errorbar(m, 0, xerr=np.array([[m - lo], [hi - m]]), fmt="o", capsize=5,
                    color=PALETTE[0], lw=1.9, ms=6)
        ax.set_yticks([])
        ax.set_title(labels[met], loc="left", fontsize=9.5, fontweight="bold")
        if met in ("psnr", "ssim"):
            wins = int(st["positive"])
        else:
            wins = int(sum(1 for v in st["per_frame"].values() if float(v) < 0))
        ax.set_xlabel(f"均值 {m:+.5f}；95% CI [{lo:+.5f}, {hi:+.5f}]\n"
                      f"更优 {wins}/20；代数正 {st['positive']}/20",
                      fontsize=8, color="#666666", labelpad=6)
        ax.grid(axis="x", color="#e7e7e7", lw=0.7); ax.set_axisbelow(True)
    fig.suptitle("SF − Nold：四个指标的分层配对 bootstrap 均值与 95% 区间", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "novel_paired_metrics.png", bbox_inches="tight"); plt.close(fig)
    # 3. relight PSNR bars by environment (descriptive six-system comparison)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), dpi=170, sharey=False)
    for ax, env in zip(axes, ENVS):
        vals = [summary["relight"]["means"][a]["by_env"][env]["psnr"] for a in ARMS]
        xs = np.arange(len(ARMS))
        bars = ax.bar(xs, vals, color=[ARM_COLOR[a] for a in ARMS], width=0.68,
                      edgecolor="white", linewidth=1.0)
        lo, hi = min(vals), max(vals)
        pad = max(1.0, hi * 0.06)
        ax.set_ylim(0, hi + pad)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + pad * 0.08, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8, color="#191919")
        ax.set_xticks(xs, ARMS)
        ax.set_title(env, loc="left", fontsize=10, fontweight="bold")
        ax.grid(axis="y", color="#e7e7e7", lw=0.7); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("PSNR（dB）")
    fig.suptitle("同一官方 XML 环境下的重光照 PSNR（512 spp，20 视角）", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG / "relight_psnr.png", bbox_inches="tight"); plt.close(fig)
    # 4. novel typical/worst frames with uniform exposure and error scale
    err_cmap = colors.LinearSegmentedColormap.from_list("seq_blue", ERR_RAMP)
    err_cmap.set_bad("#f2f2f2")
    cols = ["GT", "Nold", "N", "SF", "SU", "|Nold−GT|", "|SF−GT|"]
    sel_frames = [sel["typical_frame"], sel["worst_frame"]]
    sf_rows = read(EXPORT / "novel" / "SF.json")["rows"]
    fig, axes = plt.subplots(2, 7, figsize=(17.2, 5.6), dpi=150)
    for ri, stem in enumerate(sel_frames):
        gt = load_exr_rgb(RES / "novel" / "gt" / f"{stem}.exr")
        mask = load_mask_bool(RES / "novel" / "gt" / f"{stem}.png")
        imgs = {"GT": gt}
        for arm in ("Nold", "N", "SF", "SU"):
            d = read(EXPORT / "novel" / f"{arm}.json")
            row = [r for r in d["rows"] if r["frame"] == stem and int(r["seed"]) == 0][0]
            imgs[arm] = load_exr_rgb(row["den_exr"])
        for ci, name in enumerate(cols):
            ax = axes[ri, ci]
            if name in imgs:
                ax.imshow(display_masked(imgs[name], mask))
            else:
                src = "Nold" if "Nold" in name else "SF"
                ax.imshow(err_map(imgs[src], gt, mask), cmap=err_cmap, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#c2c2c2"); sp.set_linewidth(0.6)
            if ri == 0:
                ax.set_title(name, fontsize=8.5)
        tag = "典型帧" if ri == 0 else "最差帧"
        sfv = [float(r["psnr"]) for r in sf_rows if r["frame"] == stem and int(r["seed"]) == 0][0]
        axes[ri, 0].set_ylabel(f"{tag}\n{stem}\nSF seed0={sfv:.2f} dB",
                               fontsize=8, rotation=0, labelpad=34, va="center")
    fig.suptitle(f"新视角典型/最差帧（仅显示评分前景掩码，掩码外中性灰；统一曝光×{EXPOSURE}；误差色标 0–{ERR_VMAX} 前景 sRGB 平均绝对误差）",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    cax = fig.add_axes([0.78, 0.025, 0.16, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=err_cmap),
                      cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["0", f"{ERR_VMAX}"])
    cax.tick_params(labelsize=7, length=2)
    cax.set_title("前景 sRGB 平均绝对误差（灰=掩码外）", fontsize=7, pad=2)
    fig.savefig(FIG / "novel_typical_worst.png", bbox_inches="tight"); plt.close(fig)
    # 5. relight typical/worst per env
    rel_root = ROOT / "third_party" / "nerf-emitter-main" / "data" / "instant-ngp" / "relight_evaluate"
    for env in ENVS:
        s = summary["selections"]["relight_typical_worst"][env]
        sel_frames = [s["typical_frame"], s["worst_frame"]]
        fig, axes = plt.subplots(2, 7, figsize=(17.2, 5.6), dpi=150)
        for ri, stem in enumerate(sel_frames):
            gt = load_exr_rgb(rel_root / f"head_in_{env}" / "images" / f"{stem}.exr")
            mask = load_mask_bool(rel_root / f"head_in_{env}" / "masks" / f"{stem}.png")
            imgs = {"GT": gt}
            for arm in ("Nold", "N", "SF", "SU"):
                npy = RES / "relight" / "raw" / env / arm / f"{stem}.npy"
                if npy.exists():
                    imgs[arm] = np.load(str(npy)).astype(np.float32)
                else:
                    # fallback: use exported row path recorded in relight row
                    d = read(EXPORT / env / f"{arm}.json")
                    row = [r for r in d["rows"] if r["frame"] == stem][0]
                    imgs[arm] = np.load(str(row["raw_rgb_npy"])).astype(np.float32)
            for ci, name in enumerate(cols):
                ax = axes[ri, ci]
                if name in imgs:
                    ax.imshow(display_masked(imgs[name], mask))
                else:
                    src = "Nold" if "Nold" in name else "SF"
                    ax.imshow(err_map(imgs[src], gt, mask), cmap=err_cmap, vmin=0, vmax=1)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#c2c2c2"); sp.set_linewidth(0.6)
                if ri == 0:
                    ax.set_title(name, fontsize=8.5)
            tag = "典型帧" if ri == 0 else "最差帧"
            axes[ri, 0].set_ylabel(f"{tag}\n{stem}\nSF seed0={s['typical_value'] if ri==0 else s['worst_value']:.2f} dB",
                                   fontsize=8, rotation=0, labelpad=34, va="center")
        fig.suptitle(f"重光照 {env} 典型/最差帧（仅显示评分前景掩码，掩码外中性灰；统一曝光×{EXPOSURE}；误差色标 0–{ERR_VMAX}）",
                     fontsize=10.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0.05, 1, 0.94])
        cax = fig.add_axes([0.78, 0.025, 0.16, 0.018])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=err_cmap),
                          cax=cax, orientation="horizontal")
        cb.set_ticks([0, 1]); cb.set_ticklabels(["0", f"{ERR_VMAX}"])
        cax.tick_params(labelsize=7, length=2)
        cax.set_title("前景 sRGB 平均绝对误差（灰=掩码外）", fontsize=7, pad=2)
        fig.savefig(FIG / f"relight_typical_worst_{env}.png", bbox_inches="tight"); plt.close(fig)


def markdown_tables(summary):
    s = summary["novel"]["systems"]
    lines = ["### 新视角六系统（20 视角 × 2 种子，256 spp）", "",
             "| 系统 | PSNR | SSIM | LPIPS | 前景 sRGB MAE | raw PSNR | 热均值 s | 中位 s | P90 s | 冷启动 s | 峰值显存 MiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        m = s[a]
        lines.append(f"| {a} | {m['psnr']:.4f} | {m['ssim']:.6f} | {m['lpips']:.6f} | "
                     f"{m['fg_srgb_mae']:.6f} | {m['raw_psnr']:.4f} | {m['hot_mean_s']:.3f} | "
                     f"{m['hot_median_s']:.3f} | {m['hot_p90_s']:.3f} | "
                     f"{(m['cold_start_s'] if m['cold_start_s'] is not None else float('nan')):.2f} | "
                     f"{m['peak_gpu_mib']} |")
    lines += ["", "### 新视角配对（每帧先平均两个种子；均值, 95% CI, 代数正帧数）", "",
              "> 括号内为代数差 > 0 的帧数（程序 positive 口径）。PSNR/SSIM 高者好；"
              "LPIPS/前景 sRGB MAE 低者好，故其“更优帧数”应为代数差 < 0 的帧数"
              "（见 `summary514.json` 的 `paired_summary.*.wins_better`）。", "",
              "| 对比 | PSNR | SSIM | LPIPS | 前景 sRGB MAE |", "|---|---|---|---|---|"]
    for p in summary["novel"]["paired"]:
        cells = []
        for k in MET:
            z = summary["novel"]["paired"][p][k]
            cells.append(f"{z['mean']:+.4f} [{z['ci'][0]:+.4f}, {z['ci'][1]:+.4f}] ({z['positive']}/20)")
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    lines += ["", "### 重光照（512 spp，每环境 20 视角，等权宏平均）", "",
              "| 系统 | 环境 | PSNR | SSIM | LPIPS | 前景 sRGB MAE |", "|---|---|---:|---:|---:|---:|"]
    for a in ARMS:
        for env in ENVS:
            v = summary["relight"]["means"][a]["by_env"][env]
            lines.append(f"| {a} | {env} | {v['psnr']:.4f} | {v['ssim']:.6f} | {v['lpips']:.6f} | {v['fg_srgb_mae']:.6f} |")
        v = summary["relight"]["means"][a]["macro"]
        lines.append(f"| {a} | **macro** | {v['psnr']:.4f} | {v['ssim']:.6f} | {v['lpips']:.6f} | {v['fg_srgb_mae']:.6f} |")
    return "\n".join(lines)


def main():
    novel = read(RES / "novel514.json")
    scores = read(RES / "scores514.json")
    summary = build_summary(novel, scores)
    dump(summary["novel"]["historical_check"], RES / "nold_historical_check.json")
    make_figures(summary)
    summary["tables_markdown"] = markdown_tables(summary)
    dump(summary, RES / "summary514.json")
    (RES / "tables514.md").write_text(summary["tables_markdown"] + "\n", encoding="utf8")
    print("SUMMARY514_DONE", RES / "summary514.json", flush=True)
    print(summary["tables_markdown"])


if __name__ == "__main__":
    main()
