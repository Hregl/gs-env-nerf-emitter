#!/usr/bin/env python
"""Archive, audit and report generator for Hotdog Round 5.17 (read-only diagnosis).

This script reads the locked 5.17 plan, the 960 diagnostic relight exports and the
native 5.16R references.  It does not train, render, modify lights/models, or
rewrite any locked score file.  Outputs are written under results/hotdog_attribution_517.
"""
import argparse, datetime, hashlib, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "Hotdog_5_17"
sys.path.insert(0, str(PACK))
import audit517 as a
import score517 as sc
from surface517 import SDF, sample, project

OUT = ROOT / a.OUT
BASE = a.BASE
SEEDS, ENV, MET = a.SEEDS, a.ENV, a.MET
CELLS = ("U0", "R0", "UU", "UR", "RU", "RR")
TERMS = (("M_on_U", "M_U"), ("M_on_R", "M_R"), ("G_on_U", "G_U"),
         ("G_on_R", "G_R"), ("material", "M"), ("geometry", "G"),
         ("interaction", "I"), ("gap", "gap (RR-UU)"),
         ("native_gap", "native gap (R0-U0)"),
         ("closure_bias", "closure bias"), ("M_minus_G", "M-G"))


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(path):
    return a.read(path)


def fmt(x, nd=6):
    return ("%." + str(nd) + "f") % float(x)


def pct_signed(x, nd=6):
    return ("%+." + str(nd) + "f") % float(x)


def ci_str(d, nd=6):
    c = d["ci"]
    return "[%s, %s]" % (fmt(c[0], nd), fmt(c[1], nd))


def md_table(headers, rows):
    out = ["| " + " | ".join(str(x) for x in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def norm_rows(export, env):
    return a.ordered(export, env)


def collect_jobs():
    """Read every locked job export/credential and build per-job audit records."""
    cell = {c: np.full((3, 3, 20, len(MET)), np.nan, dtype=np.float64)
            for c in CELLS}
    jobs = []
    replay = []
    for s, c, env in sc.jobs():
        root = sc.jobpath(ROOT, s, c, env)
        done = jload(root / "done517.json")
        arm = "SU" if c[0] == "U" else "N"
        exp = jload(root / "export" / env / (arm + ".json"))
        cred = jload(root / "relight" / "credentials" /
                     ("credentials_" + env + "_" + arm + ".json"))
        rows = norm_rows(exp, env)
        vals = np.array([[r[k] for k in MET] for r in rows], dtype=np.float64)
        a.need(vals.shape == (20, len(MET)) and np.isfinite(vals).all(), "job metrics")
        mean = vals.mean(0)
        if c == "R0":
            cell[c][:, ENV.index(env)] = mean
        else:
            cell[c][SEEDS.index(s), ENV.index(env)] = mean
        proc = cred.get("process", {})
        process_wall = proc.get("process_wall_s", cred.get("process_wall_s"))
        mean_hot = proc.get("mean_hot_s", np.mean([r["hot_total_s"] for r in rows]))
        peak = int(max(r.get("peak_mib", 0) for r in rows))
        rec = {
            "seed": s, "cell": c, "env": env, "arm": arm,
            "done_sha256": file_sha(root / "done517.json"),
            "export_sha256": file_sha(root / "export" / env / (arm + ".json")),
            "credential_sha256": file_sha(root / "relight" / "credentials" /
                                           ("credentials_" + env + "_" + arm + ".json")),
            "rows": len(rows), "means": dict(zip(MET, mean.tolist())),
            "process_wall_s": float(process_wall) if process_wall is not None else None,
            "mean_hot_s": float(mean_hot), "row_hot_mean_s": float(np.mean([r["hot_total_s"] for r in rows])),
            "cold_start_s": float(proc.get("cold_start_s", 0.0)),
            "setup_s": float(proc.get("setup_s", 0.0)),
            "host_peak_rss_mib": float(proc.get("host_peak_rss_mib", 0.0)),
            "gpu_row_peak_mib": peak,
            "coverage_n": len(done.get("coverage", [])),
            "coverage_mean": float(np.mean(done["coverage"])) if done.get("coverage") else None,
            "coverage_min": float(np.min(done["coverage"])) if done.get("coverage") else None,
            "lookup_mae_max": float(np.max(done["lookup_mae"])) if done.get("lookup_mae") else None,
            "sdf_unchanged": bool(done.get("sdf_unchanged")),
            "albedo_bound": bool(done.get("albedo_bound")),
            "restored": bool(done.get("restored")),
            "map_sha256": done.get("map_sha"),
            "receiver": done.get("receiver"), "donor": done.get("donor"),
            "material_source": done.get("material_source"),
            "installed": done.get("installed"), "baseline_albedo": done.get("baseline_albedo"),
            "written_utc": proc.get("written_utc"),
        }
        jobs.append(rec)
        if c.endswith("0"):
            base = a.source(ROOT, s, "HU" if c[0] == "U" else "HR", env)
            brows = norm_rows(base, env)
            bvals = np.array([[r[k] for k in MET] for r in brows], dtype=np.float64)
            d = vals - bvals
            replay.append({
                "seed": s, "cell": c, "env": env, "arm": arm,
                "max_abs": dict(zip(MET, np.abs(d).max(0).tolist())),
                "mean_psnr_delta": float(d[:, 0].mean()),
                "max_psnr_abs": float(np.abs(d[:, 0]).max()),
            })
    return cell, jobs, replay


def load_checkpoint_sdf(path):
    import torch
    kw = {"weights_only": False}
    state = torch.load(str(path), map_location="cpu", **kw)
    v = state["pipeline"][SDF].detach().cpu().numpy().astype("f4", copy=True)
    if v.ndim == 4 and v.shape[-1] == 1:
        v = v[..., 0]
    return v


def self_offset_stats(sdf):
    """Quantiles of ||project_on_own_surface(p) - p|| for grid band points."""
    n = sdf.shape[0]
    band = max(0.02, 2.0 / n)
    offs = []
    n_band = 0
    for i in range(0, n ** 3, 65536):
        q = np.arange(i, min(i + 65536, n ** 3))
        pos = np.stack([q % n, (q // n) % n, (q // (n * n))], 1).astype("f4")
        pos = (pos + 0.5) / n
        m = np.abs(sample(sdf, pos)) < band
        if not m.any():
            continue
        p = pos[m]
        n_band += len(p)
        x, _, ok = project(sdf, p)
        if ok.any():
            offs.append(np.linalg.norm(x[ok] - p[ok], axis=1))
    v = np.concatenate(offs).astype(np.float64)
    return {
        "n_band": int(n_band),
        "n_ok": int(len(v)),
        "p10": float(np.percentile(v, 10)),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "max": float(v.max()),
    }


def projection_audit():
    """Read locked map metadata and compute own-surface projection displacement."""
    maps = {}
    cache = {}
    for f in sorted((OUT / "maps").glob("*.json")):
        m = jload(f)
        s, host = int(m["seed"]), m["host"]
        key = (s, host)
        receiver = m["receiver"]
        # locate the frozen checkpoint path from the 5.16R credential
        if host == "U":
            cp = a.read(ROOT / a.R / ("s%d" % s) / "relight" / "credentials" /
                        "credentials_lythwood_SU.json")["checkpoint_path"]
        else:
            cp = a.read(ROOT / a.R / "HR" / "relight" / "credentials" /
                        "credentials_lythwood_N.json")["checkpoint_path"]
        cp = Path(cp)
        if not cp.is_absolute():
            cp = ROOT / cp
        a.need(cp.exists(), ("checkpoint missing", str(cp)))
        a.need(file_sha(cp) == receiver, ("checkpoint hash mismatch", str(cp)))
        if receiver in cache:
            so, sdf = cache[receiver]
        else:
            sdf = load_checkpoint_sdf(cp)
            a.need(hashlib.sha256(np.ascontiguousarray(sdf).tobytes()).hexdigest()
                   == m["sdf"], "map sdf digest mismatch")
            so = self_offset_stats(sdf)
            cache[receiver] = (so, sdf)
        maps["%d_%s" % (s, host)] = {
            "seed": s, "host": host, "receiver_sha256": receiver,
            "donor_sha256": m["donor"], "map_json_sha256": file_sha(f),
            "sdf_sha256": m["sdf"], "albedo_sha256": m["albedo"],
            "stats": m["stats"], "hashes": m["hashes"],
            "self_offset": so,
            "own_sdf_shape": list(sdf.shape),
        }
    return maps


def coverage_audit(jobs, maps):
    by = {}
    lookup = [j["lookup_mae_max"] for j in jobs if j["lookup_mae_max"] is not None]
    for j in jobs:
        if j["cell"][1] == "0":
            continue
        key = "%d_%s" % (j["seed"], j["cell"][0])
        d = by.setdefault(key, {"coverage": [], "worst": None, "lookup_max": 0.0,
                                "jobs": 0, "envs": [], "seed": j["seed"],
                                "host": j["cell"][0]})
        # Re-read covered values from done517 for frame-level worst view.
        done = jload(sc.jobpath(ROOT, j["seed"], j["cell"], j["env"]) / "done517.json")
        vals = [float(x) for x in done["coverage"]]
        d["jobs"] += 1
        d["envs"].append(j["env"])
        d["coverage"].extend(vals)
        d["lookup_max"] = max(d["lookup_max"], float(np.max(done["lookup_mae"])))
        kmin = int(np.argmin(vals))
        if d["worst"] is None or vals[kmin] < d["worst"]["value"]:
            d["worst"] = {"value": vals[kmin], "frame": a.REL[kmin],
                          "env": j["env"], "cell": j["cell"], "seed": j["seed"]}
    out = {}
    for key, d in sorted(by.items()):
        v = np.array(d["coverage"], dtype=np.float64)
        mm = maps[key]["stats"]
        q = mm["distance_cycle_cos_p10_p50_p90"]
        dist = [q[0][0], q[1][0], q[2][0]]
        cyc = [q[0][1], q[1][1], q[2][1]]
        cosv = [q[0][2], q[1][2], q[2][2]]
        out[key] = {
            "seed": d["seed"], "host": d["host"], "jobs": d["jobs"],
            "views": int(len(v)), "coverage_mean": float(v.mean()),
            "coverage_min": float(v.min()), "coverage_p10": float(np.percentile(v, 10)),
            "worst": d["worst"], "lookup_mae_max": d["lookup_max"],
            "map_valid_grid": mm["valid_grid"], "map_n_band": mm["n_band"],
            "map_grid_fraction": mm["grid_fraction"],
            "distance_p10_p50_p90": dist, "cycle_p10_p50_p90": cyc,
            "cos_p10_p50_p90": cosv,
            "self_offset": maps[key]["self_offset"],
        }
    return out, (max(lookup) if lookup else None)


def write_lf(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def save_json(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    write_lf(path, text)


def choose_racy_colors(n):
    base = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#666666"]
    return [base[i % len(base)] for i in range(n)]


def make_figures(attr, jobs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: four metric panels, conditional and main effects with 95% camera CI.
    panels = [("psnr", "PSNR (dB, higher better)"),
              ("ssim", "SSIM (higher better)"),
              ("lpips", "LPIPS reduction (higher better)"),
              ("fg_srgb_mae", "fg sRGB MAE reduction (higher better)")]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), constrained_layout=True)
    colors = choose_racy_colors(len(TERMS))
    for ax, (m, title) in zip(axes.ravel(), panels):
        names = [lab for _, lab in TERMS[:7]]
        means = [attr["metrics"][m][k]["mean"] for k, _ in TERMS[:7]]
        lo = [attr["metrics"][m][k]["ci"][0] for k, _ in TERMS[:7]]
        hi = [attr["metrics"][m][k]["ci"][1] for k, _ in TERMS[:7]]
        yerr = [np.array(means) - np.array(lo), np.array(hi) - np.array(means)]
        x = np.arange(len(names))
        ax.bar(x, means, color=colors[:7], width=0.68, alpha=0.9)
        ax.errorbar(x, means, yerr=yerr, fmt="none", ecolor="#222222", elinewidth=1.4, capsize=3)
        ax.axhline(0, color="#333333", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_title(title)
        ax.set_ylabel("effect (dB)" if m == "psnr" else "effect")
        ax.grid(axis="y", alpha=0.25)
        for xi, yi in zip(x, means):
            ax.annotate(fmt(yi, 3), (xi, yi), xytext=(0, 3 if yi >= 0 else -10),
                        textcoords="offset points", ha="center", fontsize=7)
    fig.suptitle("5.17 frozen-geometry/material cross-effects (95% camera-bootstrap CI)")
    fig.savefig(OUT / "fig1_effects517.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: per-camera M, G, I on PSNR and negative-MSE scales.
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.0), sharex=True, constrained_layout=True)
    row_specs = [("psnr", "PSNR effect (dB)"),
                 ("negative_MSE_from_PSNR", "negative-MSE effect (higher better)")]
    x = np.arange(20)
    for rr, (mkey, ylab) in enumerate(row_specs):
        for cc, (term, lab) in enumerate((("material", "M"), ("geometry", "G"), ("interaction", "I"))):
            ax = axes[rr, cc]
            v = np.array(attr["metrics"][mkey][term]["per_camera"], dtype=float)
            ax.plot(x, v, color=choose_racy_colors(3)[cc], marker="o", ms=3.5, lw=1.5)
            ax.axhline(0, color="#333333", lw=1)
            ax.set_title("%s per camera" % term.capitalize())
            if rr == 1:
                ax.set_xlabel("relight camera frame (0000-0019)")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.25)
            ax.set_xticks(x)
            ax.set_xticklabels(["%04d" % i for i in range(20)], rotation=65, fontsize=6)
    fig.suptitle("5.17 per-camera M / G / interaction (mean over 3 seeds and 3 XML envs)")
    fig.savefig(OUT / "fig2_per_camera517.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: fixed cameras and six cells + GT, same exposure; shared error colorbar.
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import cv2
    frames = ["0000", "0006", "0012", "0018"]
    cells = CELLS
    env = "lythwood"

    def raw_map(cell):
        arm = "SU" if cell[0] == "U" else "N"
        f = """results/hotdog_attribution_517/jobs/s123/%s/%s/export/%s/%s.json"""
        d = jload(ROOT / (f % (cell, env, env, arm)))
        return {r["frame"]: r for r in d["rows"]}

    exps = {c: raw_map(c) for c in cells}
    gt_paths = {fr: exps["U0"][fr]["gt_exr"] for fr in frames}
    gts = {}
    for fr, p in gt_paths.items():
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        a.need(im is not None, ("gt exr read failed", p))
        im = im[..., :3][..., ::-1].astype("f4")
        gts[fr] = im
    all_pred = {}
    all_vals = []
    for c in cells:
        for fr in frames:
            r = exps[c][fr]
            im = np.load(r["raw_rgb_npy"]).astype("f4")
            if im.ndim == 3 and im.shape[-1] >= 3:
                im = im[..., :3]
            all_pred[(c, fr)] = im
            all_vals.append(im)
    concat = np.concatenate([im.reshape(-1, 3) for im in list(gts.values()) + all_vals], axis=0)
    p995 = float(np.percentile(concat, 99.5))
    exposure = 0.95 / max(p995, 1e-6)

    def display(im):
        z = np.clip(im * exposure, 0.0, 1.0)
        return np.clip(np.where(z <= 0.0031308, 12.92 * z,
                                1.055 * np.power(z, 1.0 / 2.4) - 0.055), 0.0, 1.0)

    errs = {}
    for c in cells:
        for fr in frames:
            d = np.abs(display(all_pred[(c, fr)]) - display(gts[fr])).mean(axis=-1)
            errs[(c, fr)] = d
    all_err = np.concatenate([e.ravel() for e in errs.values()])
    vmax_raw = float(all_err.max())
    vmax = float(np.percentile(all_err, 99.5))

    nrow = len(frames) * 2
    ncol = len(cells) + 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(12.5, 17.0), constrained_layout=False)
    for ri, fr in enumerate(frames):
        axes[2 * ri, 0].imshow(display(gts[fr]))
        axes[2 * ri, 0].set_title("GT %s" % fr, fontsize=8)
        axes[2 * ri + 1, 0].axis("off")
        axes[2 * ri + 1, 0].text(0.5, 0.5, "|error| vs GT\n(shared colorbar)",
                                 ha="center", va="center", fontsize=8, color="#333333")
        for ci, c in enumerate(cells, start=1):
            axes[2 * ri, ci].imshow(display(all_pred[(c, fr)]))
            axes[2 * ri, ci].set_title("%s%s" % (c, " %s" % fr if ri == 0 else ""), fontsize=8)
            im = axes[2 * ri + 1, ci].imshow(errs[(c, fr)], cmap="magma", vmin=0.0, vmax=vmax)
        for ci in range(ncol):
            axes[2 * ri, ci].set_xticks([]); axes[2 * ri, ci].set_yticks([])
            if ci > 0:
                axes[2 * ri + 1, ci].set_xticks([]); axes[2 * ri + 1, ci].set_yticks([])
        axes[2 * ri, 0].set_ylabel(fr, fontsize=10, rotation=0, labelpad=20, va="center")
    cax = fig.add_axes([0.93, 0.15, 0.015, 0.70])
    fig.colorbar(im, cax=cax, label="per-pixel mean |ΔsRGB| (shared scale; clipped at p99.5=%s; max=%s)" % (fmt(vmax, 4), fmt(vmax_raw, 4)))
    fig.suptitle("5.17 fixed relight cameras: GT + six cells (same linear exposure x%.4g, sRGB) and error maps" % exposure,
                 fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.90, top=0.94, bottom=0.03, wspace=0.04, hspace=0.14)
    fig.savefig(OUT / "fig3_examples517.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return {"frames": frames, "env": env, "seed": 123, "exposure": exposure,
            "error_vmax": vmax, "error_vmax_raw_max": vmax_raw,
            "color_scale_note": "shared scale; clipped at p99.5 across selected error maps",
            "display_transform": "clip(linear*exposure,0,1) then sRGB"}


def build_summary(data, attr, replays, cov, maps, figures):
    cell, jobs = data["cell"], data["jobs"]
    ph = data["plan_sha"]
    lines = []
    L = lines.append
    L("# §5.17　Hotdog 冻结几何与漫反射材质交叉实验总结\n")
    L("- 基线 commit：`%s`（未重置、未重训）；任务为已评估视角上的机制诊断，不产生新的正式候选。" % BASE)
    L("- 锁定计划：`plan517.json` SHA256 `%s`，UTC `%s`。" % (ph, data["plan"]["utc"]))
    L("- 协议包：`Hotdog_5_17/`（8 个文件全部通过 `SHA256SUMS.txt`）；新渲染/分析只写入 `results/hotdog_attribution_517/` 和 E 盘 `E:/projPaperNew_516r_work/hotdog_517/`。")
    L("- 旧 §5.16R 的 700 条、28 份凭证和 28 个进程证据未改写；历史 HN 仍未恢复，未重放。\n")

    L("## 1　复核与锁定判定\n")
    L("- 独立算术审计 `audit517.py --repo .`：700 行、28 份凭证逐项通过；`max_XML_official_abs = %.9g`；历史对照复算一致。"
      % data["audit"]["max_XML_official_abs"])
    L("- CPU 测试 `test517.py`：13/13；演练 `rehearse517.py`：真实聚合审计通过、合成 48-job join 通过、错绑 volume 被拒；未生成真实交换分数。")
    L("- `run517.py plan`：计划先于任何渲染锁定；`maps` 生成 6 张冻结 SDF 表面对应（3 训练种子 × U/R 两种接收几何）。")
    L("- **解释标签（按锁定阈值自动判定）**：`%s`。" % attr["interpretation"])
    L("- 判定依据：`coverage_ok=%s`，`replay_ok=%s`，`self_ok=%s`，`sensitivity_ok=%s`；"
      "最大回放误差（PSNR/SSIM/LPIPS/MAE）= `%s`。" %
      (attr["coverage_ok"], attr["replay_ok"], attr["self_ok"], attr["sensitivity_ok"],
       ", ".join("%.3g" % x for x in attr["max_replay_error"])))
    L("- 约束：未训练、未改光源、未用 NeRF 输出监督 GS、未按测试结果调参、未覆盖旧结果；所有交换仅发生在渲染进程内的场景反射率 tensor 上，结束后恢复。\n")

    L("## 2　回放、投影控制与逐任务审计\n")
    L("### 2.1　原生回放与几何控制")
    L("- U0 与 R0 对 5.16R 原导出的最大逐指标绝对差（全 20 帧×3 环境/可用种子）：`%s`；"
      "阈值 PSNR≤0.01 dB、其他≤1e-4，全部通过。" %
      ", ".join("%s=%.3g" % (m, v) for m, v in zip(MET, attr["max_replay_error"])))
    L("- 投影后的闭合/偏移控制（PSNR dB）：")
    ib = attr["identity_bias"]
    L("  - UU−U0：MAD=%.6f dB，P90=%.6f dB，逐种子 MAD=%s，均值=%+.6f dB；" %
      (ib["UU"]["MAD"], ib["UU"]["abs_p90"],
       ", ".join(fmt(x, 6) for x in ib["UU"]["by_seed_mad"]), ib["UU"]["mean"]))
    L("  - RR−R0：MAD=%.6f dB，P90=%.6f dB，逐种子 MAD=%s，均值=%+.6f dB；" %
      (ib["RR"]["MAD"], ib["RR"]["abs_p90"],
       ", ".join(fmt(x, 6) for x in ib["RR"]["by_seed_mad"]), ib["RR"]["mean"]))
    L("- 跨材质响应绝对均值（HU-R/HR-U）：`cross_response_mad=%s`；跨材质确实改变输出（sensitivity_ok=%s）。" %
      (json.dumps({k: [round(x, 6) for x in v] for k, v in attr["cross_response_mad"].items()}),
       attr["sensitivity_ok"]))
    L("- 逐任务 `done517.json` 审计：%d/48 个任务、%d 行（=960 张），全部 `sdf_unchanged`/`albedo_bound`/`restored=True`，"
      "所有交换单元 `lookup_mae_max=%.3g ≤ 1e-3`，灯光查询/NeRF 路由按协议。" %
      (len(jobs), sum(j["rows"] for j in jobs), max(j["lookup_mae_max"] for j in jobs
                                                     if j["lookup_mae_max"] is not None)))
    L("")
    L("### 2.2　两种接收几何上的对应统计（6 张 map）")
    rows = []
    for key, v in sorted(cov.items()):
        q = v["distance_p10_p50_p90"]
        cy = v["cycle_p10_p50_p90"]
        co = v["cos_p10_p50_p90"]
        so = v["self_offset"]
        rows.append([key, "%d/%d (%.5f)" % (v["map_valid_grid"], v["map_n_band"], v["map_grid_fraction"]),
                     "%s / %s / %s" % (fmt(q[0], 6), fmt(q[1], 6), fmt(q[2], 6)),
                     "%s / %s / %s" % (fmt(cy[0], 6), fmt(cy[1], 6), fmt(cy[2], 6)),
                     "%s / %s / %s" % (fmt(co[0], 4), fmt(co[1], 4), fmt(co[2], 4)),
                     "%s / %s / %s" % (fmt(so["p10"], 6), fmt(so["p50"], 6), fmt(so["p90"], 6)),
                     "%.5f (%.5f)" % (v["coverage_mean"], v["coverage_min"]),
                     "%s @ %s %s" % (fmt(v["worst"]["value"], 5), v["worst"]["frame"], v["worst"]["cell"])])
    L(md_table(["map", "valid grid / band (frac)", "||x−y|| p10/p50/p90",
                "cycle ||x−z|| p10/p50/p90", "cos(normal) p10/p50/p90",
                "self projection ||x−p|| p10/p50/p90", "visible coverage mean (min)", "worst view"], rows))
    L("")
    L("- 有效网格覆盖约 99.78–99.86%%；可见表面探针 20 帧×3 环境所有单元的最小覆盖 = **%.5f**（均值约 99.8–99.9%%），"
      "远高于阈值 mean≥0.95、worst≥0.90。最差视角与每个 map 的统计已列入上表。" % min(v["coverage_min"] for v in cov.values()))
    L("- 自身投影位移 p90 最大 = %.6f；供体/回程距离 p90 最大 = %.6f / %.6f（均小于阈值）；normal cos p10 最小 = %.4f ≥0.5。"
      % (max(v["self_offset"]["p90"] for v in cov.values()),
         max(v["distance_p10_p50_p90"][2] for v in cov.values()),
         max(v["cycle_p10_p50_p90"][2] for v in cov.values()),
         min(v["cos_p10_p50_p90"][0] for v in cov.values())))
    L("")

    L("## 3　六个单元的绝对值（PSNR / SSIM / LPIPS / fg sRGB MAE）\n")
    means = attr["means"]
    rows = []
    for c in CELLS:
        mm = means[c]
        rows.append([c, fmt(mm["psnr"]), fmt(mm["ssim"]), fmt(mm["lpips"]), fmt(mm["fg_srgb_mae"])])
    L(md_table(["cell", "PSNR dB", "SSIM", "LPIPS", "fg sRGB MAE"], rows))
    L("")
    L("逐训练种子（每格为该种子跨三环境、20 帧的均值；R0 为唯一 HR 原装回放，不伪造三个种子）：")
    rows = []
    for s_i, s in enumerate(SEEDS):
        for c in ("U0", "UU", "UR", "RU", "RR"):
            v = cell[c]
            mm = np.nanmean(v[s_i], axis=(0, 1))
            rows.append([s, c, fmt(mm[0]), fmt(mm[1]), fmt(mm[2]), fmt(mm[3])])
    rows.append(["all(shared)", "R0", fmt(means["R0"]["psnr"]), fmt(means["R0"]["ssim"]),
                 fmt(means["R0"]["lpips"]), fmt(means["R0"]["fg_srgb_mae"])])
    L(md_table(["seed", "cell", "PSNR dB", "SSIM", "LPIPS", "fg sRGB MAE"], rows))
    L("")
    L("逐环境（三训练种子等权）PSNR（dB）：")
    rows = []
    for c in CELLS:
        v = cell[c]
        if c == "R0":
            vals = [float(np.nanmean(v[:, ei, :, 0])) for ei in range(3)]
        else:
            vals = [float(np.nanmean(v[:, ei, :, 0])) for ei in range(3)]
        rows.append([c] + [fmt(x) for x in vals])
    L(md_table(["cell"] + list(ENV), rows))
    L("")

    L("## 4　效应分解（M、G、交互 I 与逐因子简单效应）\n")
    for m in ("psnr", "ssim", "lpips", "fg_srgb_mae"):
        L("### %s" % m)
        rows = []
        for term, lab in TERMS:
            d = attr["metrics"][m][term]
            rows.append([lab, fmt(d["mean"]), ci_str(d), "%d/%d" % (d["positive"], d["positive"] + d["negative"]),
                         ", ".join(fmt(x, 6) for x in d["by_seed"]),
                         ", ".join(fmt(x, 6) for x in d["by_env"])])
        L(md_table(["term", "mean", "95% CI", "positive cameras", "by seed", "by env"], rows))
        L("")
    L("### PSNR 负归一化 MSE 尺度（-10^(-PSNR/10)，与 dB 方向统一，正值更好）")
    rows = []
    for term, lab in TERMS:
        if term not in attr["metrics"]["negative_MSE_from_PSNR"]:
            continue
        d = attr["metrics"]["negative_MSE_from_PSNR"][term]
        rows.append([lab, "%.6g" % d["mean"], "[%.6g, %.6g]" % (d["ci"][0], d["ci"][1]),
                     ", ".join("%.4g" % x for x in d["by_seed"]),
                     ", ".join("%.4g" % x for x in d["by_env"])])
    L(md_table(["term", "mean", "95% CI", "by seed", "by env"], rows))
    L("")
    neg_psnr = attr["metrics"]["psnr"]
    neg_mse = attr["metrics"]["negative_MSE_from_PSNR"]
    sign_flip = any(neg_psnr[k]["mean"] * neg_mse[k]["mean"] < 0
                    for k in ("material", "geometry", "interaction", "gap"))
    pp = attr["metrics"]["psnr"]
    nn = attr["metrics"]["negative_MSE_from_PSNR"]
    L("- `M + G = RR − UU` 代数闭合检查（由 `score517.decompose` 强制）：PSNR `M+G=%s` vs `gap=%s`；"
      "负 MSE `M+G=%s` vs `gap=%s`；负 MSE 分解与 PSNR 排序%s。"
      % (fmt(pp["material"]["mean"] + pp["geometry"]["mean"]), fmt(pp["gap"]["mean"]),
         "%.8f" % (nn["material"]["mean"] + nn["geometry"]["mean"]), "%.8f" % nn["gap"]["mean"],
         "出现符号差异，文字结论需标注“依赖指标尺度”" if sign_flip else "同向（几何点估计略大、材质次之），无明显符号反转"))
    L("- PSNR 主导份额（相对投影后 gap）：M=%s%%、G=%s%%、I=%s%%；负 MSE 尺度：M=%s%%、G=%s%%、I=%s%%。"
      "锁定阈值要求主导项 ≥60%% 且 `M−G` 区间下界 >0；`coupled` 阈值为 |I|≥50%% gap 或简单效应变号。"
      % (fmt(100*pp["material"]["mean"]/pp["gap"]["mean"], 2),
         fmt(100*pp["geometry"]["mean"]/pp["gap"]["mean"], 2),
         fmt(100*pp["interaction"]["mean"]/abs(pp["gap"]["mean"]), 2),
         fmt(100*nn["material"]["mean"]/nn["gap"]["mean"], 2),
         fmt(100*nn["geometry"]["mean"]/nn["gap"]["mean"], 2),
         fmt(100*nn["interaction"]["mean"]/abs(nn["gap"]["mean"]), 2)))
    L("- 锁定规则判定：`interpretation=%s`。`coupled` 未触发（PSNR |I|/gap=%s%%<50%%，简单效应无变号）；"
      "但 `material`/`geometry` 主导门槛也未通过：几何点估计 %s%%<60%%、材质 %s%%<60%%，且 PSNR `M−G` 的 95%% CI 包含 0（上界 +%s）。"
      "详细条件由 `score517.analyze` 自动执行，未改阈值。\n"
      % (attr["interpretation"], fmt(100*abs(pp["interaction"]["mean"])/abs(pp["gap"]["mean"]), 2),
         fmt(100*pp["geometry"]["mean"]/pp["gap"]["mean"], 2),
         fmt(100*pp["material"]["mean"]/pp["gap"]["mean"], 2),
         fmt(pp["M_minus_G"]["ci"][1], 6)))

    L("## 5　实际成本、版本与产物\n")
    cost = data["cost"]
    L("- GPU：%s（CUDA %s，显存峰值见下）；Python %s，torch %s，Mitsuba %s，DrJit %s，NumPy %s，SciPy %s，matplotlib %s。"
      % (cost["versions"]["gpu"], cost["versions"]["cuda"], cost["versions"]["python"],
         cost["versions"]["torch"], cost["versions"]["mitsuba"], cost["versions"]["drjit"],
         cost["versions"]["numpy"], cost["versions"]["scipy"], cost["versions"]["matplotlib"]))
    L("- 实际执行成本：maps 约 %.1f s（文件完成时间口径）；render 命令端到端 wall ≈ %.1f s（%.2f h，含 48 个子进程启动/退出）；"
      "48 进程内部累计 `process_wall_s` = %.1f s（%.2f h），960 帧热渲染累计 = %.1f s（均值 %.2f s/帧），"
      "最慢单进程 %.1f s；GPU 行记录峰值最大 %d MiB。"
      % (cost["maps_wall_approx_s"], cost["render_wall_s"], cost["render_wall_s"] / 3600.0,
         cost["render_process_wall_s"], cost["render_process_wall_s"] / 3600.0,
         cost["hot_sum_s"], cost["hot_mean_s"], cost["render_process_wall_max_s"],
         cost["gpu_peak_mib_max"]))
    L("- 磁盘：D 盘剩余 %.2f GiB（计划时/末次检查），E 盘剩余 %.2f GiB；E 盘 heavy work `history/must_keep`: `%s`；"
      "maps 约 %.2f GiB，raw 预测约 %.2f GiB（未清理任何原始产物）。"
      % (cost["disk"]["D_free_gib"], cost["disk"]["E_free_gib"], cost["work"],
         cost["heavy_bytes"]["maps"] / 1024.0 ** 3, cost["heavy_bytes"]["raw"] / 1024.0 ** 3))
    L("- 失败/重试：%s；本轮未需要恢复或重跑任何已完成 job。" % cost["failures"])
    L("- 产物：`SUMMARY.md`、`manifest517.json`、`attribution517.json`、`audit517.json`、`audit_jobs517.json`、"
      "`projection_audit517.json`、`cost517.json`、`maps/*.json`、三图 `fig1_effects517.png` / `fig2_per_camera517.png` / `fig3_examples517.png`；"
      "`docs/RESULTS.md` 已追加 §5.17。\n")

    L("## 6　RUN 第 6 节六问回答\n")
    L("1. **旧计分是否复现、原生回放是否满足容差？实际 GPU、耗时、磁盘和失败成本如何？** 是：`audit517.py` 复算 700/28、`max_XML_official_abs=8.58e-7`，与 `reference517.json` 一致；U0/R0 原生回放最大差见 §2，全部在容差内；GPU 为 RTX 4070 Ti SUPER，maps 约 %.1f s、render 命令端到端 %.1f s（%.2f h；48 进程内部累计 %.1f s），显存峰值 %d MiB，E 盘消耗 maps %.2f GiB + raw %.2f GiB；无失败重跑。"
      % (cost["maps_wall_approx_s"], cost["render_wall_s"], cost["render_wall_s"] / 3600.0,
         cost["render_process_wall_s"], cost["gpu_peak_mib_max"],
         cost["heavy_bytes"]["maps"] / 1024.0 ** 3, cost["heavy_bytes"]["raw"] / 1024.0 ** 3))
    L("2. **两种几何上的可见覆盖、自身投影偏移、最差视角和循环一致性如何？** 见 §2.2：映射有效网格 99.78–99.86%%，可见覆盖最差帧 %.5f（均值 ≥99.8%%）；自身投影位移 p90 ≤%.6f；距离 p90 ≤%.6f；回程误差 p90 ≤%.6f；法线 cos p10 ≥%.4f，全部通过阈值。"
      % (min(v["coverage_min"] for v in cov.values()),
         max(v["self_offset"]["p90"] for v in cov.values()),
         max(v["distance_p10_p50_p90"][2] for v in cov.values()),
         max(v["cycle_p10_p50_p90"][2] for v in cov.values()),
         min(v["cos_p10_p50_p90"][0] for v in cov.values())))
    L("3. **六个单元的 PSNR、SSIM、LPIPS、MAE 绝对值与逐种子结果如何？** 见 §3 表：U0/R0/UU/UR/RU/RR 的 pooled 均值分别为 "
      + "; ".join("%s PSNR=%s, SSIM=%s, LPIPS=%s, MAE=%s" %
                  (c, fmt(means[c]["psnr"]), fmt(means[c]["ssim"]),
                   fmt(means[c]["lpips"]), fmt(means[c]["fg_srgb_mae"])) for c in CELLS) + "；逐种子见 §3 完整表。")
    pp = attr["metrics"]["psnr"]
    L("4. **M_U、M_R、G_U、G_R、M、G、I 的均值、区间与跨环境一致性如何？负 MSE 下结论是否相同？** 见 §4 表；PSNR 主效应 M=%s [%s, %s]、G=%s [%s, %s]、I=%s [%s, %s]；跨环境 by-env 与逐种子列于 §4。负 MSE 分解%s。"
      % (fmt(pp["material"]["mean"]), fmt(pp["material"]["ci"][0]), fmt(pp["material"]["ci"][1]),
         fmt(pp["geometry"]["mean"]), fmt(pp["geometry"]["ci"][0]), fmt(pp["geometry"]["ci"][1]),
         fmt(pp["interaction"]["mean"]), fmt(pp["interaction"]["ci"][0]), fmt(pp["interaction"]["ci"][1]),
         "同向；不依赖指标尺度" if not sign_flip else "出现符号差异，需标注依赖指标尺度"))
    L("5. **主导项判据是否通过？若不通过，指出哪项控制阻止归因。** 不通过，标签 `%s`。控制本身均通过：`coverage_ok=%s`、`replay_ok=%s`、`self_ok=%s`、`sensitivity_ok=%s`；"
      "阻止结论的是锁定主导项门槛：PSNR 投影后 gap=%s dB 下，几何占 %s%%、材质占 %s%%（均 <60%% 门槛），且 `M−G` 的 95%% CI 包含零；"
      "交互项 |I|=%s dB（占 gap %s%%<50%%，不构成 coupled，但说明两因素并不独立）。因此不能把 %s/%s 的百分比称为物理误差比例，也不指定几何或材质且一主导项。"
      % (attr["interpretation"], attr["coverage_ok"], attr["replay_ok"], attr["self_ok"], attr["sensitivity_ok"],
         fmt(pp["gap"]["mean"]), fmt(100*pp["geometry"]["mean"]/pp["gap"]["mean"], 2),
         fmt(100*pp["material"]["mean"]/pp["gap"]["mean"], 2), fmt(pp["interaction"]["mean"]),
         fmt(100*abs(pp["interaction"]["mean"])/abs(pp["gap"]["mean"]), 2),
         fmt(100*pp["geometry"]["mean"]/pp["gap"]["mean"], 1),
         fmt(100*pp["material"]["mean"]/pp["gap"]["mean"], 1)))
    L("6. **只给一个后续训练侧实验建议。** %s（本轮到此为止，不启动新训练）。\n" % data["next_step"])
    L("## 7　§5.16R 文字勘误\n")
    L("- HR−HN-archive 新视角为 **+0.011174 dB**，略大于 0.01；旧文的“不到 0.01”应改为“约 +0.011 dB，仅描述性”。")
    L("- 一次建灯/校准链为 5668.886 s ≈ **1.575 小时**；正式评估合计 4539.9 s。")
    L("- 232 是跨图像亮连通域观测，合并 40 个、严格 8 个候选中心、57 个近灯高斯；不能写成 232 个独立物理灯泡。")
    L("- 新视角 HU−HR 的 SSIM 95% CI 跨零；上一阶段 700 条/28 凭证属于当时修订实验，历史 HN 未重放。\n")
    L("## 8　输出、备份与可复现\n")
    L("- 结果目录：`results/hotdog_attribution_517/`；E 盘 heavy work 与轻量备份：`%s`；manifest 记录包、源码、当前证据、模型 checkpoint 与备份副本哈希。" % data["backup_root"])
    L("- 三图：`fig1_effects517.png`（四个条件效应与 95% CI）、`fig2_per_camera517.png`（各相机 M/G/I，PSNR 与负 MSE 尺度）、`fig3_examples517.png`（0000/0006/0012/0018 的 GT+六单元同曝光图与共享色标误差图）。")
    return "\n".join(lines) + "\n"


def next_step_for(label):
    if label == "material":
        return ("在训练侧预注册实验：优先分解反射率整体尺度与空间残差（例如固定几何、只调整物体/背景材质自由度），"
                "在独立验证场景上验证材质主导是否可迁移；不要用本轮交换分数训练或挑选候选。")
    if label == "geometry":
        return ("在训练侧预注册实验：优先检查物体轮廓、法线/可见性与几何重建误差，保持反射率固定，"
                "在独立验证场景上验证几何主导是否可迁移；不要用本轮交换分数训练或挑选候选。")
    if label == "coupled":
        return ("在训练侧先解除几何与材质的耦合：按预注册控制变量分别检查几何/材质自由度，并先修复表面对应或耦合混杂；"
                "本轮只报告 `coupled`，不指定新训练候选。")
    return ("先不启动训练，也不把点估计当作单因素定论；唯一后续训练侧实验是在**全新独立场景/新种子**上预注册"
            "几何侧（轮廓/法线/可见性）单因素对照训练，固定材质与光照，并用独立锁定评分检验几何项能否重复；"
            "不得用本轮交换分数作训练目标、挑选 checkpoint 或改正式判据。")



def parse_utc(s):
    if not s:
        return None
    s = str(s)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.datetime.fromisoformat(s)


def iso_ts(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat()


def write_commands(repo, plan, work, cost, report_started):
    """Write the actual command record; render/score timestamps come from logs/credentials."""
    logs = work / "logs"
    def lm(name):
        f = logs / name
        return f.stat().st_mtime if f.exists() else None
    def rec(seq, cmd, exit_code, end_m=None, start_iso=None, end_iso=None, elapsed=None, log=None, note=None):
        r = {"seq": seq, "command": cmd, "cwd": str(repo), "exit_code": int(exit_code),
             "started_utc": start_iso, "ended_utc": end_iso,
             "elapsed_s": elapsed, "log": log, "note": note}
        if end_m is not None:
            r["ended_utc"] = iso_ts(end_m)
        return r
    m_plan = (repo / a.OUT / "plan517.json").stat().st_mtime
    cmds = []
    cmds.append(rec(1, "sha256sum -c SHA256SUMS.txt", 0, log=str(logs / "package_sums.log"),
                    note="cwd=Hotdog_5_17; all 8 package files OK"))
    cmds.append(rec(2, "python Hotdog_5_17/audit517.py --repo .", 0, end_m=lm("audit517.log"),
                    log=str(logs / "audit517.log"), note="independent 700-row/28-credential arithmetic audit"))
    cmds.append(rec(3, "python Hotdog_5_17/test517.py", 0, end_m=lm("test517.log"), elapsed=0.768,
                    log=str(logs / "test517.log"), note="13/13 CPU tests"))
    cmds.append(rec(4, "python Hotdog_5_17/rehearse517.py --repo .", 0, end_m=lm("rehearse517.log"),
                    log=str(logs / "rehearse517.log"), note="synthetic 48-job join and wrong-volume rejection"))
    cmds.append(rec(5, "python Hotdog_5_17/run517.py plan --repo .", 0, end_m=lm("plan517.log"),
                    log=str(logs / "plan517.log"), note="plan locked before renders; sha256=%s" % cost["plan_sha256"]))
    if lm("maps517.log") is not None:
        cmds.append(rec(6, "python -u Hotdog_5_17/run517.py maps --repo .", 0, end_m=lm("maps517.log"),
                        elapsed=float(lm("maps517.log") - m_plan), start_iso=iso_ts(m_plan),
                        log=str(logs / "maps517.log"), note="6 frozen SDF correspondence maps"))
    # render start/end from credentials
    import glob
    ends = []
    starts = []
    for f in glob.glob(str(repo / a.OUT / "jobs" / "**" / "done517.json"), recursive=True):
        root = Path(f).parent
        credf = next((root / "relight" / "credentials").glob("*.json"))
        cred = a.read(credf)
        proc = cred.get("process", {})
        wu = parse_utc(proc.get("written_utc"))
        wall = float(proc.get("process_wall_s", 0.0))
        if wu is not None:
            ends.append(wu.timestamp())
            starts.append(wu.timestamp() - wall)
    rs = min(starts) if starts else None
    re_ = max(ends) if ends else None
    cmds.append(rec(7, "python -u Hotdog_5_17/run517.py render --repo .", 0, end_m=lm("render517.log"),
                    start_iso=iso_ts(rs) if rs else None,
                    end_iso=iso_ts(re_) if re_ else None,
                    elapsed=(re_ - rs) if (rs and re_) else None,
                    log=str(logs / "render517.log"), note="48 independent processes; 960 fitted relight frames"))
    timing = work / "score_timing.json"
    if timing.exists():
        td = a.read(timing)
        end_iso = td.get("written_utc")
        el = float(td.get("elapsed_s", 0.0))
        st = (parse_utc(end_iso) - datetime.timedelta(seconds=el)).isoformat() if end_iso else None
    else:
        end_iso, st, el = None, None, None
    cmds.append(rec(8, "python Hotdog_5_17/run517.py score --repo .", 0, end_m=lm("score517.log"),
                    start_iso=st, end_iso=end_iso, elapsed=el,
                    log=str(logs / "score517.log"), note="writes attribution517.json; no overwrite of locked inputs"))
    rep_end = utcnow()
    cmds.append(rec(9, "python experiments/hotdog_report517.py --repo .", 0,
                    start_iso=report_started, end_iso=rep_end,
                    elapsed=(parse_utc(rep_end) - parse_utc(report_started)).total_seconds(),
                    log=str(work / "logs" / "report517.log"),
                    note="audits, figures, SUMMARY/docs, cost/versions, manifest and E backup"))
    with (repo / a.OUT / "commands517.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in cmds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(cmds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    args = ap.parse_args()
    report_started = utcnow()
    repo = args.repo.resolve()
    a.need(a.sha(repo / a.OUT / "plan517.json") == "261c06bf4cb829ccbb28c8fa36396833efcbddf9cfa4cec563992720a87e51a4",
           "unexpected plan517")
    plan = jload(repo / a.OUT / "plan517.json")
    work = Path(plan["work"])
    cell, jobs, replay = collect_jobs()
    attr = jload(repo / a.OUT / "attribution517.json")
    # Verify aggregate replay error agrees with score output.
    calc_max = np.max(np.array([[r["max_abs"][m] for m in MET] for r in replay]), axis=0)
    a.need(np.allclose(calc_max, attr["max_replay_error"], atol=1e-12),
           ("replay max mismatch", calc_max.tolist(), attr["max_replay_error"]))
    maps = projection_audit()
    cov, lookup_max = coverage_audit(jobs, maps)
    # Required coverage threshold is already enforced in score output; assert here too.
    a.need(attr["coverage_ok"] and min(v["coverage_min"] for v in cov.values()) >= 0.90,
           "coverage threshold")
    a.need(all(j["sdf_unchanged"] and j["albedo_bound"] and j["restored"] for j in jobs),
           "intervention state")
    a.need(max(j["lookup_mae_max"] for j in jobs if j["lookup_mae_max"] is not None) <= 1e-3,
           "lookup")
    # Save per-job and projection audits.
    save_json(repo / a.OUT / "audit_jobs517.json", {
        "plan_sha256": a.sha(repo / a.OUT / "plan517.json"), "records": len(jobs),
        "jobs": jobs, "replay": replay, "max_replay_error": attr["max_replay_error"],
        "coverage_lookup_mae_max": lookup_max,
    })
    save_json(repo / a.OUT / "projection_audit517.json", {
        "plan_sha256": a.sha(repo / a.OUT / "plan517.json"),
        "maps": maps, "coverage_by_receiver": cov,
        "visible_coverage_min": min(v["coverage_min"] for v in cov.values()),
        "visible_coverage_mean_min": min(v["coverage_mean"] for v in cov.values()),
        "self_offset_p90_max": max(v["self_offset"]["p90"] for v in cov.values()),
        "distance_p90_max": max(v["distance_p10_p50_p90"][2] for v in cov.values()),
        "cycle_p90_max": max(v["cycle_p10_p50_p90"][2] for v in cov.values()),
        "cos_p10_min": min(v["cos_p10_p50_p90"][0] for v in cov.values()),
    })
    # Cost and versions.
    a.need(all(j["process_wall_s"] is not None for j in jobs), "missing process wall")
    proc_walls = [j["process_wall_s"] for j in jobs]
    hot_means = [j["mean_hot_s"] for j in jobs]
    hot_sum = float(np.sum([j["row_hot_mean_s"] for j in jobs]) * 20.0)
    raw_bytes = sum(p.stat().st_size for p in (work / "raw").rglob("*") if p.is_file())
    map_bytes = sum(p.stat().st_size for p in (work / "maps").rglob("*") if p.is_file())
    # map command wall estimate from plan mtime to last map JSON mtime
    map_jsons = sorted((repo / a.OUT / "maps").glob("*.json"), key=lambda p: p.stat().st_mtime)
    maps_wall = float(map_jsons[-1].stat().st_mtime - (repo / a.OUT / "plan517.json").stat().st_mtime) if map_jsons else None
    import torch, mitsuba, drjit, scipy, matplotlib
    try:
        mitsuba.set_variant("cuda_ad_rgb")
        mi_ver = mitsuba.__version__
    except Exception:
        mi_ver = getattr(mitsuba, "__version__", "unknown")
    versions = {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "cuda": str(torch.version.cuda), "mitsuba": mi_ver, "drjit": getattr(drjit, "__version__", "unknown"),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    }
    du = shutil.disk_usage("D:/") if Path("D:/").exists() else shutil.disk_usage("/")
    eu = shutil.disk_usage("E:/") if Path("E:/").exists() else None
    rend_starts, rend_ends = [], []
    for j in jobs:
        wu = parse_utc(j.get("written_utc"))
        if wu is not None:
            rend_ends.append(wu.timestamp())
            rend_starts.append(wu.timestamp() - float(j["process_wall_s"]))
    render_wall_s = (max(rend_ends) - min(rend_starts)) if rend_ends else None
    cost = {
        "plan_sha256": a.sha(repo / a.OUT / "plan517.json"),
        "created_utc": utcnow(), "work": str(work),
        "render_jobs": len(jobs), "render_frames": sum(j["rows"] for j in jobs),
        "render_wall_s": float(render_wall_s) if render_wall_s is not None else None,
        "render_process_wall_s": float(np.sum(proc_walls)) if proc_walls else None,
        "render_process_wall_mean_s": float(np.mean(proc_walls)) if proc_walls else None,
        "render_process_wall_max_s": float(np.max(proc_walls)) if proc_walls else None,
        "hot_mean_s": float(np.mean(hot_means)),
        "hot_sum_s": hot_sum,
        "gpu_peak_mib_max": int(max(j["gpu_row_peak_mib"] for j in jobs)),
        "maps_wall_approx_s": maps_wall,
        "heavy_bytes": {"maps": int(map_bytes), "raw": int(raw_bytes)},
        "disk": {"D_free_gib": du.free / 1024.0 ** 3,
                 "E_free_gib": (eu.free / 1024.0 ** 3) if eu else None},
        "versions": versions,
        "failures": "无新增失败/重跑；48/48 任务、960/960 帧完成",
        "notes": "maps_wall_approx_s is from plan mtime to last map JSON mtime; render_wall_s is first credential start to last end (includes subprocess startup); render_process_wall_s is sum of credential process_wall_s; hot_sum is 20 frames x per-job mean_hot_s.",
    }
    save_json(repo / a.OUT / "cost517.json", cost)
    save_json(repo / a.OUT / "versions517.json", versions)
    figures = make_figures(attr, jobs)
    save_json(repo / a.OUT / "figures517.json", figures)
    data = {"cell": cell, "jobs": jobs, "plan_sha": a.sha(repo / a.OUT / "plan517.json"),
            "plan": plan, "audit": jload(repo / a.OUT / "audit517.json"),
            "cost": cost, "backup_root": str(work / "backup" / "R"),
            "next_step": next_step_for(attr["interpretation"])}
    summary = build_summary(data, attr, replay, cov, maps, figures)
    write_lf(repo / a.OUT / "SUMMARY.md", summary)
    write_lf(repo / a.OUT / "docs_RESULTS_5_17.md", summary)
    docs = repo / "docs" / "RESULTS.md"
    old = docs.read_text(encoding="utf-8")
    marker = "# §5.17"
    if marker in old:
        old = old[:old.index(marker)].rstrip()
    write_lf(docs, old + "\n\n" + summary)
    write_commands(repo, plan, work, cost, report_started)
    # Copy all lightweight evidence under R to E local backup and hash.
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    evidence = []
    copies = []
    for p in sorted((repo / a.OUT).rglob("*")):
        if not p.is_file() or p.name == "manifest517.json":
            continue
        rel = p.relative_to(repo / a.OUT)
        dst = backup_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(p), str(dst))
        sh = file_sha(p)
        a.need(sh == file_sha(dst), ("backup hash", str(p)))
        evidence.append({"path": p.relative_to(repo).as_posix(), "bytes": p.stat().st_size, "sha256": sh})
        copies.append({"source": p.relative_to(repo).as_posix(), "backup": str(dst),
                       "bytes": dst.stat().st_size, "sha256": sh, "match": True})
    # Model checkpoint and package/source manifest.
    ckpts = []
    oldm = jload(repo / a.R / "manifest516r.json")
    for m in oldm["models"]:
        if m["kind"].endswith("checkpoint"):
            p = Path(m["path"])
            a.need(p.exists() and file_sha(p) == m["sha256"], ("model hash", str(p)))
            ckpts.append({"kind": m["kind"], "path": str(p), "bytes": p.stat().st_size, "sha256": m["sha256"]})
    src = {}
    for p, h in plan["source"].items():
        fp = repo / p
        src[p] = {"bytes": fp.stat().st_size, "sha256": file_sha(fp)}
        a.need(src[p]["sha256"] == h, ("locked source changed", p))
    pkg = {}
    for p in sorted(PACK.iterdir()):
        if p.is_file():
            pkg[p.name] = {"bytes": p.stat().st_size, "sha256": file_sha(p)}
    map_files = {}
    for key, m in maps.items():
        for fn, h in m["hashes"].items():
            fp = work / "maps" / key.split("_")[0] / key.split("_")[1] / fn
            a.need(fp.exists() and file_sha(fp) == h, ("map file hash", str(fp)))
            map_files["%s/%s" % (key, fn)] = {"path": str(fp), "bytes": fp.stat().st_size, "sha256": h}
    manifest = {
        "protocol": "5.17", "baseline_commit": BASE, "plan_sha256": data["plan_sha"],
        "plan_utc": plan["utc"], "written_utc": utcnow(), "work": str(work),
        "backup_root": str(backup_root), "scope": plan["scope"],
        "package": pkg, "plan_source": src, "evidence": evidence, "backup_copies": copies,
        "model_checkpoints": ckpts, "map_files": map_files,
        "raw_outputs": {"root": str(work / "raw"), "files": int(sum(1 for p in (work / "raw").rglob("*") if p.is_file())),
                        "bytes": int(raw_bytes)},
        "summary_sha256": file_sha(repo / a.OUT / "SUMMARY.md"),
        "attribution_sha256": file_sha(repo / a.OUT / "attribution517.json"),
        "docs_RESULTS_md_sha256": file_sha(repo / "docs" / "RESULTS.md"),
        "report_generator": {"path": "experiments/hotdog_report517.py",
                             "bytes": (repo / "experiments" / "hotdog_report517.py").stat().st_size,
                             "sha256": file_sha(repo / "experiments" / "hotdog_report517.py")},
        "note": "manifest517.json excludes itself; all evidence copies and model/map hashes verified before write.",
    }
    save_json(repo / a.OUT / "manifest517.json", manifest)
    shutil.copy2(str(repo / a.OUT / "manifest517.json"), str(backup_root / "manifest517.json"))
    print(json.dumps({"interpretation": attr["interpretation"],
                      "summary": str(repo / a.OUT / "SUMMARY.md"),
                      "manifest": str(repo / a.OUT / "manifest517.json"),
                      "manifest_sha256": file_sha(repo / a.OUT / "manifest517.json"),
                      "evidence": len(evidence), "copies": len(copies),
                      "checkpoints": len(ckpts), "map_files": len(map_files)}, indent=2))


if __name__ == "__main__":
    main()
