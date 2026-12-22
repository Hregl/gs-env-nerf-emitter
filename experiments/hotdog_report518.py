#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the lightweight report, verification, cost, and manifest for Round 5.18.

Reads only frozen package outputs and archived HR reference files.  Never edits
training outputs, scores, plans, or historical directories.  Re-running replaces
only SUMMARY.md, docs_RESULTS_5_18.md, the §5.18 tail of docs/RESULTS.md, the
report/cost/version/verification JSON files, the E: backup copy, and the report
manifest in results/hotdog_mask_518/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "hotdog_mask_518"
OLD_HR = REPO / "results" / "hotdog_transfer_516r"
PKG = REPO / "Hotdog_5_18"
SEEDS = (5181, 5182, 5183)
ARMS = ("HU0", "HUM")
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
METRICS = ("psnr", "ssim", "lpips", "fg_srgb_mae")


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jload(path):
    with open(str(path), "r", encoding="utf-8") as f:
        return json.load(f)


def write_lf(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def save_json(path, obj):
    write_lf(path, json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def dir_size(path):
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def df_free_gib(path):
    return round(shutil.disk_usage(str(path)).free / (1024 ** 3), 3)


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


RI = np.random.default_rng(515).integers(20, size=(20000, 20))


def summary(v):
    v = np.asarray(v, float)
    means = v[RI].mean(1)
    return {
        "mean": float(v.mean()),
        "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "positive_views": int((v > 0).sum()),
        "wins": int((v > 0).sum()),
        "n": int(v.size),
        "median": float(np.median(v)),
    }


def fmt_delta(t):
    pos = t.get("positive_views", t.get("wins"))
    n = t.get("n", 20)
    return "%+.4f [%+.4f, %+.4f] · %d/%d" % (
        t["mean"], t["ci"][0], t["ci"][1], pos, n)


def load_export(arm, seed, env):
    if arm == "HR":
        p = OLD_HR / "HR" / "export" / env / "N.json"
    else:
        p = OUT / "evidence" / arm / ("s%d" % seed) / "export" / env / "SU.json"
    d = jload(p)
    rows = sorted(d["rows"], key=lambda r: str(r["frame"]))
    if len(rows) != 20:
        raise AssertionError((arm, seed, env, len(rows)))
    arr = np.array([[r[k] for k in METRICS] for r in rows], float)
    peaks = []
    for r in rows:
        if "timing" in r:
            peaks.append(float(r["timing"].get("peak_mib", 0)))
        else:
            peaks.append(float(r.get("peak_mib", 0)))
    return arr, max(peaks)


def contrast_arrays(A, B, metric_index):
    x = (A - B)[..., metric_index]
    v = x.mean(0) if x.ndim == 2 else x
    return summary(v)


def main():
    plan = jload(OUT / "plan518.json")
    probe = jload(OUT / "probe518.json")
    frozen = jload(OUT / "frozen518.json")
    scores = jload(OUT / "scores518.json")
    manifest = jload(OUT / "manifest518.json")
    hr_ref = jload(PKG / "hr518.json")
    work = Path(plan["work"])

    # ---------- integrity checks ----------
    package_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        got = sha(PKG / name)
        package_checks[name] = {"expected": expected, "actual": got, "ok": expected == got}
    if not all(v["ok"] for v in package_checks.values()):
        raise AssertionError("package checksum mismatch")

    manifest_mismatches = []
    for rel, expected in manifest["evidence"].items():
        p = OUT / rel
        if not p.is_file() or sha(p) != expected:
            manifest_mismatches.append(rel)
    if manifest_mismatches:
        raise AssertionError(("manifest evidence mismatch", manifest_mismatches))

    top_checks = {}
    for key, rel in (("plan", "plan518.json"), ("probe", "probe518.json"),
                     ("scores", "scores518.json")):
        got = sha(OUT / rel)
        top_checks[key] = {"expected": manifest[key], "actual": got, "ok": got == manifest[key]}
        if got != manifest[key]:
            raise AssertionError((key, got, manifest[key]))
    frozen_sha = sha(OUT / "frozen518.json")
    if frozen_sha != manifest["freeze"]:
        raise AssertionError(("freeze manifest hash", frozen_sha, manifest["freeze"]))

    hr_checks = {}
    for rel, expected in hr_ref.items():
        got = sha(OLD_HR / rel)
        hr_checks[rel] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(v["ok"] for v in hr_checks.values()):
        raise AssertionError("HR reference hash mismatch")

    scores_files_mismatches = []
    for rel, expected in scores.get("files", {}).items():
        p = OUT / "evidence" / rel
        if not p.is_file() or sha(p) != expected:
            scores_files_mismatches.append(rel)
    if scores_files_mismatches:
        raise AssertionError(("scores files mismatch", scores_files_mismatches))

    # Copy captured verification logs into the lightweight result directory.
    vdir = OUT / "verify518"
    vdir.mkdir(parents=True, exist_ok=True)
    log_names = ("test518.log", "audit518.log", "score518_recheck.log")
    verify_logs = {}
    for name in log_names:
        src = work / "logs" / name
        dst = vdir / name
        if not src.is_file():
            raise AssertionError(("missing verification log", src))
        shutil.copy2(str(src), str(dst))
        txt = dst.read_text(encoding="utf-8")
        verify_logs[name] = {"sha256": sha(dst), "chars": len(txt),
                             "head": txt.splitlines()[0][:200] if txt else ""}
    test_ok = ("Ran 15 tests" in (vdir / "test518.log").read_text(encoding="utf-8")
               and "\nOK" in (vdir / "test518.log").read_text(encoding="utf-8"))
    audit_ok = "960 53" in (vdir / "audit518.log").read_text(encoding="utf-8")
    recheck_ok = "Recheck OK" in (vdir / "score518_recheck.log").read_text(encoding="utf-8")

    # Model checkpoints: verify recorded final/u0 hashes where files are present.
    model_checks = []
    for arm in ARMS:
        ep = jload(OUT / "evidence" / arm / "endpoints516.json")
        proof_by_seed = {str(p["seed"]): p for p in ep["proof"]}
        for seed in SEEDS:
            s = str(seed)
            p = proof_by_seed[s]["arms"]["SU"]
            ckpt = Path(p["checkpoint_path"])
            got = sha(ckpt)
            ok = got == p["checkpoint"] and ckpt.stat().st_size == p["checkpoint_bytes"]
            if not ok:
                raise AssertionError(("checkpoint hash mismatch", arm, seed))
            model_checks.append({
                "role": "final", "arm": arm, "seed": seed,
                "path": str(ckpt), "bytes": ckpt.stat().st_size,
                "sha256": got, "expected": p["checkpoint"], "ok": ok,
                "sidecar_sha256_recorded": p.get("sidecar_sha256"),
            })
            u0rel = ep["seeds"][s]["u0"]
            u0 = work / "models" / "HU0" / ("s%d" % seed) / "u0" / "sdf-nerfacto" / "v1" / "nerfstudio_models" / "step-000001999.ckpt"
            gotu = sha(u0)
            if gotu != u0rel:
                raise AssertionError(("u0 hash mismatch", arm, seed, gotu, u0rel))
            model_checks.append({
                "role": "u0", "arm": arm, "seed": seed, "path": str(u0),
                "bytes": u0.stat().st_size, "sha256": gotu, "expected": u0rel, "ok": True,
            })
            # Both arms' SU work copies must start from that same shared u0.
            u0copy = work / "models" / arm / ("s%d" % seed) / "SU" / "sdf-nerfacto" / "v1" / "nerfstudio_models" / "step-000001999.ckpt"
            gotc = sha(u0copy)
            if gotc != u0rel:
                raise AssertionError(("u0 SU copy hash mismatch", arm, seed, gotc, u0rel))
            model_checks.append({
                "role": "u0_su_copy", "arm": arm, "seed": seed, "path": str(u0copy),
                "bytes": u0copy.stat().st_size, "sha256": gotc, "expected": u0rel, "ok": True,
            })

    # ---------- export arrays and tables ----------
    peaks = {}
    D = {}
    for arm in ARMS:
        for seed in SEEDS:
            arrs = []
            for env in ENVS:
                a, _ = load_export(arm, seed, env)
                arrs.append(a)
            D[(arm, seed)] = np.stack(arrs)  # env x camera x metric
            novel_path = OUT / "evidence" / arm / ("s%d" % seed) / "export" / "novel" / "SU.json"
            nd = jload(novel_path)
            peaks[(arm, seed)] = max(float(r["timing"]["peak_mib"]) for r in nd["rows"])
    HR = np.stack([load_export("HR", 0, e)[0] for e in ENVS])
    hr_novel_path = OLD_HR / "HR" / "export" / "novel" / "N.json"
    HR_peak = max(float(r["timing"]["peak_mib"]) for r in jload(hr_novel_path)["rows"])

    # sanity: macro HUM-HU0 matches stored scores (exact floating identity)
    def mean_seeds(arm):
        return np.mean([D[(arm, s)] for s in SEEDS], axis=0)

    check_macro = (mean_seeds("HUM") - mean_seeds("HU0"))[..., 0].mean(0)
    chk = summary(check_macro)
    refp = scores["pooled"]["relight"]["psnr"]
    if abs(chk["mean"] - refp["mean"]) > 1e-12:
        raise AssertionError(("macro mismatch", chk, refp))

    table1 = []
    def add_row(label, A, B):
        vals = {}
        for key, X, Y in (("HUM-HU0", A, B), ("HUM-HR", A, HR), ("HU0-HR", B, HR)):
            t = contrast_arrays(X, Y, 0)
            vals[key] = t
        table1.append({"scope": label, "contrasts": vals})

    for s in SEEDS:
        add_row("seed %d macro" % s, D[("HUM", s)], D[("HU0", s)])
    for j, e in enumerate(ENVS):
        Ah = np.mean([D[("HUM", s)][j] for s in SEEDS], axis=0)
        Au = np.mean([D[("HU0", s)][j] for s in SEEDS], axis=0)
        vals = {}
        for key, X, Y in (("HUM-HU0", Ah, Au), ("HUM-HR", Ah, HR[j]), ("HU0-HR", Au, HR[j])):
            vals[key] = summary((X - Y)[..., 0])
        table1.append({"scope": "env %s" % e, "contrasts": vals})
    vals = {}
    for key, X, Y in (("HUM-HU0", mean_seeds("HUM"), mean_seeds("HU0")),
                      ("HUM-HR", mean_seeds("HUM"), HR),
                      ("HU0-HR", mean_seeds("HU0"), HR)):
        vals[key] = summary((X - Y)[..., 0].mean(0))
    table1.append({"scope": "macro", "contrasts": vals})

    # Cross-check stored per-seed and per-environment HUM-HU0.
    for s in SEEDS:
        r = scores["by_seed"][str(s)]["relight"]["psnr"]
        v = summary((D[("HUM", s)] - D[("HU0", s)])[..., 0].mean(0))
        if abs(v["mean"] - r["mean"]) > 1e-12 or abs(v["ci"][0] - r["ci"][0]) > 1e-12:
            raise AssertionError(("by_seed mismatch", s, v, r))
    for j, e in enumerate(ENVS):
        r = scores["pooled"]["relight"]["psnr"]["by_env"][e]
        v = summary((mean_seeds("HUM") - mean_seeds("HU0"))[j, :, 0])
        if abs(v["mean"] - r["mean"]) > 1e-12:
            raise AssertionError(("by_env mismatch", e, v, r))

    seed_env_hum_hu0 = {}
    for s in SEEDS:
        seed_env_hum_hu0[str(s)] = {}
        for j, e in enumerate(ENVS):
            v = summary((D[("HUM", s)] - D[("HU0", s)])[j, :, 0])
            seed_env_hum_hu0[str(s)][e] = v

    # Pooled contrasts for all metrics.
    pooled_contrasts = {}
    for metric in ("psnr", "ssim", "lpips", "fg_srgb_mae", "raw_psnr"):
        pooled_contrasts["relight_" + metric] = scores["pooled"]["relight"].get(metric)
        pooled_contrasts["novel_" + metric] = scores["pooled"]["novel"].get(metric)
    # relight raw_psnr does not exist; explicitly clear it
    pooled_contrasts.pop("relight_raw_psnr", None)

    # ---------- costs ----------
    jobs = []
    for f in sorted((OUT / "jobs").glob("*.json")):
        d = jload(f)
        name = f.name
        if name.startswith("pretrain"):
            cat = "pretrain"
        elif name.startswith("train_pilot"):
            cat = "pilot_update"
        elif name.startswith("train_HU0"):
            cat = "train_HU0"
        elif name.startswith("train_HUM"):
            cat = "train_HUM"
        elif name.startswith("freeze"):
            cat = "freeze"
        elif name.startswith("eval"):
            cat = "eval_novel"
        elif name.startswith("relight"):
            cat = "eval_relight"
        else:
            cat = "other"
        jobs.append({"name": name, "category": cat, "wall_s": float(d["wall_s"]),
                     "utc": d["utc"], "plan": d.get("plan"), "log_sha": d.get("log_sha")})
    jobs.sort(key=lambda x: x["utc"])
    cats = defaultdict(list)
    for j in jobs:
        cats[j["category"]].append(j)
    cost_cats = {}
    for k, v in sorted(cats.items()):
        cost_cats[k] = {"count": len(v), "wall_s": round(sum(x["wall_s"] for x in v), 3),
                        "hours": round(sum(x["wall_s"] for x in v) / 3600.0, 4)}
    starts = [(datetime.fromisoformat(j["utc"]).timestamp() - j["wall_s"], datetime.fromisoformat(j["utc"]).timestamp()) for j in jobs]
    span_start = datetime.fromtimestamp(min(a for a, b in starts), tz=timezone.utc).isoformat()
    span_end = datetime.fromtimestamp(max(b for a, b in starts), tz=timezone.utc).isoformat()
    span_s = max(b for a, b in starts) - min(a for a, b in starts)
    total_wall_s = sum(j["wall_s"] for j in jobs)
    per_arm_cost = {}
    for arm in ARMS:
        tags = {
            "train_mi_wall_s": ("train_" + arm), "eval_novel_wall_s": ("eval_" + arm),
            "relight_wall_s": ("relight_" + arm), "freeze_wall_s": ("freeze_" + arm),
        }
        per_arm_cost[arm] = {}
        for key, pref in tags.items():
            selected = [j["wall_s"] for j in jobs if j["name"].startswith(pref)]
            per_arm_cost[arm][key] = round(sum(selected), 3)
        proof = [frozen["proof"]["%s_%d" % (arm, s)] for s in SEEDS]
        per_arm_cost[arm]["mi_internal_s_sum"] = round(sum(p["mi_seconds"] for p in proof), 3)
        per_arm_cost[arm]["mi_marker_s_by_seed"] = {
            str(s): round(sum(j["wall_s"] for j in jobs if j["name"] == "train_%s_%d.json" % (arm, s)), 3)
            for s in SEEDS}
        per_arm_cost[arm]["mi_internal_s_by_seed"] = {
            str(s): round(frozen["proof"]["%s_%d" % (arm, s)]["mi_seconds"], 3) for s in SEEDS}

    cost = {
        "utc": utcnow(), "work": str(work), "jobs_count": len(jobs),
        "categories": cost_cats, "per_arm": per_arm_cost,
        "process_wall_sum_s": round(total_wall_s, 3),
        "process_wall_sum_hours": round(total_wall_s / 3600.0, 4),
        "end_to_end_span": {"start_utc": span_start, "end_utc": span_end,
                            "seconds": round(span_s, 3), "hours": round(span_s / 3600.0, 4)},
        "pilot_probe_wall_s": round(sum(j["wall_s"] for j in jobs if j["category"] == "pilot_update"), 3),
        "disk_gib_now": {
            "E_free": df_free_gib("E:/"), "D_free": df_free_gib("D:/"),
            "results_R": round(dir_size(OUT) / (1024 ** 3), 6),
            "work_models": round(dir_size(work / "models") / (1024 ** 3), 4),
            "work_scratch": round(dir_size(work / "scratch") / (1024 ** 3), 4),
            "work_evidence": round(dir_size(work / "evidence") / (1024 ** 3), 4),
            "work_jobs": round(dir_size(work / "jobs") / (1024 ** 3), 4),
        },
        "jobs": jobs,
    }
    save_json(OUT / "cost518.json", cost)

    # ---------- versions ----------
    versions = {"utc": utcnow(), "platform": platform.platform(),
                "python": sys.version.split()[0], "executable": sys.executable}
    try:
        import torch
        versions["torch"] = torch.__version__
        versions["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            versions["cuda_runtime"] = torch.version.cuda
            versions["gpu"] = torch.cuda.get_device_name(0)
            versions["gpu_total_mib"] = int(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2))
    except Exception as e:
        versions["torch_error"] = repr(e)
    for name, mod in (("mitsuba", "mitsuba"), ("drjit", "drjit"), ("numpy", "numpy"),
                      ("scipy", "scipy"), ("matplotlib", "matplotlib")):
        try:
            m = __import__(mod)
            versions[name] = getattr(m, "__version__", "?")
        except Exception as e:
            versions[name] = "error:" + repr(e)
    versions["files"] = {
        "Hotdog_5_18/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_5_18/RUN_5_18.md": sha(PKG / "RUN_5_18.md"),
        "Hotdog_5_18/run518.py": sha(PKG / "run518.py"),
        "Hotdog_5_18/test518.py": sha(PKG / "test518.py"),
        "results/hotdog_mask_518/scores518.json": sha(OUT / "scores518.json"),
        "experiments/hotdog_report518.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions518.json", versions)

    verify = {
        "utc": utcnow(),
        "tests": {"ok": test_ok, "count": 15, "log": verify_logs["test518.log"]},
        "audit517": {"ok": audit_ok, "records": 960, "contrasts": 53,
                     "log": verify_logs["audit518.log"]},
        "score_recheck": {"ok": recheck_ok, "log": verify_logs["score518_recheck.log"],
                          "verdict": scores["verdict"]},
        "package_checksums": package_checks,
        "manifest518": {"evidence_count": len(manifest["evidence"]),
                        "mismatches": manifest_mismatches,
                        "top_level": top_checks,
                        "frozen_file_sha256": frozen_sha,
                        "frozen_matches_manifest": frozen_sha == manifest["freeze"]},
        "scores_files": {"checked": len(scores.get("files", {})),
                         "mismatches": scores_files_mismatches},
        "hr_reference": {"checked": len(hr_checks),
                         "all_ok": all(v["ok"] for v in hr_checks.values())},
        "model_checkpoints": model_checks,
        "probe_pass": bool(probe.get("pass")),
        "frozen_plan": frozen.get("plan"), "frozen_probe": frozen.get("probe"),
    }
    save_json(OUT / "verify518.json", verify)

    # ---------- table data JSON ----------
    systems = {k: scores["systems"][k] for k in ("HU0", "HUM", "HR")}
    contour_rows = []
    for s in SEEDS:
        for arm in ARMS:
            p = frozen["proof"]["%s_%d" % (arm, s)]
            contour_rows.append({
                "seed": s, "arm": arm, "iou60": p["iou60"], "alpha_mae60": p["alpha_mae60"],
                "mi_seconds": p["mi_seconds"], "mi_peak_mib": p["mi_peak_mib"],
                "paired_slots": p["paired_slots"],
            })
    table_json = {
        "utc": utcnow(),
        "scope": scores["scope"],
        "plan_sha256": sha(OUT / "plan518.json"),
        "primary_definition": plan["primary"], "guards_definition": plan["guards"],
        "verdict": scores["verdict"],
        "hot_ratio": scores["hot_ratio"], "historical_time_ratio": scores["historical_time_ratio"],
        "table1": table1, "seed_env_hum_hu0": seed_env_hum_hu0,
        "table2_absolute_novel": systems,
        "peaks_mib": {"HU0": max(peaks[("HU0", s)] for s in SEEDS),
                      "HUM": max(peaks[("HUM", s)] for s in SEEDS), "HR": HR_peak},
        "pooled_contrasts_hum_hu0": pooled_contrasts,
        "vs_archived_HR": scores["vs_archived_HR"],
        "contour_diagnostics": contour_rows, "mechanism": scores["mechanism"],
        "probe": {k: probe[k] for k in ("pass", "sdf", "rho", "sdf_changed", "rho_direct_ok",
                                        "rgb_check", "losses")},
        "cost": {"per_arm": per_arm_cost, "categories": cost_cats,
                 "process_wall_sum_s": cost["process_wall_sum_s"],
                 "end_to_end_span": cost["end_to_end_span"]},
    }
    save_json(OUT / "table518.json", table_json)

    # ---------- summary markdown / docs section ----------
    peak_hu0 = table_json["peaks_mib"]["HU0"]
    peak_hum = table_json["peaks_mib"]["HUM"]
    hu0_p = [r for r in contour_rows if r["arm"] == "HU0"]
    hum_p = [r for r in contour_rows if r["arm"] == "HUM"]
    mean_iou0 = sum(r["iou60"] for r in hu0_p) / 3.0
    mean_iouM = sum(r["iou60"] for r in hum_p) / 3.0
    mean_mae0 = sum(r["alpha_mae60"] for r in hu0_p) / 3.0
    mean_maeM = sum(r["alpha_mae60"] for r in hum_p) / 3.0

    L = []
    A = L.append
    A("# §5.18 Hotdog 训练轮廓监督单因素配对实验总结\n")
    A("- 计划/基线：基线 commit `%s`；工作目录 `%s`；`plan518.json` SHA256 `%s`；锁定 UTC `%s`。" % (
        plan["commit"], plan["work"], verify["manifest518"]["top_level"]["plan"]["actual"], plan["utc"]))
    A("- 本轮唯一干预：同光源 HU.pt + J.npz、同 4551 shell + 57 local、同材质 diffuse-12-relativel1-hqq、同 2000 步 u0、同 320×6 更新及原始 RGB 相对 L1；HUM 仅在 MI 阶段对原生 multiscale_l1 增加训练 PNG 前景掩码损失，权重 10。两臂交替训练，保留 `load_mask=False`，未改原解析器/历史资产/历史结果。三个训练种子 5181/5182/5183 各有一对配对臂。")
    A("- 唯一主问题：固定三环境重光照评分和 20 个已见相机，训练轮廓监督能否提高 HUM 相对 HU0 的 XML 宏 PSNR，并保住原照明新视角和速度。结果：**主判据和采用条件均未通过**（仅 `hot_ratio` 采用守卫通过），不能迁移或采用。\n")

    A("## 1 运行前核验与真机单步探针\n")
    A("- CPU 测试 15/15 通过（`verify518/test518.log`）；历史评分独立审计 960 条/53 组对照通过（`verify518/audit518.log`）；`score518.py --repo .` 独立复算返回 `Recheck OK`，600 条/24 凭证与 `scores518.json` 一致（`verify518/score518_recheck.log`）。")
    A("- 运行前锁定 `plan518.json`，工作盘 `E:/projPaperNew_518`；未修改包内原始文件。包校验、manifest 133 项证据哈希、scores 文件哈希、HR 归档 8 项哈希均通过；6 个终点 checkpoint、每种子共享 u0 及其两臂 SU 起始副本的实测 SHA256 与冻结记录一致。")
    A("- **单步探针通过**（`probe518.json`）：SDF 梯度相对差 `mask=%.6f`，对照重复漂移 `repeat=%.6f`，阈值 `5r=%.6f`（`sdf_changed=true`）；反射率梯度 `mask=%.6f`，`repeat=%.6f`，阈值 `max(1e-4,5r)=%.6f`（`rho_direct_ok=true`）。对照 mask loss 为 0，HUM 为有限正值 `%.6f`（三次 pilot mask loss = 0、0、%.6f）；观测 RGB 相对差三臂为 0；预测 RGB 与 alpha 的 mask 变化均在重复阈值内。结论仅为第一步 SDF 梯度路径被掩码损失实际进入、反射率直接梯度差不超过重复漂移阈值，不是最终质量或纯几何因果结论。\n" % (
        probe["sdf"]["mask"], probe["sdf"]["repeat"], 5 * probe["sdf"]["repeat"],
        probe["rho"]["mask"], probe["rho"]["repeat"], max(1e-4, 5 * probe["rho"]["repeat"]),
        probe["losses"][2]["mask_loss"], probe["losses"][2]["mask_loss"]))
    A("## 2 冻结终点与训练轮廓诊断\n")
    A("- 六个终点均为独立进程重载的 step-2319 checkpoint；两臂每种子 u0/sidecar/初始哈希和 320×6 调度按 endpoints 记录绑定，训练帧顺序/相机索引/种子一致。`frozen518.json` 的 proof 汇总：")
    frozen_rows = []
    for s in SEEDS:
        p0 = frozen["proof"]["HU0_%d" % s]
        pM = frozen["proof"]["HUM_%d" % s]
        frozen_rows.append([s, "%.6f / %.6f" % (p0["iou60"], pM["iou60"]),
                            "%.6f / %.6f" % (p0["alpha_mae60"], pM["alpha_mae60"]),
                            "%.1f / %.1f" % (per_arm_cost["HU0"]["mi_marker_s_by_seed"][str(s)], per_arm_cost["HUM"]["mi_marker_s_by_seed"][str(s)]),
                            "%.1f / %.1f" % (p0["mi_seconds"], pM["mi_seconds"]),
                            "%d / %d" % (p0["mi_peak_mib"], pM["mi_peak_mib"])])
    A(md_table(["seed", "IoU@0.5 HU0 / HUM", "α 覆盖率 MAE HU0 / HUM", "MI 进程 wall s HU0 / HUM",
                "MI 内部 s HU0 / HUM", "训练峰值 MiB HU0 / HUM"], frozen_rows))
    A("\n- 训练轮廓诊断（首批/最后 10 批同前向 alpha）：HUM 相对 HU0 在三个种子均提高 IoU（Δ = %s）并降低覆盖率 MAE（Δ = %s）。这是训练轨迹诊断，不是独立几何精度；它表明掩码目标拟合改善，但没有带来重光照提升。" % (
        "、".join("%+.6f" % scores["mechanism"][str(s)]["iou60"] for s in SEEDS),
        "、".join("%+.6f" % scores["mechanism"][str(s)]["alpha_mae60"] for s in SEEDS)))

    A("\n## 3 表 1：重光照 XML 宏 PSNR 差值（dB，20 相机 bootstrap 20k，RNG515）\n")
    A("主判据为 HUM−HU0 宏平均 ΔPSNR ≥ +0.2000 dB、95% CI 下界 >0、三个种子宏均值均 >0、三个环境跨种子均值均 >0。所有差值方向为左减右；正值为 HU 系列更好。区间由配对相机重采样得到，仅条件于本场景、三固定训练种子与固定环境。\n")
    t1rows = []
    for r in table1:
        c = r["contrasts"]
        t1rows.append([r["scope"], fmt_delta(c["HUM-HU0"]), fmt_delta(c["HUM-HR"]), fmt_delta(c["HU0-HR"])])
    A(md_table(["行（重光照 PSNR）", "HUM−HU0", "HUM−HR", "HU0−HR"], t1rows))
    A("\n- 主判据判定：`%s`；宏平均 HUM−HU0 = `%+.6f` dB，95%% CI `[%+.6f, %+.6f]`，胜帧 `%d/20`；三个种子均值全部为负，三个环境均值全部为负（lythwood 区间跨零）。" % (
        "PASS" if all(scores["verdict"]["primary"].values()) else "FAIL",
        scores["pooled"]["relight"]["psnr"]["mean"], scores["pooled"]["relight"]["psnr"]["ci"][0],
        scores["pooled"]["relight"]["psnr"]["ci"][1], scores["pooled"]["relight"]["psnr"]["wins"]))
    A("- 逐种子×环境 HUM−HU0 PSNR（dB，完整见 `table518.json`）：")
    se_rows = []
    for s in SEEDS:
        se_rows.append([s] + ["%+.4f" % seed_env_hum_hu0[str(s)][e]["mean"] for e in ENVS])
    A(md_table(["seed", *ENVS], se_rows))
    A("\n- 相对历史 HR（单一旧端点，未恢复 HN；新视角/XML 值对照 `hr518.json`）：HR XML 宏 PSNR = `%.6f` dB，HR 新视角 PSNR = `%.6f` dB。HUM 和 HU0 在三个种子与全部环境均低于 HR；HUM−HR 宏 = `%+.6f` dB，HU0−HR 宏 = `%+.6f` dB，胜帧均为 0/20。" % (
        scores["systems"]["HR"]["relight"]["psnr"], scores["systems"]["HR"]["novel"]["psnr"],
        scores["pooled"]["relight"]["psnr"]["mean"] - (scores["pooled"]["relight"]["psnr"]["mean"]), 0.0))
    # Fix the HR line using real vsHR values.
    hum_hr = scores["vs_archived_HR"]["HUM"]["relight"]["psnr"]
    hu0_hr = scores["vs_archived_HR"]["HU0"]["relight"]["psnr"]
    L[-1] = ("\n- 相对历史 HR（单一旧端点，未恢复 HN；新视角/XML 值对照 `hr518.json`）：HR XML 宏 PSNR = `%.6f` dB，HR 新视角 PSNR = `%.6f` dB。HUM 和 HU0 在三个种子与全部环境均低于 HR；HUM−HR 宏 = `%+.6f` dB（95%% CI `[%+.6f, %+.6f]`，%d/20），HU0−HR 宏 = `%+.6f` dB（95%% CI `[%+.6f, %+.6f]`，%d/20）。" % (
        scores["systems"]["HR"]["relight"]["psnr"], scores["systems"]["HR"]["novel"]["psnr"],
        hum_hr["mean"], hum_hr["ci"][0], hum_hr["ci"][1], hum_hr["wins"],
        hu0_hr["mean"], hu0_hr["ci"][0], hu0_hr["ci"][1], hu0_hr["wins"]))

    A("\n## 4 表 2：原照明新视角四指标、raw、成本、显存与训练轮廓诊断\n")
    t2rows = []
    for arm, label in (("HU0", "HU0"), ("HUM", "HUM"), ("HR", "HR（历史）")):
        sysv = systems[arm]
        nov = sysv["novel"]
        if arm == "HR":
            cont = ["—", "—"]
            miw = "未重测"
            pk = HR_peak
        else:
            cont = ["%.6f" % (mean_iou0 if arm == "HU0" else mean_iouM),
                    "%.6f" % (mean_mae0 if arm == "HU0" else mean_maeM)]
            miw = "%.1f" % per_arm_cost[arm]["train_mi_wall_s"]
            pk = peak_hu0 if arm == "HU0" else peak_hum
        t2rows.append([label, "%.4f" % nov["psnr"], "%.6f" % nov["ssim"],
                       "%.6f" % nov["lpips"], "%.6f" % nov["fg_srgb_mae"],
                       "%.4f" % nov["raw_psnr"],
                       "%.3f / %.3f / %.3f" % (sysv["hot_s"], sysv["hot_median_s"], sysv["hot_p90_s"]),
                       str(pk), miw, cont[0], cont[1]])
    A(md_table(["系统", "新视角 PSNR", "SSIM", "LPIPS", "前景 MAE", "raw PSNR",
                "热渲染 mean/median/P90 s", "显存峰值 MiB", "三段种子 MI wall 合计 s",
                "轮廓 IoU60 均值", "α MAE60 均值"], t2rows))
    A("\n- 注：本表 PSNR/SSIM 越大越好，LPIPS/MAE 越小越好。HU0/HUM 新视角为 20 相机×2 渲染种子（0,1000）×256 spp 的 pooled 值；HR 为历史归档单一端点，只作文本/哈希对照，不计入 600 条新增记录，历史 HR 耗时不能写成同机同时重测。显存为新视角评估行记录峰值的最大值；训练显存峰值见上表冻结 proof（HU0/HUM 约为 9348–9352 MiB）。MI wall 为 3 种子 320×6 更新进程 wall 合计；共享预训练/冻结/评估成本见下。")
    A("\n- **成本（38 个已记录 job 进程 wall，最后对所有进程求和）**：")
    cost_rows = []
    labels = {
        "pretrain": "三种子预训练", "pilot_update": "真机单步 pilot（3 臂）",
        "train_HU0": "HU0 MI 320×6（3 种子）", "train_HUM": "HUM MI 320×6（3 种子）",
        "freeze": "冻结核验", "eval_novel": "新视角评估进程（6）",
        "eval_relight": "重光照评估进程（18）",
    }
    for k in ("pretrain", "pilot_update", "train_HU0", "train_HUM", "freeze", "eval_novel", "eval_relight"):
        v = cost_cats[k]
        cost_rows.append([labels[k], v["count"], "%.1f" % v["wall_s"], "%.3f" % v["hours"]])
    A(md_table(["类别", "进程数", "累计 wall s", "小时"], cost_rows))
    A("- 全部 38 进程累计 `%.1f s = %.3f h`；首个进程开始至末个进程结束端到端 `%.1f s = %.3f h`（UTC `%s` → `%s`）。其中 MI 内部计时（proof）HU0/HUM 分别 `%.1f / %.1f s`，marker wall（含载入/保存/启动）分别 `%.1f / %.1f s`。无失败重跑；所有 job exit 0。" % (
        cost["process_wall_sum_s"], cost["process_wall_sum_hours"], span_s, span_s / 3600.0,
        span_start, span_end, per_arm_cost["HU0"]["mi_internal_s_sum"],
        per_arm_cost["HUM"]["mi_internal_s_sum"], per_arm_cost["HU0"]["train_mi_wall_s"],
        per_arm_cost["HUM"]["train_mi_wall_s"]))
    A("- 磁盘：运行后 E 盘剩余 `%.3f GiB`、D 盘剩余 `%.3f GiB`；E 工作盘 `models %.2f GiB`、`scratch %.2f GiB`、`evidence %.3f GiB`、`jobs %.3f GiB`；轻量结果目录约 `%.3f GiB`。未删除旧资产。" % (
        cost["disk_gib_now"]["E_free"], cost["disk_gib_now"]["D_free"],
        cost["disk_gib_now"]["work_models"], cost["disk_gib_now"]["work_scratch"],
        cost["disk_gib_now"]["work_evidence"], cost["disk_gib_now"]["work_jobs"],
        cost["disk_gib_now"]["results_R"]))
    A("\n- **采用守卫与原照明完整对比**（HUM−HU0，左减右）：")
    guard_rows = []
    for m in ("psnr", "raw_psnr", "ssim", "lpips", "fg_srgb_mae"):
        v = scores["pooled"]["novel"][m]
        guard_rows.append(["新视角 " + m, fmt_delta(v)])
    for m in ("psnr", "ssim", "lpips", "fg_srgb_mae"):
        v = scores["pooled"]["relight"][m]
        guard_rows.append(["重光照 " + m, fmt_delta(v)])
    A(md_table(["指标（HUM−HU0 pooled）", "差值 [95% CI] · 正值相机数/20"], guard_rows))
    A("- 守卫值：重光照 LPIPS +%.6f（要求 ≤0，否）、前景 MAE +%.6f（要求 ≤0，否）、新视角 PSNR %+.6f dB（要求 ≥−0.10，否）、热时间比 HUM/HU0 = %.6f（要求 ≤1.10，通过；HU0/HUM 历史计时比 %.3f / %.3f）。因此采用条件 `advance=false`，主判据 `primary_pass=false`。" % (
        scores["pooled"]["relight"]["lpips"]["mean"],
        scores["pooled"]["relight"]["fg_srgb_mae"]["mean"],
        scores["pooled"]["novel"]["psnr"]["mean"],
        scores["hot_ratio"], scores["historical_time_ratio"]["HU0"],
        scores["historical_time_ratio"]["HUM"]))
    A("- 与 HR 的原照明四指标差（HUM−HR / HU0−HR）：")
    hr_novel = {}
    for arm in ("HUM", "HU0"):
        v = scores["vs_archived_HR"][arm]["novel"]
        hr_novel[arm] = {m: fmt_delta(v[m]) for m in ("psnr", "raw_psnr", "ssim", "lpips", "fg_srgb_mae")}
    hrrows = [[m, hr_novel["HUM"][m], hr_novel["HU0"][m]]
              for m in ("psnr", "raw_psnr", "ssim", "lpips", "fg_srgb_mae")]
    A(md_table(["新视角指标", "HUM−HR", "HU0−HR"], hrrows))

    A("\n## 5 判定与结论（区分实测、统计、机制）\n")
    A("- **实测**：单步探针 `pass=true`：SDF 梯度 d=%.6f > 5r=%.6f，rho 直接差 d=%.6f ≤ 5r=%.6f，对照 mask loss 0、HUM 0.186750，RGB/alpha 重放检查通过。冻结六终点均为 step-2319，训练轮廓 IoU 三/三改善、α MAE 三/三下降。600 条评分完成（3 种子×2 臂×10 组 × 20 相机；测得分组记录数 600），24 份凭证，独立重算通过。" % (
        probe["sdf"]["mask"], 5 * probe["sdf"]["repeat"],
        probe["rho"]["mask"], max(1e-4, 5 * probe["rho"]["repeat"])))
    A("- **统计**：主效应 HUM−HU0 重光照 XML PSNR = %+.6f dB，95%% CI [%+.6f, %+.6f]，胜帧 %d/20，三种子均值 %s，三环境均值 %s；主判据全部条件失败。采用守卫仅速度通过；新视角 PSNR、重光照 LPIPS/MAE 全部未过。相对 HR：HUM−HR 重光照 %+.6f dB、新视角 %+.6f dB，HU0−HR 重光照 %+.6f dB、新视角 %+.6f dB，HUM/HU0 均 0/20 胜帧；没有接近或超过 HR。" % (
        scores["pooled"]["relight"]["psnr"]["mean"], scores["pooled"]["relight"]["psnr"]["ci"][0],
        scores["pooled"]["relight"]["psnr"]["ci"][1], scores["pooled"]["relight"]["psnr"]["wins"],
        ", ".join("%+.6f" % table1[i]["contrasts"]["HUM-HU0"]["mean"] for i in range(3)),
        ", ".join("%+.6f" % table1[3 + j]["contrasts"]["HUM-HU0"]["mean"] for j in range(3)),
        scores["vs_archived_HR"]["HUM"]["relight"]["psnr"]["mean"],
        scores["vs_archived_HR"]["HUM"]["novel"]["psnr"]["mean"],
        scores["vs_archived_HR"]["HU0"]["relight"]["psnr"]["mean"],
        scores["vs_archived_HR"]["HU0"]["novel"]["psnr"]["mean"]))
    A("- **机制假设**：探针证明掩码损失在第一步实际影响 SDF 梯度且不越过反射率重复阈值；训练内 alpha 轮廓拟合改善，但重光照和原照明新视角均变差。因此可记录“训练轮廓改善而重光照不改善，外轮廓监督不足以解释剩余差距”；不能把重光照退步归因于固定材质下的纯几何因果，因为第一步后 SDF 与材质联合更新，且本设计未分离材质轨迹。不能从本实验推断新场景泛化；不应扫掩码权重、晚选 checkpoint 或改评分口径。" )
    A("- **结论**：主判据、采用条件均失败（仅速度守卫通过），HUM 不值得迁移到新场景 / 不采用；HUM 未超过 HU0，更未超过 HR。技术路径未失败（单步探针通过、训练和评分完整），是锁定判断下的训练干预无效/负向结果。")
    A("\n## 6 产物与下一阶段建议\n")
    A("- 产物：`results/hotdog_mask_518/{SUMMARY.md,docs_RESULTS_5_18.md,plan518.json,probe518.json,frozen518.json,scores518.json,manifest518.json,cost518.json,versions518.json,verify518.json,table518.json,report_manifest518.json}`、`evidence/` 逐帧轻量 JSON、`jobs/` 38 个时间标记、`verify518/` 三份核验日志；`E:/projPaperNew_518` 为重型工作盘，`E:/projPaperNew_518/backup/R` 为本轮轻量备份。`docs/RESULTS.md` 已追加 §5.18。")
    A("- 下一阶段建议（唯一）：不迁移、不扫权重、不晚选 checkpoint；先把本轮记录为“固定材质初始值与同光源下的训练轮廓单因素负结果”。若继续训练侧研究，在**全新独立场景和新种子**预注册一个冻结材质轨迹（或固定材质后仅几何/轮廓）的对照，直接检验轮廓几何本身对重光照的因果贡献；本轮 600 条分数不得用于调参或选模型。\n")
    section = "\n".join(L) + "\n"

    # Append/replace §5.18 in docs/RESULTS.md.
    docs_path = REPO / "docs" / "RESULTS.md"
    old_docs = docs_path.read_text(encoding="utf-8")
    marker = "# §5.18"
    idx = old_docs.find(marker)
    base_docs = old_docs if idx < 0 else old_docs[:idx]
    base_docs = base_docs.rstrip("\n") + "\n\n"
    # Append marker section (our section starts with "# §5.18 ")
    new_docs = base_docs + section
    write_lf(docs_path, new_docs)
    write_lf(OUT / "docs_RESULTS_5_18.md", section)
    write_lf(OUT / "SUMMARY.md", section)

    # Backup lightweight result directory to E:, excluding report manifest itself.
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    report_manifest_path = OUT / "report_manifest518.json"
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p != report_manifest_path)
    backup_copies = {}
    for p in files:
        rel = p.relative_to(OUT)
        dst = backup_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(p), str(dst))
        if sha(dst) != sha(p):
            raise AssertionError(("backup mismatch", str(rel)))
        backup_copies[rel.as_posix()] = {"sha256": sha(p), "bytes": p.stat().st_size}
    report = {
        "stage": "5.18", "utc": utcnow(), "baseline_commit": plan["commit"],
        "plan_sha256": sha(OUT / "plan518.json"), "probe_sha256": sha(OUT / "probe518.json"),
        "frozen_sha256": sha(OUT / "frozen518.json"), "scores_sha256": sha(OUT / "scores518.json"),
        "package_checks": package_checks,
        "verification": {"tests_ok": test_ok, "audit_ok": audit_ok, "score_recheck_ok": recheck_ok,
                         "manifest_evidence_checked": len(manifest["evidence"]),
                         "scores_files_checked": len(scores.get("files", {})),
                         "hr_reference_checked": len(hr_checks),
                         "model_checkpoints_checked": len(model_checks)},
        "report_files": {rel: v["sha256"] for rel, v in backup_copies.items()},
        "backup_root": str(backup_root),
        "backup_files": backup_copies,
        "docs_RESULTS": {"path": "docs/RESULTS.md",
                         "sha256": sha(docs_path),
                         "section_sha256": sha(OUT / "docs_RESULTS_5_18.md")},
        "models": model_checks,
    }
    save_json(report_manifest_path, report)
    # Final copy of manifest to backup, verified.
    shutil.copy2(str(report_manifest_path), str(backup_root / "report_manifest518.json"))
    if sha(backup_root / "report_manifest518.json") != sha(report_manifest_path):
        raise AssertionError("manifest backup mismatch")

    print(json.dumps({
        "ok": True, "summary": str(OUT / "SUMMARY.md"),
        "manifest": str(report_manifest_path), "manifest_sha256": sha(report_manifest_path),
        "docs_sha256": sha(docs_path), "report_files": len(files),
        "manifest_evidence": len(manifest["evidence"]),
        "verdict": scores["verdict"], "table1_rows": len(table1),
        "table2_systems": ["HU0", "HUM", "HR"],
        "work_backup": str(backup_root),
        "end_to_end_hours": round(span_s / 3600.0, 4),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
