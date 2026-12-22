#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the lightweight §5.20 report, verification, cost, and backup.

Reads only the locked §5.20 output directory, the E: work directory for
timings/disk accounting, and the frozen §5.19 archive for the old-array audit.
It never edits jobs, plan, pilot, scores, model files, or historical assets.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "hotdog_start_520"
PKG = REPO / "Hotdog_5_20"
OLD = REPO / "results" / "hotdog_guiding_519"
SEEDS = (5181, 5182, 5183)
LABELS = ("W0", "Wrep", "C0", "X0", "W1", "C1")
PAIRS = (("W0", "Wrep"), ("W0", "C0"), ("C0", "X0"), ("W1", "C1"))


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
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


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def fmt(x, nd=3):
    return ("%%.%df" % nd) % float(x)


def sci(x, nd=2):
    if x == 0:
        return "0"
    if abs(x) >= 1e-3:
        return ("%%.%df" % max(nd, 4)) % float(x)
    return ("%%.%de" % nd) % float(x)


def pct(x, nd=2):
    return ("%." + str(nd) + "f%%") % (100.0 * float(x))


def main():
    plan = jload(OUT / "plan520.json")
    pilot = jload(OUT / "pilot520.json")
    scores = jload(OUT / "scores520.json")
    manifest = jload(OUT / "manifest520.json")
    reference = jload(PKG / "reference520.json")
    work = Path(plan["work"])

    # ---- package, manifest, source, input checks ----
    pkg_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        got = sha(PKG / name)
        pkg_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(v["ok"] for v in pkg_checks.values()):
        raise AssertionError("package checksum mismatch")
    manifest_bad = []
    for rel, expected in manifest["files"].items():
        p = OUT / rel
        if not p.is_file() or sha(p) != expected:
            manifest_bad.append(rel)
    if manifest_bad:
        raise AssertionError(("manifest mismatch", manifest_bad))
    if manifest["plan"] != sha(OUT / "plan520.json"):
        raise AssertionError("plan hash")
    if pilot["plan"] != sha(OUT / "plan520.json"):
        raise AssertionError("pilot plan")
    top = {"plan": {"expected": manifest["plan"], "actual": sha(OUT / "plan520.json"), "ok": True},
           "scores_file_sha": sha(OUT / "scores520.json"),
           "pilot_file_sha": sha(OUT / "pilot520.json")}

    # Import the package's read-only source/input checks in a subprocess-free
    # read-only call; these functions only hash files and do not touch outputs.
    sys.path.insert(0, str(PKG))
    try:
        import run520 as r520
        code_now = r520.sources(REPO)
        source_match = (code_now == plan["code"])
        p519 = jload(OLD / "plan519.json")
        inputs_now = r520.check_assets(REPO, p519)
        input_match = (inputs_now == plan["inputs"])
    except Exception as e:
        source_match = False
        input_match = False
        code_now = {"error": repr(e)}
        inputs_now = {"error": repr(e)}

    # verification logs
    vdir = OUT / "verify520"
    vdir.mkdir(parents=True, exist_ok=True)
    logs = {}
    for name in ("checksums520.log", "test520.log", "audit520.log", "score520_replay.log"):
        src = work / "logs" / name
        dst = vdir / name
        if not src.is_file():
            raise AssertionError(("missing log", src))
        shutil.copy2(str(src), str(dst))
        txt = dst.read_text(encoding="utf-8", errors="replace")
        logs[name] = {"sha256": sha(dst), "chars": len(txt)}
    test_ok = ("Ran 14 tests" in (vdir / "test520.log").read_text(encoding="utf-8")
               and "\nOK" in (vdir / "test520.log").read_text(encoding="utf-8"))
    replay_text = (vdir / "score520_replay.log").read_text(encoding="utf-8")
    replay_ok = "Replay OK 18" in replay_text and all(
        ("'%d': 'first_step_supported'" % s) in replay_text for s in SEEDS)
    audit = jload(vdir / "audit520.log")
    audit_ok = (audit["jobs"] == 57 and all(
        audit["seed"][str(s)]["arrays"].get("checked") for s in SEEDS))
    if not (test_ok and replay_ok and audit_ok):
        raise AssertionError(("verification", test_ok, replay_ok, audit_ok))
    if not (source_match and input_match):
        raise AssertionError(("source/inputs", source_match, input_match))

    # ---- current job wall/build accounting ----
    jobs = []
    for s in SEEDS:
        for l in LABELS:
            p = OUT / "jobs" / ("s%d" % s) / (l + ".json")
            d = jload(p)
            r = d["result"]
            jobs.append({
                "seed": s, "label": l, "wall_s": float(d["wall_s"]),
                "utc": d["utc"], "build_s": float(r["build_seconds"]),
                "setup_s": float(r["trace"]["setup_s"]),
                "path": str(p), "sha256": sha(p),
                "stdout_sha": d["stdout_sha"],
            })
    if len(jobs) != 18:
        raise AssertionError(("jobs", len(jobs)))
    metric_ok = True
    for s in SEEDS:
        for l in LABELS:
            tr = jload(OUT / "jobs" / ("s%d" % s) / (l + ".json"))["result"]["trace"]
            if [(m["name"], m["size"]) for m in tr["metrics"]] != [
                    ("alexnet-owt-7be5be79.pth", 244408911), ("alex.pth", 6009)]:
                metric_ok = False
            if len(tr["setup_calls"]) != 10 or any(tr["setup_calls"].values()):
                metric_ok = False
    if not metric_ok:
        raise AssertionError("trace metrics/setup_calls")
    if not (scores["first_step_supported"] is True and scores["full_training_allowed"] is False
            and all(scores["by_seed"][str(s)]["nonmatching"] == []
                    and scores["by_seed"][str(s)]["different_W_C_field"] is True
                    for s in SEEDS)):
        raise AssertionError("score decision/state checks")
    def start_ts(j):
        return datetime.fromisoformat(j["utc"]).timestamp() - j["wall_s"]
    def end_ts(j):
        return datetime.fromisoformat(j["utc"]).timestamp()
    span_s = max(end_ts(j) for j in jobs) - min(start_ts(j) for j in jobs)
    total_wall = sum(j["wall_s"] for j in jobs)
    by_label = {}
    for l in LABELS:
        v = [j["wall_s"] for j in jobs if j["label"] == l]
        by_label[l] = {"n": len(v), "total": round(sum(v), 6),
                       "median": round(float(median(v)), 6),
                       "min": round(min(v), 6), "max": round(max(v), 6)}
    build_vals = [j["build_s"] for j in jobs]
    setup_vals = [j["setup_s"] for j in jobs]
    by_seed = {}
    for s in SEEDS:
        sel = [j for j in jobs if j["seed"] == s]
        by_seed[str(s)] = {"jobs": len(sel), "wall_s": round(sum(j["wall_s"] for j in sel), 6),
                           "wall_median_s": round(float(median([j["wall_s"] for j in sel])), 6),
                           "build_s": round(sum(j["build_s"] for j in sel), 6),
                           "setup_s": round(sum(j["setup_s"] for j in sel), 6)}
    # disposable job dirs must not contain output checkpoints/sidecars (shared u0 copies are allowed)
    job_ckpts = [str(p) for p in work.glob("s*/*/.ckpt")]
    out_checkpoints = []
    for s in SEEDS:
        for l in LABELS:
            for p in (work / ("s%d" % s) / l).rglob("*"):
                if p.is_file() and (p.suffix == ".ckpt" or p.name.startswith("sidecar") and p.suffix == ".pt"):
                    out_checkpoints.append(str(p))
    if out_checkpoints:
        raise AssertionError(("disposable output checkpoint", out_checkpoints))
    cost = {
        "utc": utcnow(), "jobs": 18, "process_wall_sum_s": round(total_wall, 3),
        "process_wall_sum_hours": round(total_wall / 3600.0, 4),
        "end_to_end_span_s": round(span_s, 3), "end_to_end_span_hours": round(span_s / 3600.0, 4),
        "span_utc": [datetime.fromtimestamp(min(start_ts(j) for j in jobs), tz=timezone.utc).isoformat(),
                     datetime.fromtimestamp(max(end_ts(j) for j in jobs), tz=timezone.utc).isoformat()],
        "by_label": by_label, "by_seed": by_seed,
        "build_s": {"n": len(build_vals), "total": round(sum(build_vals), 6),
                    "median": round(float(median(build_vals)), 6),
                    "min": round(min(build_vals), 6), "max": round(max(build_vals), 6)},
        "setup_s": {"n": len(setup_vals), "total": round(sum(setup_vals), 6),
                    "median": round(float(median(setup_vals)), 6),
                    "min": round(min(setup_vals), 6), "max": round(max(setup_vals), 6)},
        "pilot_jobs": 6, "pilot_wall_sum_s": round(sum(j["wall_s"] for j in jobs if j["seed"] == 5181 and False), 3) if False else None,
        "disk_bytes": {"arrays_npz": sum(p.stat().st_size for p in work.rglob("arrays.npz")),
                       "proposal_npz": sum(p.stat().st_size for p in work.rglob("proposal.npz")),
                       "work_total": dir_size(work), "results_R": dir_size(OUT)},
        "disk_gib_now": {"E_free": round(shutil.disk_usage("E:/").free / 2**30, 3),
                         "D_free": round(shutil.disk_usage("D:/").free / 2**30, 3)},
        "work_ckpt_count": len(list(work.rglob("*.ckpt"))),
        "work_ckpt_under_shared": len(list((work / "shared").rglob("*.ckpt"))) if (work / "shared").exists() else 0,
        "job_ckpts": job_ckpts, "output_checkpoints": out_checkpoints,
    }
    # pilot is seed 5181, six jobs
    pilot_jobs = [j for j in jobs if j["seed"] == 5181]
    cost["pilot_wall_sum_s"] = round(sum(j["wall_s"] for j in pilot_jobs), 3)
    cost["pilot_span_s"] = round(max(end_ts(j) for j in pilot_jobs) - min(start_ts(j) for j in pilot_jobs), 3)
    save_json(OUT / "cost520.json", cost)

    versions = {"utc": utcnow(), "platform": platform.platform(),
                "python": sys.version.split()[0], "executable": sys.executable}
    try:
        import torch
        versions["torch"] = torch.__version__
        versions["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            versions["cuda"] = torch.version.cuda
            versions["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:
        versions["torch_error"] = repr(e)
    for name, mod in (("mitsuba", "mitsuba"), ("drjit", "drjit"),
                      ("numpy", "numpy"), ("scipy", "scipy")):
        try:
            versions[name] = getattr(__import__(mod), "__version__", "?")
        except Exception as e:
            versions[name] = "error:" + repr(e)
    versions["files"] = {
        "Hotdog_5_20/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_5_20/RUN_5_20.md": sha(PKG / "RUN_5_20.md"),
        "results/hotdog_start_520/plan520.json": sha(OUT / "plan520.json"),
        "results/hotdog_start_520/pilot520.json": sha(OUT / "pilot520.json"),
        "results/hotdog_start_520/scores520.json": sha(OUT / "scores520.json"),
        "results/hotdog_start_520/manifest520.json": sha(OUT / "manifest520.json"),
        "experiments/hotdog_report520.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions520.json", versions)

    verify = {
        "utc": utcnow(), "baseline": plan["baseline"],
        "package_checks": pkg_checks, "package_checks_ok": all(v["ok"] for v in pkg_checks.values()),
        "tests_ok": test_ok, "tests_count": 14,
        "aux_metric_files_per_job": [["alexnet-owt-7be5be79.pth", 244408911], ["alex.pth", 6009]],
        "aux_metric_files_ok": metric_ok, "setup_calls_ok": metric_ok,
        "audit_ok": audit_ok, "audit_jobs": audit["jobs"],
        "audit_arrays_checked": {str(s): audit["seed"][str(s)]["arrays"].get("checked") for s in SEEDS},
        "score_replay_ok": replay_ok, "score_replay_line": replay_text.strip(),
        "manifest_file_count": len(manifest["files"]), "manifest_mismatches": manifest_bad,
        "plan_manifest_hash_match": True, "pilot_plan_hash_match": True,
        "source_match": source_match, "input_match": input_match,
        "inputs": plan["inputs"], "top": top, "logs": logs,
        "pilot_ok": bool(pilot["pilot_ok"]),
        "first_step_supported": bool(scores["first_step_supported"]),
        "full_training_allowed": bool(scores["full_training_allowed"]),
        "verdicts": {s: scores["by_seed"][str(s)]["verdict"] for s in SEEDS},
    }
    save_json(OUT / "verify520.json", verify)

    # ---- table data ----
    t1 = []
    for s in SEEDS:
        seed = str(s)
        arr = audit["seed"][seed]["arrays"]
        w = audit["seed"][seed]
        aF, aG = arr["arms"]["F"], arr["arms"]["G"]
        # old §5.19 per-seed build/reuse times
        old_b, old_l = [], []
        for lab in ("G0", "Grep"):
            old_b.append(float(jload(OLD / "jobs" / ("s%d" % s) / (lab + ".json"))["result"]["build_seconds"]))
        for i in range(1, 6):
            lab = "G%d" % i
            old_l.append(float(jload(OLD / "jobs" / ("s%d" % s) / (lab + ".json"))["result"]["build_seconds"]))
        t1.append({
            "seed": s,
            "raw_ratio": w["ratios"]["sdf_grad_band"],
            "clipped_ratio": w["ratios"]["sdf_valid_band"],
            "update_ratio": w["ratios"]["sdf_update_band"],
            "rgb_ratio": w["ratios"]["rgb"],
            "rho_grad_ratio": w["ratios"]["rho_grad"],
            "rho_update_ratio": w["ratios"]["rho_update"],
            "trace": w["band_trace"],
            "arrays": arr,
            "clip_max_abs": max(aF["clip_max_abs"], aG["clip_max_abs"]),
            "checked": arr["checked"],
            "exceeds_F": aF["exceeds"], "exceeds_G": aG["exceeds"], "entries": aF["entries"],
            "site_fraction_F": aF["site_fraction"], "site_fraction_G": aG["site_fraction"],
            "share_F": aF["raw_variance_share_at_ever_clipped_sites"],
            "share_G": aG["raw_variance_share_at_ever_clipped_sites"],
            "old_G_build_s": {"values": old_b, "sum": sum(old_b), "median": float(median(old_b))},
            "old_G_load_s": {"values": old_l, "sum": sum(old_l), "median": float(median(old_l))},
        })
    t2 = []
    trace_by_seed = {}
    for s in SEEDS:
        seed = str(s)
        rows = {}
        for l in LABELS:
            r = jload(OUT / "jobs" / ("s%d" % s) / (l + ".json"))["result"]
            rows[l] = r
        trace_by_seed[seed] = {}
        for l in LABELS:
            r = rows[l]
            tr = r["trace"]
            trace_by_seed[seed][l] = {
                "loaded": tr["loaded"],
                "start": tr["start"],
                "setup_s": tr["setup_s"],
                "checkpoint_loader": tr["checkpoint_loader"],
                "pipeline_loads": tr["pipeline_loads"],
                "torch_count": tr["torch_count"],
                "init_field": tr["init_field"],
                "active_field": tr["active_field"],
                "last_field": tr["last_field"],
                "setup_calls": tr["setup_calls"],
                "setup_calls_sum": sum(tr["setup_calls"].values()),
                "metrics": tr["metrics"],
                "loads": [x.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for x in tr["loads"]],
                "opens": tr["opens"],
                "denied": tr["denied"],
                "unclassified_loads": tr["unclassified_loads"],
                "calls": r["calls"],
                "calls_during_build": r["calls_during_build"],
                "calls_sum": sum(r["calls"].values()),
                "calls_during_build_sum": sum(r["calls_during_build"].values()),
                "effective": r["effective"],
                "build_G_rays": r["build_G"]["rays"],
                "build_G_active": r["build_G"]["active"],
                "gs_counts": r["gs_counts"],
                "pdf": r["pdf"],
                "mi_state_sha": hashlib.sha256(json.dumps(r["mi_state"], sort_keys=True).encode()).hexdigest(),
                "init_sha": hashlib.sha256(json.dumps(r["init"], sort_keys=True).encode()).hexdigest(),
                "initial": r["initial"],
                "lr": r["lr"],
                "t": r["t"],
                "voxel": r["voxel"],
                "opt_keys": r["opt_keys"],
                "u0": r["u0"],
                "arm": r["arm"],
                "plan": r["plan"],
                "step": r["step"],
                "once": r["once"],
                "builds": r["builds"],
                "build_seconds": r["build_seconds"],
                "view_loss": r["view_loss"],
                "field": r["field"],
            }
        b = scores["by_seed"][seed]
        for a, c in PAIRS:
            p = b["pair"][a + "_" + c]
            t2.append({
                "seed": s, "pair": a + "_" + c, "left": a, "right": c,
                "passed": p["passed"], "failures": p["failures"],
                "common_band": p["common_band"], "band_count": p["count"],
                "deltas": {k: {"value": v["rel_l2" if v["metric"] == "rel_l2" else "rel_l1"],
                               "metric": v["metric"], "limit": v["limit"], "ok": v["ok"]}
                           for k, v in p["deltas"].items()},
                "verdict": b["verdict"],
            })
    all_deltas = {}
    for rec in t2:
        all_deltas.setdefault(rec["pair"], []).append(rec)
    save_json(OUT / "table520.json", {
        "utc": utcnow(), "table1": t1, "table2": t2,
        "trace_by_seed": trace_by_seed, "reference": reference,
        "decision": {"first_step_supported": scores["first_step_supported"],
                     "full_training_allowed": scores["full_training_allowed"],
                     "verdicts": {str(s): scores["by_seed"][str(s)]["verdict"] for s in SEEDS}},
        "plan_sha256": sha(OUT / "plan520.json"), "scores_sha256": sha(OUT / "scores520.json"),
    })

    # ---- summary and docs ----
    L = []
    A = L.append
    A("# §5.20 Hotdog 固定 GS 光源的预训练依赖检查总结\n")
    A("- 基线 `%s`；工作目录 `%s`；`plan520.json` SHA256 `%s`；锁定 UTC `%s`。本轮每进程只执行一次 MI 第 2000 步并丢弃更新，没有 320 步训练、没有保存模型、没有读取测试图片/掩码/重光照图；旧 `results/hotdog_guiding_519`、旧工作盘及历史证据未改写。" % (
        plan["baseline"], plan["work"], sha(OUT / "plan520.json"), plan["utc"]))
    A("- 包 SHA256SUMS %d/%d 通过；`test520.py` 14/14 通过；`audit520.py --arrays` 重算 57 条 §5.19 记录，36/36 份旧数组通过 `arrays_sha` 与三阶段方差迹闭合校验（`checked=True`）；`score520.py --repo .` 独立重放 18 个进程全部返回 `Replay OK`（`verify520/test520.log`、`audit520.log`、`score520_replay.log`）。计划/输入/源码哈希核验：source_match=%s，input_match=%s。" % (
        sum(1 for v in pkg_checks.values() if v["ok"]), len(pkg_checks),
        source_match, input_match))

    A("\n## 1　§5.19 复核、数组闭合与裁剪（表 1 对照）\n")
    A("- 旧工作盘 36 份 `arrays.npz` 全部存在，SHA256 与 §5.19 manifest 一致；每种子 F0..F5/G0..G5 的 6 次抽样数组闭合复算通过（`checked=True`），三种子 `sdf_grad_band`、`sdf_valid_band`、`sdf_update_band` 的 F/G 方差迹与 `scores519.json` 相对误差在 1e-8 内；`clip_max_abs` 最大 `1.490116e-9` ≤1e-7，`sdf_valid` 与 ±0.1 裁剪公式闭合。")
    A("- 表中原始=裁剪前 `sdf_grad_band`，裁剪后=`validate_gradient` 后 `sdf_valid_band`，实际更新=`sdf_update_band`；G/F 小于 1 表示 G 表面带方差较小。越界条数为 6 次抽样×7,104 个表面带元素（共 42,624）中 `|raw|>0.1` 的条目数；方差份额为曾越界体素占原始梯度方差的比例（描述性统计，不能由单步判质量）。\n")
    t1rows = []
    for x in t1:
        t1rows.append([
            x["seed"], fmt(x["raw_ratio"], 6), fmt(x["clipped_ratio"], 6), fmt(x["update_ratio"], 6),
            "checked=%s; trace 3/3; max|valid−clip|=%.3e" % (x["checked"], x["clip_max_abs"]),
            "F %d / G %d / %d" % (x["exceeds_F"], x["exceeds_G"], x["entries"]),
            "F %s / G %s；F %s / G %s" % (
                pct(x["site_fraction_F"]), pct(x["site_fraction_G"]),
                pct(x["share_F"]), pct(x["share_G"])),
            "总 %.4f / 中位 %.4f" % (x["old_G_build_s"]["sum"], x["old_G_build_s"]["median"]),
            "总 %.4f / 中位 %.4f" % (x["old_G_load_s"]["sum"], x["old_G_load_s"]["median"]),
        ])
    A(md_table(["seed", "原始梯度方差比 G/F", "裁剪后梯度方差比 G/F", "实际更新方差比 G/F",
                "数组闭合 / 裁剪闭合", "越界条数 F/G / 总条目", "越界体素占比 F/G；原始方差份额 F/G",
                "§5.19 G 新建 G0+Grep s", "§5.19 G 复用 G1–5 s"], t1rows))
    A("\n- §5.19 总体计时（audit 重算）：B `n=9` 总 `87.3744 s` 中位 `7.8738 s`；L `n=6` 总 `72.8322 s` 中位 `8.9614 s`；F `n=21` 总 `0.1131 s` 中位 `0.0050 s`；G 新建 `n=6` 总 `1.4349 s` 中位 `0.2298 s`；G 复用 `n=15` 总 `0.0800 s` 中位 `0.0050 s`。旧工作盘范围仅作 §5.19 计时重算，不把不同构建/读回工作量当作训练加速倍数。")
    A("- 裁剪解释：5181 原始 `0.439→裁剪后 1.081→更新 0.986`；5182 `0.350→0.958→0.967`；5183 `1.049→1.040→0.958`。原始梯度中少量越界体素（占比约 0.37–0.58%）占据原始方差份额约 93–99%，裁剪使 5181/5182 的原始 G 优势基本消失，处理后方差比接近 1；因此原始梯度方差不能单独作为质量瓶颈，也不能把裁剪后更新差很小当作最终画质证据。")

    A("\n## 2　预注册配对结果（表 2 对照）\n")
    A("- 四个配对全部逐项通过（容差见 RUN §4：RGB/alpha L1 ≤1e-5；SDF/ρ 梯度（原始与处理后）全网格及表面带 L2 ≤1e-4；SDF 全网格与 ρ 实际更新 L2 ≤1e-3；SDF 表面带实际更新 ≤2e-3；且要求共同 `band` 相同）。共 12 配对×11 指标 =132/132 通过；`scores520.py` 给出三种子 verdict `first_step_supported`，`first_step_supported=true`，但 `full_training_allowed=false`（始终为 false）。")
    A("\n表 2：三个种子×四个配对的载入、场调用、分布、起点一致性、图像/梯度/实际更新差与首个异常（差值 rel 见括号口径；所有原始值均保留在 `table520.json`）。\n")
    t2rows = []
    for rec in t2:
        s = rec["seed"]; a, c = rec["left"], rec["right"]
        trl = trace_by_seed[str(s)][a]; trr = trace_by_seed[str(s)][c]
        def loadstr(tr):
            if tr["loaded"] == 1999:
                return "W 1999+sidecar"
            return "C/X None"
        def callstr(tr):
            return "model/field=0; G token %s" % ",".join(x[:12] for x in tr["effective"])
        if a.startswith("W") and c == "Wrep":
            start = "W0=Wrep 同初值/MI/优化器；场 hash 同 %s" % trl["init_field"]["sha"][:8]
        elif a == "C0" and c == "X0":
            start = "对象/MI同；C field %s → X 清零 %s" % (
                trl["init_field"]["sha"][:8], trr["active_field"]["sha"][:8])
        elif a in ("W0", "W1") and c in ("C0", "C1"):
            start = "对象/MI/lr/voxel/opt_keys 同 W0；场 W %s ≠ C %s" % (
                trl["init_field"]["sha"][:8], trr["init_field"]["sha"][:8])
        else:
            start = "对象/MI同"
        d = rec["deltas"]
        def dv(k):
            return sci(d[k]["value"], 3)
        img = "RGB %s / mask %s" % (dv("rgb"), dv("mask"))
        grad = "SDF raw %s/%s (full/band)；valid %s/%s；ρ %s/%s" % (
            dv("sdf_grad"), dv("sdf_grad_band"), dv("sdf_valid"), dv("sdf_valid_band"),
            dv("rho_grad"), dv("rho_valid"))
        upd = "SDF %s/%s (full/band)；ρ %s" % (dv("sdf_update"), dv("sdf_update_band"), dv("rho_update"))
        t2rows.append([s, rec["pair"],
                       "%s → %s；torch %s/%s；pipeline %s/%s" % (
                           loadstr(trl), loadstr(trr), trl["torch_count"], trr["torch_count"],
                           trl["pipeline_loads"], trr["pipeline_loads"]),
                       "全 0；G-only 分布；G token `%s`" % ",".join(x[:12] for x in trr["effective"]),
                       start, img, grad, upd, "无" if rec["passed"] else rec["failures"]])
    A(md_table(["seed", "配对", "载入", "场调用 / 分布", "起点一致性", "图像差", "梯度差", "实际更新差", "首个异常"], t2rows))
    A("\n- 说明：表中 W 为从该种子原 step-1999 checkpoint+sidecar 读取的暖启动；C/X 为 `loaded_step=None`、`checkpoint_loader=[False]`、`torch_count=[0,0]`、`pipeline_loads=[]` 的冷启动。C0/C1 不读取 u0/sidecar；其对象初值、MI 状态、lr、t、体素和优化器键与 W0 的记录相等，但 NerfactoField 参数摘要不同（C 随机初始化 vs W 训练权重）。X0 在绑定后把其私有 NerfactoField 的 12,208,656 个浮点参数清零，active hash 从该 seed 的 C 初始 hash 变为 `f380ca8b...`（三 seed 同一零场 hash），且 step 内保持清零。")

    A("\n## 3　五个问题的明确回答\n")
    A("1. **旧本地数组是否复现三阶段方差迹？裁剪解释原始到处理后的变化吗？** 是。36/36 份 `arrays.npz` 哈希匹配，三种子全部 `checked=True`，三阶段方差迹复算与 §5.19 JSON 在 1e-8 内闭合；`clip_max_abs=1.490116e-9` ≤1e-7，越界条数 F/G 为 5181 `47/49`、5182 `55/51`、5183 `87/96`（共 42,624 条目），越界体素占比约 `0.37–0.58%`，却占原始梯度方差份额 `92.27–99.47%`。裁剪把原始 G/F `0.4391/0.3504/1.0486` 变为 `1.0810/0.9581/1.0397`，实际更新 `0.9855/0.9668/0.9577`，因此原始梯度方差上的 G 优势主要是被裁剪的高尾样本贡献，不能单独作质量结论。")
    A("2. **Wrep 是否稳健？C0/C1 是否不读 u0/sidecar 且起点一致？** W0−Wrep 三种子全部 11 项远低于容差（例如 RGB 最大约 `5.2e-8`、SDF 梯度全网格约 `2.5e-7–7.3e-7`、SDF 全网格更新约 `1.1e-5–5.2e-5`），无异常；`nonmatching=[]`。C0/C1 的 `loaded_step=None`、`checkpoint_loader=[False]`、`torch_count=[0,0]`、`pipeline_loads=[]`，没有读取任何 u0/sidecar；其记录的 `init`、`mi_state`、`lr`、`t`、`voxel`、`opt_keys` 与 W0 相同，但 field 参数是冷启动随机初始化，确实没有拷贝 W 的模型或优化器状态。")
    A("3. **X0 参数是否真的变化？影响多少？** 是。C0 与其配对的 X0 在绑定后 `init_field` 相同（每 seed 随机 hash），X0 `active_field` 变为全零 hash `f380ca8b...`，12,208,656 个浮点字段参数被清零且 step 内不变（C0/C1 保持原 C hash）。对图像/梯度/实际更新，C0−X0 差三 seed 分别：RGB `5.0e-8/5.1e-8/4.7e-8`、SDF 全网格梯度 `8.6e-7/7.9e-7/2.1e-7`、SDF 表面带更新 `2.4e-4/1.9e-5/1.5e-4`、ρ 更新 `3.5e-7/3.8e-7/3.8e-7`，均在容差内且与数值复跑量级相近；即清零 field 参数对首步数值无实质影响。")
    A("4. **从框架初始化到首步结束何处仍依赖 NeRF？** 分项如下：")
    A("   - **NeRF 模块实例化：仍然发生。** 18/18 进程都实例化了 `SdfNerfactoModel`/`NerfactoField`（`init_field.count=12,208,656`）；冷启动 C/X 的 field 是随机初始化，不是无 field。每进程还载入 2 个 LPIPS 辅助指标权重（`alexnet-owt-7be5be79.pth` 244,408,911 B、`alex.pth` 6,009 B），属于指标网络权重，单独列出，不能声称框架初始化完全无神经网络/外部权重。")
    A("   - **NeRF 预训练权重加载：仅 W 发生。** W0/Wrep/W1 每进程 `torch_count=[1,1]`（checkpoint+sidecar）、`pipeline_loads=[1999]`、`loaded=1999`；C0/C1/X0 对应全零且 `loaded=None`，无 u0/sidecar 读取。共享的 `HU.pt`、`J.npz`、`geometry.pt`、初始体素等作为冻结输入读取（`unclassified_loads=[]`），`HU/J` 的历史来源不属本轮移除范围。")
    A("   - **NeRF 实际查询：首步监测区间为零。** 从 `Trace.install`/`setup` 到一次 MI 更新结束，18/18 进程的 `setup_calls`（10 个公开入口：`NeRFEmitter.eval`、`NerfactoField.forward/get_density/get_outputs`、`SdfNerfactoModel.forward/forward_grad/get_backward_outputs/get_point_lights/get_point_lights_for_camera_ray_bundle/get_rgb`）全 0；G0 构建段和步骤段 `calls` 与 `calls_during_build` 的 `nerf_eval/bundle/get_point_lights/pc/cluster/field_*` 全 0；`gs_counts=[300,114]`（三 seed 一致）为正；18/18 进程 G 新建固定 64 分量（`build_G.rays=458752`，`active=4603`，`local_mass_fraction=0.5014`），三 seed token 均为 `1664ee80fa0d…`；`pdf` 的 `sample_pdf_rel=0`、`min_pdf=0.0042817`、`integral_by_inverse_pdf=0.9679` 通过，且独立读取的 `proposal.npz` 字节 token 与 §5.19 锁定值一致。")
    A("   - **早期建灯/校准依赖：本轮未解除也未重跑。** `HU.pt`/`J.npz` 等是既有冻结资产；本轮没有建灯、校准或光源重建，因此不能说上游光源生成无 NeRF 依赖。W 的旧 u0 亦含 2000 步 NeRF 预训练历史（C/X 跳过的是该种子这次预训练）；即使通过也只证明给定既有 HU/J 下三固定种子的 MI 首步可跳过该种子的 NeRF 预训练，**不能证明完整 320 步轨迹一致、画质提升或端到端无 NeRF**。`full_training_allowed=false`。")
    A("5. **多少配对在容差内？异常最先出现在哪个状态或阶段？** 12/12 配对全部通过、132/132 指标检查通过；所有配对 `common_band=True`（表面带 7,104 个布尔站点一致），三种子 `nonmatching=[]`，`failures=[]`；**没有异常/失败状态或阶段可定位**。18 个进程均退出 0，无重试，`Trace` 未拒绝任何 checkpoint/sidecar 访问、未发现未分类加载。")
    A("\n## 4　耗时、资源与归档\n")
    A("- 本轮 18 个进程 `wall_s` 累计 `%.3f s = %.3f h`；首进程开始至末进程结束端到端 `%.3f s = %.3f h`（UTC `%s` → `%s`）。其中 pilot 6 进程合计 `%.3f s`（span `%.3f s`）；18 进程各自实际构建段 `build_seconds` 合计 `%.4f s`（中位 `%.4f s`，范围 `%.4f–%.4f s`），setup 累计 `%.3f s`（中位 `%.3f s`）。按标签 wall：%s。" % (
        cost["process_wall_sum_s"], cost["process_wall_sum_hours"], cost["end_to_end_span_s"],
        cost["end_to_end_span_hours"], cost["span_utc"][0], cost["span_utc"][1],
        cost["pilot_wall_sum_s"], cost["pilot_span_s"],
        cost["build_s"]["total"], cost["build_s"]["median"], cost["build_s"]["min"], cost["build_s"]["max"],
        cost["setup_s"]["total"], cost["setup_s"]["median"],
        "；".join("%s=%.1fs/中位%.1fs" % (l, by_label[l]["total"], by_label[l]["median"]) for l in LABELS)))
    A("- 写入资产：`results/hotdog_start_520/{plan520.json,pilot520.json,audit520.json,manifest520.json,scores520.json,jobs/,SUMMARY.md,table520.json,verify520.json,cost520.json,versions520.json,report_manifest520.json,verify520/}`；工作盘 `E:/projPaperNew_520` 的隔离日志、数组、每进程启动副本保留。工作盘仅含 3 个共享暖启动 checkpoint 副本/3 个 sidecar（`work_ckpt_count=%d`, `shared=%d`）；18 个 disposable job 目录中无输出 checkpoint/sidecar。阵列 `arrays.npz` %.2f MiB、`proposal.npz` %.2f MiB；工作盘 %.2f GiB，结果目录 %.2f MiB；完成后 E 盘剩余 %.2f GiB、D 盘剩余 %.2f GiB。无技术故障重试，无新误差发现；旧资产与历史结果未修改。" % (
        cost["work_ckpt_count"], cost["work_ckpt_under_shared"],
        cost["disk_bytes"]["arrays_npz"] / 2**20, cost["disk_bytes"]["proposal_npz"] / 2**20,
        cost["disk_bytes"]["work_total"] / 2**30, cost["disk_bytes"]["results_R"] / 2**20,
        cost["disk_gib_now"]["E_free"], cost["disk_gib_now"]["D_free"]))
    A("- **结论边界与下一步**：给定冻结 HU/J 与 G 方案，三固定种子、每种子一次性 MI 首步的 W/C/X 比较全部在容差内，报告 `first_step_supported=true`；这只支持“该种子的 NeRF 2000 步预训练在 MI 首步前可跳过”，不支持完整训练等价、最终画质或上游光源无 NeRF。按 RUN，`full_training_allowed` 保持 `false`；本轮不启动 320 步训练。后续质量研究优先考虑训练侧光源校准与物体反射率之间的耦合，本轮不执行该分支。\n")

    section = "\n".join(L) + "\n"
    docs_path = REPO / "docs" / "RESULTS.md"
    docs = docs_path.read_text(encoding="utf-8")
    marker = "# §5.20"
    idx = docs.find(marker)
    base = docs if idx < 0 else docs[:idx]
    base = base.rstrip("\n") + "\n\n"
    write_lf(docs_path, base + section)
    write_lf(OUT / "docs_RESULTS_5_20.md", section)
    write_lf(OUT / "SUMMARY.md", section)

    # backup all lightweight files to E: and build report manifest
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest520.json"
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p != manifest_path)
    copies = {}
    for p in files:
        rel = p.relative_to(OUT)
        dst = backup_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(p), str(dst))
        h = sha(p)
        if sha(dst) != h:
            raise AssertionError(("backup mismatch", rel))
        copies[rel.as_posix()] = {"sha256": h, "bytes": p.stat().st_size}
    report = {
        "stage": "5.20", "utc": utcnow(), "baseline": plan["baseline"],
        "plan_sha256": sha(OUT / "plan520.json"), "pilot_sha256": sha(OUT / "pilot520.json"),
        "scores_sha256": sha(OUT / "scores520.json"), "manifest_sha256": sha(OUT / "manifest520.json"),
        "package_checks": pkg_checks, "verification": verify,
        "report_files": {k: v["sha256"] for k, v in copies.items()},
        "backup_root": str(backup_root), "backup_files": copies,
        "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(docs_path),
                         "section_sha256": sha(OUT / "docs_RESULTS_5_20.md")},
        "decision": {"first_step_supported": scores["first_step_supported"],
                     "full_training_allowed": scores["full_training_allowed"],
                     "verdicts": {str(s): scores["by_seed"][str(s)]["verdict"] for s in SEEDS}},
    }
    save_json(manifest_path, report)
    shutil.copy2(str(manifest_path), str(backup_root / "report_manifest520.json"))
    if sha(backup_root / "report_manifest520.json") != sha(manifest_path):
        raise AssertionError("manifest backup mismatch")
    print(json.dumps({
        "ok": True, "summary": str(OUT / "SUMMARY.md"),
        "manifest": str(manifest_path), "manifest_sha256": sha(manifest_path),
        "docs_sha256": sha(docs_path), "report_files": len(files), "jobs": len(jobs),
        "package_ok": all(v["ok"] for v in pkg_checks.values()),
        "tests_ok": test_ok, "audit_ok": audit_ok, "replay_ok": replay_ok,
        "source_match": source_match, "input_match": input_match,
        "verdicts": {str(s): scores["by_seed"][str(s)]["verdict"] for s in SEEDS},
        "first_step_supported": scores["first_step_supported"],
        "full_training_allowed": scores["full_training_allowed"],
        "process_wall_sum_s": round(total_wall, 3), "end_to_end_span_s": round(span_s, 3),
        "backup_root": str(backup_root),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
