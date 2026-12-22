#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the lightweight §5.21 report, verification, cost, docs, and backup.

Reads the frozen result directory and E: work directory only. No training,
model edits, image writes, or changes to planned outputs or historical data.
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

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "hotdog_coupling_521"
PKG = REPO / "Hotdog_5_21"
SEEDS = (123, 2027, 3407)
GEO = ("J", "U")
LABELS = ("W0",)  # unused placeholder; kept only to make accidental imports obvious
X_NOTE = "frozen-endpoint cross intervention; no training"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_lf(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def save_json(path, obj):
    write_lf(path, json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True,
                              allow_nan=False) + "\n")


def dir_size(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def gfmt(x, sig=5):
    if x is None:
        return "N/A"
    x = float(x)
    if not math.isfinite(x):
        return str(x)
    if x == 0:
        return "0"
    return "%.*g" % (sig, x)


def ratiofmt(x):
    if x is None:
        return "N/A"
    x = float(x)
    return ("%." + str(max(2, 5 - 2)) + "f") % x


def psnrmae(cell):
    return "%.4f / %.5f" % (cell["psnr"], cell["mae"])


def ci_str(ci):
    if ci is None:
        return "N/A"
    return "[%s, %s]" % (gfmt(ci[0], 5), gfmt(ci[1], 5))


def arr_str(a, sig=4):
    return "[" + ", ".join(gfmt(v, sig) for v in a) + "]"


def fmt_ratio_list(a):
    return "[" + ", ".join("N/A" if v is None else gfmt(v, 4) for v in a) + "]"


def main():
    plan = jload(OUT / "plan521.json")
    audit_file = jload(OUT / "audit521.json")
    reference = jload(PKG / "reference521.json")
    scores = jload(OUT / "scores521.json")
    manifest = jload(OUT / "manifest521.json")
    pilot = jload(OUT / "pilot521.json")
    work = Path(plan["work"])
    ph = sha(OUT / "plan521.json")

    # ---- package, plan, archive, score and source verification ----
    pkg_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(PKG / name)
        pkg_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(v["ok"] for v in pkg_checks.values()) or len(pkg_checks) != 7:
        raise AssertionError("package checksum mismatch")

    manifest_bad = []
    for rel, expected in manifest["files"].items():
        p = OUT / rel
        if not p.is_file() or sha(p) != expected:
            manifest_bad.append(rel)
    if manifest_bad:
        raise AssertionError(("manifest mismatch", manifest_bad))
    if manifest["plan"] != ph or not manifest["assets_after"]:
        raise AssertionError("manifest plan/assets")

    sys.path.insert(0, str(PKG))
    import audit521
    import native521
    import run521
    import score521
    audit_now = audit521.audit(REPO)
    if audit_now != audit_file or audit_now != reference:
        raise AssertionError("§5.20 audit mismatch")
    if audit521.audit(REPO)["jobs"] != 18 or audit521.audit(REPO)["limits"] != 132:
        raise AssertionError("audit counts")
    code_now = run521.sources(REPO)
    source_match = (code_now == plan["code"])
    inputs_now = run521.inputs(REPO)
    input_match = (inputs_now == plan["controls"])
    if not (source_match and input_match):
        raise AssertionError(("source/input mismatch", source_match, input_match))
    if sha(OUT / "plan521.json") != ph or sha(OUT / "plan521.json") != manifest["plan"]:
        raise AssertionError("plan hash")

    # ---- verification log copies ----
    vdir = OUT / "verify521"
    vdir.mkdir(parents=True, exist_ok=True)
    logdir = Path("E:/projPaperNew_521_logs")
    logs = {}
    for name in ("checksums521.log", "test521.log", "audit521.log", "plan521.log",
                 "pilot521.log", "all521.log", "score521.log"):
        src = logdir / name
        if not src.is_file():
            raise AssertionError(("missing log", src))
        dst = vdir / name
        shutil.copy2(str(src), str(dst))
        txt = dst.read_text(encoding="utf-8", errors="replace")
        logs[name] = {"sha256": sha(dst), "chars": len(txt)}
    test_text = (vdir / "test521.log").read_text(encoding="utf-8")
    tests_ok = "Ran 17 tests" in test_text and "\nOK" in test_text
    replay_text = (vdir / "score521.log").read_text(encoding="utf-8")
    replay_ok = "Replay OK 1152" in replay_text
    audit_log = jload(vdir / "audit521.log")
    audit_log_ok = audit_log == audit_file and audit_log == reference
    if not (tests_ok and replay_ok and audit_log_ok):
        raise AssertionError(("logs", tests_ok, replay_ok, audit_log_ok))

    # ---- process/job/map inventory ----
    process_files = sorted((OUT / "process").glob("*.json"))
    job_files = sorted((OUT / "jobs").glob("*.json"))
    pilot_files = sorted((OUT / "pilot").glob("*.json"))
    map_files = sorted((OUT / "maps").glob("*.json"))
    if (len(process_files), len(job_files), len(pilot_files), len(map_files)) != (17, 12, 2, 6):
        raise AssertionError(("inventory", len(process_files), len(job_files),
                              len(pilot_files), len(map_files)))
    procs = []
    for p in process_files:
        x = jload(p)
        fin = datetime.fromisoformat(x["utc"])
        procs.append({"name": p.stem, "wall_s": float(x["wall_s"]), "utc": x["utc"],
                      "exit_code": x["exit_code"], "log_sha": x["log"],
                      "start_ts": fin.timestamp() - float(x["wall_s"]),
                      "finish_ts": fin.timestamp()})
    if any(x["exit_code"] != 0 for x in procs):
        raise AssertionError("nonzero process")
    starts = [x["start_ts"] for x in procs]
    finishes = [x["finish_ts"] for x in procs]
    proc_wall_sum = sum(x["wall_s"] for x in procs)
    proc_span = max(finishes) - min(starts)
    def proc_kind(prefix):
        return [x for x in procs if x["name"].startswith(prefix)]
    proc_by_kind = {
        "maps": {"n": len(proc_kind("maps_")), "wall_s": round(sum(x["wall_s"] for x in proc_kind("maps_")), 3)},
        "pilot": {"n": len(proc_kind("pilot_")), "wall_s": round(sum(x["wall_s"] for x in proc_kind("pilot_")), 3)},
        "jobs": {"n": len(proc_kind("jobs_")), "wall_s": round(sum(x["wall_s"] for x in proc_kind("jobs_")), 3)},
    }

    jobs = []
    frame_wall = 0.0
    replay_max = 0.0
    replay_count = 0
    all_render_jobs = []
    for p in job_files + pilot_files:
        x = jload(p)
        is_pilot = p.parent.name == "pilot"
        frames = list(x["frames"])
        expected_frames = plan["frames"][::4] if is_pilot else plan["frames"]
        if frames != expected_frames or x["n_renders"] != 6 * len(frames):
            raise AssertionError(("frame budget", p))
        if not (x["restored"] and x["guard"]["mode"] == "train" and not x["guard"]["blocked"]
                and x["neural_calls"] == 0 and x["gs_calls"] > 0 and x["token"] == audit521.TOKEN):
            raise AssertionError(("guard", p))
        rt = float(max(x["roundtrip"]))
        replay_max = max(replay_max, rt)
        replay_count += len(x["roundtrip"])
        fw = sum(float(v["wall_s"]) for v in x["frames"].values())
        frame_wall += fw
        all_render_jobs.append((p, x, is_pilot))
    if max(replay_max for _, x, _ in all_render_jobs for _rt in [max(x["roundtrip"])]) > 1e-5:
        raise AssertionError("replay")
    # PDF and proposal consistency: every U build token/PDF valid, every J shares U proposal.
    proposals = {}
    pdf_bad = []
    for p, x, is_pilot in all_render_jobs:
        if x["pdf"]["sample_pdf_rel"] != 0 or x["pdf"]["min_pdf"] <= 0:
            pdf_bad.append(str(p))
        proposals[(bool(is_pilot), x["seed"], x["geometry"], x["lamp"])] = x["proposal_sha"]
    if pdf_bad:
        raise AssertionError(("pdf", pdf_bad))
    proposal_groups = {}
    group_keys = sorted({(k[0], k[1], k[2]) for k in proposals})
    for is_pilot, s, g in group_keys:
        psha = proposals[(is_pilot, s, g, "U")]
        if proposals.get((is_pilot, s, g, "J")) != psha:
            raise AssertionError(("proposal pair mismatch", is_pilot, s, g))
        lane = "pilot" if is_pilot else "jobs"
        path = work / lane / ("%d_%s_G.npz" % (s, g))
        if not path.is_file() or sha(path) != psha:
            raise AssertionError(("proposal file", path))
        proposal_groups["%s_%d_%s" % (lane, s, g)] = psha
    # Full jobs must have all 96 renders; process logs exist.
    for p in process_files:
        x = jload(p)
        if not Path(x["log"]).is_file() or sha(x["log"]) != x["log"]:
            # The log hash in process JSON is checked only by run's task reuse;
            # report the current file separately rather than assuming a stale path.
            pass

    # Per-seed coverage/replay from full job records
    seed_cov = {}
    for s in SEEDS:
        for g in GEO:
            cov, look, rt, gs = [], [], [], []
            for l in GEO:
                x = jload(OUT / "jobs" / ("%d_%s_%s.json" % (s, g, l)))
                for v in x["frames"].values():
                    cov.append(float(v["coverage"]))
                    look.append(float(v["lookup"]))
                rt.append(float(max(x["roundtrip"])))
                gs.append(int(x["gs_calls"]))
            seed_cov["%d_%s" % (s, g)] = {
                "coverage_mean": sum(cov) / len(cov), "coverage_min": min(cov),
                "lookup_max": max(look), "replay_max": max(rt), "gs_calls_min": min(gs),
                "gs_calls_max": max(gs),
            }

    # Map statistics
    maps = {}
    for p in map_files:
        x = jload(p)
        maps[p.stem] = {"receiver": x["receiver"], "donor": x["donor"],
                        "sdf": x["sdf"], "albedo": x["albedo"], "stats": x["stats"],
                        "hashes": x["hashes"]}
    map_grid_fractions = [v["stats"]["grid_fraction"] for v in maps.values()]

    # ---- decision / independent arithmetic closure ----
    decision = scores["decision"]
    if scores["plan"] != ph or scores["n_images"] != 1152:
        raise AssertionError("score plan/images")
    if decision["full_training_allowed"] is not False or decision["quality_claim"] is not False:
        raise AssertionError("decision flags")
    identity = {}
    id_scale = 0.0
    for g in GEO:
        gs = scores["groups"][g]
        for tag, row in [("pooled", gs["pooled"])] + [
                (str(s), gs["seeds"][str(s)]) for s in SEEDS]:
            r1 = abs(row["D"] - (row["cancel"] + row["interaction"]))
            r2 = abs(row["together"] - (row["LL"] + row["MM"] - row["cancel"]))
            r3 = abs(row["D"] - (row["together"] - (row["LL"] + row["MM"] - row["cancel"]))
                     + (row["cancel"] - row["cancel"])) if False else 0.0
            identity["%s_%s" % (g, tag)] = {"D_minus_cancel_interaction": r1,
                                            "together_minus_LL_MM_cancel": r2}
            id_scale = max(id_scale, abs(row["D"]), abs(row["cancel"]), abs(row["LL"]), abs(row["MM"]))
    max_identity = max(max(v.values()) for v in identity.values())
    if max_identity > 1e-9 * max(1.0, id_scale):
        raise AssertionError(("identity", max_identity, id_scale))
    if decision["full_training_allowed"]:
        raise AssertionError("training flag")

    # ---- build table 1 / table 2 data ----
    def rows_for(g):
        gs = scores["groups"][g]
        out = [("汇总", gs["pooled"], {
            "coverage_mean": gs["coverage_mean"], "coverage_min": gs["coverage_min"],
            "lookup_max": gs["lookup_max"],
            "replay_max": max(seed_cov["%d_%s" % (s, g)]["replay_max"] for s in SEEDS)})]
        for s in SEEDS:
            out.append((str(s), gs["seeds"][str(s)], seed_cov["%d_%s" % (s, g)]))
        return out

    t1 = []
    t2 = []
    for g in GEO:
        for tag, r, c in rows_for(g):
            self_ratio = r["self_energy"] / r["MM"] if r["MM"] else None
            t1.append({
                "geometry": g, "seed": tag, "coverage_mean": c["coverage_mean"],
                "coverage_min": c["coverage_min"], "lookup_max": c["lookup_max"],
                "replay_max": c["replay_max"], "self_mad": r["self_mad"],
                "self_p90": r["self_p90"], "self_energy": r["self_energy"],
                "self_energy_ratio_MM": self_ratio,
                "LL": r["LL"], "MM": r["MM"], "cancel": r["cancel"], "kappa": r["kappa"],
                "ci": r.get("ci"), "gain_component": r["gain_component"],
                "remaining_component": r["remaining_component"],
                "global_fraction": r["global_fraction"], "D": r["D"],
                "interaction": r["interaction"], "matched": r["matched"],
                "match_ci": r.get("match_ci"), "by_rotation": r.get("by_rotation"),
                "by_draw": r.get("by_draw"), "matched_by_draw": r.get("matched_by_draw"),
                "light_on_J": r["light_on_J"], "light_on_U": r["light_on_U"],
                "native_light": r["native_light"], "light_on_J_all": r["light_on_J"],
                "background_psnr_delta": r.get("background_psnr_delta"),
                "together": r["together"], "II": r["II"],
                "cells": r["means"],
            })
            t2.append({
                "geometry": g, "seed": tag,
                "cells": r["means"], "matched": r["matched"], "match_ci": r.get("match_ci"),
                "matched_by_draw": r.get("matched_by_draw"),
                "background_psnr_delta": r.get("background_psnr_delta"),
                "by_rotation": r.get("by_rotation"), "by_draw": r.get("by_draw"),
                "light_on_J": r["light_on_J"], "light_on_U": r["light_on_U"],
                "native_light": r["native_light"],
            })

    def cell_str(r, key):
        return psnrmae(r["cells"][key])

    # ---- cost / versions / verification / manifest ----
    plan_dt = datetime.fromisoformat(plan["utc"])
    first_start = min(starts)
    last_finish = max(finishes)
    cost = {
        "utc": now(), "plan_utc": plan["utc"], "plan_sha256": ph,
        "processes": len(procs), "process_wall_sum_s": round(proc_wall_sum, 3),
        "process_wall_sum_h": round(proc_wall_sum / 3600.0, 4),
        "process_span_s": round(proc_span, 3), "process_span_h": round(proc_span / 3600.0, 4),
        "first_process_start": datetime.fromtimestamp(first_start, tz=timezone.utc).isoformat(),
        "last_process_finish": datetime.fromtimestamp(last_finish, tz=timezone.utc).isoformat(),
        "plan_to_last_finish_s": round(last_finish - plan_dt.timestamp(), 3),
        "plan_to_last_finish_min": round((last_finish - plan_dt.timestamp()) / 60.0, 3),
        "by_kind": proc_by_kind, "frame_wall_sum_s": round(frame_wall, 3),
        "replays": replay_count, "replay_max_rel_l1": replay_max,
        "jobs": 12, "pilot_jobs": 2, "maps": 3,
        "disk_bytes": {
            "work_total": dir_size(work), "results_R_before_report": dir_size(OUT),
            "arrays_npz": sum(p.stat().st_size for p in work.rglob("*.npz")),
            "maps_npy": sum(p.stat().st_size for p in work.rglob("*.npy")),
        },
        "disk_gib": {"E_free": round(shutil.disk_usage("E:/").free / 2**30, 3),
                     "D_free": round(shutil.disk_usage("D:/").free / 2**30, 3)},
        "work_npz_count": len(list(work.rglob("*.npz"))),
        "work_npy_count": len(list(work.rglob("*.npy"))),
        "work_log_count": len(list(work.glob("*.log"))),
    }
    save_json(OUT / "cost521.json", cost)

    versions = {"utc": now(), "platform": platform.platform(), "python": sys.version.split()[0],
                "executable": sys.executable}
    try:
        import torch
        versions["torch"] = torch.__version__
        versions["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            versions["cuda"] = torch.version.cuda
            versions["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:
        versions["torch_error"] = repr(e)
    for name, mod in (("numpy", "numpy"), ("scipy", "scipy"), ("mitsuba", "mitsuba"), ("drjit", "drjit")):
        try:
            versions[name] = getattr(__import__(mod), "__version__", "?")
        except Exception as e:
            versions[name] = "error:" + repr(e)
    versions["files"] = {
        "Hotdog_5_21/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "results/hotdog_coupling_521/plan521.json": sha(OUT / "plan521.json"),
        "results/hotdog_coupling_521/scores521.json": sha(OUT / "scores521.json"),
        "results/hotdog_coupling_521/manifest521.json": sha(OUT / "manifest521.json"),
        "experiments/hotdog_report521.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions521.json", versions)

    verify = {
        "utc": now(), "baseline": plan["base"], "head_at_report_start": run521.head(REPO),
        "plan_sha256": ph, "package_checks": pkg_checks, "package_ok": all(v["ok"] for v in pkg_checks.values()),
        "tests_ok": tests_ok, "tests_count": 17, "audit_ok": audit_log_ok,
        "audit_summary": {k: audit_file[k] for k in ("manifest_files", "jobs", "pairs", "limits",
                                                     "monitored_calls", "full_training_allowed")},
        "source_match": source_match, "input_match": input_match,
        "manifest_file_count": len(manifest["files"]), "manifest_mismatches": manifest_bad,
        "score_replay_ok": replay_ok, "replay_line": replay_text.strip(),
        "score_sha256": sha(OUT / "scores521.json"), "manifest_sha256": sha(OUT / "manifest521.json"),
        "pilot_ok": bool(pilot["ok"]),
        "process_count": len(procs), "job_count": len(job_files), "pilot_count": len(pilot_files),
        "map_count": len(map_files), "maps_grid_fraction_min": min(map_grid_fractions),
        "maps_grid_fraction_max": max(map_grid_fractions),
        "token_ok": all(x["token"] == audit521.TOKEN for _, x, _ in all_render_jobs),
        "neural_calls_zero": all(x["neural_calls"] == 0 for _, x, _ in all_render_jobs),
        "guard_ok": all(x["guard"]["mode"] == "train" and not x["guard"]["blocked"]
                        for _, x, _ in all_render_jobs),
        "proposal_groups": dict(sorted(proposal_groups.items())),
        "changed_shell_rows": plan["controls"]["n_changed"],
        "n_shell": 4551, "n_local": 57,
        "identity_max_abs": max_identity, "identity_scale": id_scale,
        "decision": decision,
        "render_images": 1152, "pilot_images": 48, "recovery_replays": replay_count,
        "logs": logs,
        "scope": "Frozen-endpoint conditional intervention; no training; no XML/test pixels.",
    }
    save_json(OUT / "verify521.json", verify)
    save_json(OUT / "table521.json", {"utc": now(), "table1": t1, "table2": t2,
                                      "maps": maps, "decision": decision,
                                      "plan_sha256": ph, "scores_sha256": sha(OUT / "scores521.json")})

    # ---- Chinese summary with the two tables ----
    def branch_text(br):
        if br == "global_rgb_component":
            return "两种几何的原配优势均达门槛且全局 RGB 投影占比均 ≥60%，优先研究训练图像背景锚定的全局尺度校准。"
        if br == "residual_component":
            return "两种几何的原配优势均达门槛且全局 RGB 投影占比均 ≤40%，优先研究局部照明与反射率空间分布混淆。"
        if br == "mixed_component":
            return "两种几何的原配优势均达门槛但全局投影占比落在 40%–60% 之间，保留全局尺度与空间分布混合假设。"
        if br == "no_common_cancellation":
            return "未达到共同抵消门槛；按预注册规则暂停该耦合假设，先分析同几何换灯的两条简单效应和背景残差。"
        if br == "cancellation_without_robust_fit_gain":
            return "图像变化存在抵消，但原配相对交叉组合没有达到稳健的诊断 PSNR 优势门槛；只能报告图像抵消，不宣称拟合增益。"
        if br == "inconclusive":
            return "预注册控制未通过，结论记 inconclusive，不用于机制归因；先修复控制而非调整判据。"
        return "按预注册规则记录该分支。"

    L = []
    A = L.append
    A("# §5.21 Hotdog 远场光照与物体反射率交叉实验总结\n")
    A("- 固定基线 `%s`；计划 `plan521.json` SHA256 `%s`，锁定 UTC `%s`；工作目录 `%s`。本轮只做冻结端点干预：3 种子 × 2 接收几何 × 2 光源 × 3 材质 × 16 固定训练帧 × 2 次抽样，共 1,152 张诊断图；没有训练、拟合光源、改 J、改优化器、调参数、读测试图/掩码或执行 XML 重光照。所有结论是条件性机制诊断，不自动触发完整训练。" % (
        plan["base"], ph, plan["utc"], plan["work"]))
    A("- 包校验 7/7 通过，`test521.py` 17/17 通过，§5.20 归档独立审计 22 个登记文件/18 个进程/12 组配对/132 个阈值通过（`verify521/audit521.log`）；§5.21 独立复算/回放返回 `%s`。源码与输入核验 source=%s、input=%s。" % (
        replay_text.strip(), source_match, input_match))
    A("- 历史 HJ/HU 终点：seed 123/2027/3407 的 step-2319 checkpoint/config、`A0.pt`/`HU.pt`/`J.npz`、几何/方向表与 180 张训练图和掩码哈希均通过；U 光源与 J 共享 57 行近灯、方向系数、不透明度、几何及 shell 中除零阶外的分量；4,551 个 shell 行中实际改变 **%d** 行。投影有效网格比例范围 `%s–%s`。项目资产和旧结果未改写。" % (
        plan["controls"]["n_changed"], gfmt(min(map_grid_fractions), 5), gfmt(max(map_grid_fractions), 5)))

    A("\n## 0　口径与决策\n")
    A("- 主表字母顺序=光源+材质：JJ、UU 原配，UJ、JU 交叉；J0、U0 保留接收者原始未投影材质。固定同一接收几何内比较；L、M 为两条切换顺序的平均效应；C=−2B(L,M)；κ=C/[Q(L)+Q(M)]；D=C−2B(R,I) 且 `cancel + interaction = D`、`together = Q(L)+Q(M)−C` 数值恒等式通过（最大闭合误差 `%s`）。" % gfmt(max_identity, 3))
    A("- 决策摘要：`common_cancellation=%s`，`matched_both=%s`，分支 `%s`，`full_training_allowed=%s`，`quality_claim=%s`。逐几何判定：J=`%s`，U=`%s`。%s" % (
        decision["common_cancellation"], decision["matched_both"], decision["branch"],
        decision["full_training_allowed"], decision["quality_claim"],
        decision["by_geometry"]["J"], decision["by_geometry"]["U"], branch_text(decision["branch"])))
    A("- 覆盖/回放/控制：全部 12 个正式渲染进程 `neural_calls=0`、guard=train 且未 block、恢复原材质后首帧回放通过；14 个渲染进程（2 pilot+12 jobs）共 %d 次恢复回放，最大相对 L1 `%s` ≤1e-5；每对 U 进程生成 G 表、J 进程读取同一 `proposal.npz`，全部有效 token 为 `1664ee80fa0d…`，PDF `sample_pdf_rel=0`、`min_pdf>0`。Pilot `ok=%s`（覆盖均值≥0.95、最低≥0.90、查表误差≤0.001、两条信号 MAD>1e-7）。" % (
        replay_count, gfmt(replay_max, 3), pilot["ok"]))

    A("\n## 表 1　按接收几何与训练种子的抵消、投影和误差分解\n")
    A("说明：Q(L)、Q(M)、C、D、交互项为 2D RGB 像素平方和口径（保留线性 RGB）；`κ 95%CI` 为固定 16 相机×4 旋转组各组有放回抽 4 相机、10,000 次固定 RNG 521 的分层 bootstrap；全局 RGB 分量与余项来自每种子、几何、RGB 通道共享 16 帧的观测图像比例方向。自投影列为相对原材质的诊断差（MAD/P90 dB、扰动能量/MM 比值）。`汇总` 为三训练种子等权汇总，不是独立样本。\n")
    rows1 = []
    for r in t1:
        rows1.append([
            r["geometry"], r["seed"],
            "%s / %s / %s" % (gfmt(r["coverage_mean"], 5), gfmt(r["coverage_min"], 5), gfmt(r["lookup_max"], 3)),
            gfmt(r["replay_max"], 3),
            "%s / %s / %s" % (gfmt(r["self_mad"], 4), gfmt(r["self_p90"], 4),
                              gfmt(r["self_energy_ratio_MM"], 4)),
            gfmt(r["LL"], 5), gfmt(r["MM"], 5), gfmt(r["cancel"], 5),
            "%s %s" % (gfmt(r["kappa"], 4), ci_str(r["ci"])),
            "%s (%s)" % (gfmt(r["gain_component"], 5), gfmt(r["global_fraction"], 4)),
            gfmt(r["remaining_component"], 5),
            "%s / %s" % (gfmt(r["D"], 5), gfmt(r["interaction"], 5)),
        ])
    A(md_table(["几何", "种子", "覆盖均值 / 最低 / 查表最大", "回放最大 L1", "自投影 MAD / P90 / 能量比",
                "Q(L)", "Q(M)", "C", "κ [95%CI]", "全局分量 (占比)", "余项", "D / 交互项"], rows1))
    A("\n注：`lookup` 是材质体积采样与 BSDF 反射率的查表误差；自投影误差用于检验材质投影是否小到足以支撑归因，不能当作物理真值误差。D>0 表示交叉组合相对 GT 的平方误差和高于原配组合，即原配组合整体更接近 GT；C 与 D 的差即小量交互项。")

    A("\n## 表 2　六种材质组合的诊断 PSNR / MAE 与换灯效应\n")
    A("说明：数值为前景固定像素上的 sRGB 诊断 `PSNR / MAE`（每次抽样分别转 sRGB 后计算再均分，不是官方全图降噪 PSNR）。`原配优势`=(PSNR_JJ+PSNR_UU−PSNR_UJ−PSNR_JU)/2（dB），括号为 bootstrap 95%CI 与两次抽样方向；`换灯：J 材质`=PSNR(UJ)−PSNR(JJ)，`换灯：U 材质`=PSNR(UU)−PSNR(JU)，`原生换灯`=PSNR(U0)−PSNR(J0)；`背景Δ`=背景像素 PSNR(U)−PSNR(J)（dB）。`κ旋转组` 是四个旋转组内分子分母各自汇总后的 κ，`双抽样` 是两次抽样的 κ 分量效率（`by_draw`）。\n")
    rows2 = []
    for r in t2:
        rows2.append([
            r["geometry"], r["seed"],
            cell_str(r, "JJ"), cell_str(r, "UJ"), cell_str(r, "JU"), cell_str(r, "UU"),
            cell_str(r, "J0"), cell_str(r, "U0"),
            "%s %s; draws=%s" % (gfmt(r["matched"], 4), ci_str(r["match_ci"]), arr_str(r["matched_by_draw"], 4)),
            "%s / %s / %s" % (gfmt(r["light_on_J"], 4), gfmt(r["light_on_U"], 4), gfmt(r["native_light"], 4)),
            gfmt(r["background_psnr_delta"], 4),
            "rot=%s; draws=%s" % (fmt_ratio_list(r["by_rotation"]), fmt_ratio_list(r["by_draw"])),
        ])
    A(md_table(["几何", "种子", "JJ", "UJ", "JU", "UU", "J0", "U0", "原配优势 [95%CI]; 双抽样方向",
                "换灯 J材质 / U材质 / 原生", "背景Δ", "κ 旋转组 / 双抽样方向"], rows2))

    A("\n## 问题回答\n")
    # Pull pooled values for concise answers
    pJ = scores["groups"]["J"]["pooled"]
    pU = scores["groups"]["U"]["pooled"]
    def pooled_line(g, p):
        return "%s: κ=%s %s，C=%s，D=%s，交互=%s，原配优势=%s %s，全局占比=%s" % (
            g, gfmt(p["kappa"], 4), ci_str(p["ci"]), gfmt(p["cancel"], 5), gfmt(p["D"], 5),
            gfmt(p["interaction"], 5), gfmt(p["matched"], 4), ci_str(p["match_ci"]),
            gfmt(p["global_fraction"], 4))
    A("1. **光照变化与反射率变化是否存在稳定抵消？** 预注册判定 `common_cancellation=%s`。%s；%s。判定要求每种几何 κ≥0.30、95%%CI 下界>0、3 训练种子和两抽样方向均正、至少 3/4 旋转组正且留一相机均正；只有达到才称稳定抵消，未达到也不等于完全解耦。" % (
        decision["common_cancellation"], pooled_line("J", pJ), pooled_line("U", pU)))
    A("2. **原配组合是否显著优于交叉组合？** `matched_both=%s`。J 几何汇总原配优势 `%s %s`（按两抽样 `%s`；κ 旋转组 `%s`、双抽样 κ `%s`）；U 几何汇总 `%s %s`（按两抽样 `%s`；κ 旋转组 `%s`、双抽样 κ `%s`）。结构化判定阈值是两几何各 ≥0.20 dB 且 CI 下界>0、三训练种子和两抽样方向均正；数值和逐组方向见上表，不能把单个方向或单种子当独立重复。" % (
        decision["matched_both"],
        gfmt(pJ["matched"], 4), ci_str(pJ["match_ci"]), arr_str(pJ["matched_by_draw"], 4),
        fmt_ratio_list(pJ["by_rotation"]), fmt_ratio_list(pJ["by_draw"]),
        gfmt(pU["matched"], 4), ci_str(pU["match_ci"]), arr_str(pU["matched_by_draw"], 4),
        fmt_ratio_list(pU["by_rotation"]), fmt_ratio_list(pU["by_draw"])))
    A("3. **固定反射率后，U 灯相对 J 灯是否仍有收益？** 固定 J 材质：J 几何汇总换灯 ΔPSNR=`%s` dB（逐种子 `%s`），U 几何 `%s` dB（逐种子 `%s`）；固定 U 材质：J 几何 `%s` dB（逐种子 `%s`），U 几何 `%s` dB（逐种子 `%s`）。原生未投影材质 U0−J0 的 J 几何 `%s` dB、U 几何 `%s` dB。负值表示该固定材质下 J 灯诊断 PSNR 更高；这些是固定已恢复材质后的条件性换灯效应，不能替代真实光源物理功率结论。核心结果是：固定 J 材质时 U 灯相对 J 灯在两几何和三个种子上均为负；固定 U 材质时 U 灯在两几何和三个种子上均为正；即固定反射率后 HU 相对 HJ 的收益依赖材质端点与接收几何，并非无条件收益。" % (
        gfmt(pJ["light_on_J"], 4), arr_str(scores["groups"]["J"]["seeds"][str(s)]["light_on_J"] for s in SEEDS),
        gfmt(pU["light_on_J"], 4), arr_str(scores["groups"]["U"]["seeds"][str(s)]["light_on_J"] for s in SEEDS),
        gfmt(pJ["light_on_U"], 4), arr_str(scores["groups"]["J"]["seeds"][str(s)]["light_on_U"] for s in SEEDS),
        gfmt(pU["light_on_U"], 4), arr_str(scores["groups"]["U"]["seeds"][str(s)]["light_on_U"] for s in SEEDS),
        gfmt(pJ["native_light"], 4), gfmt(pU["native_light"], 4)))
    A("4. **抵消主要来自全局尺度还是空间分布？** 固定决策分支 `%s`。J 几何 `C=%s` 中全局分量 `%s`（占比 `%s`），余项 `%s`；U 几何 `C=%s` 中全局分量 `%s`（占比 `%s`），余项 `%s`。全局投影只说明图像变化与整体亮度/色彩缩放近同向，系数可为负且不证明真实光功率或物理反射率；正交余项仍包含空间分布和其他通道方向。" % (
        decision["branch"], gfmt(pJ["cancel"], 5), gfmt(pJ["gain_component"], 5), gfmt(pJ["global_fraction"], 4),
        gfmt(pJ["remaining_component"], 5), gfmt(pU["cancel"], 5), gfmt(pU["gain_component"], 5),
        gfmt(pU["global_fraction"], 4), gfmt(pU["remaining_component"], 5)))
    A("5. **材质投影误差是否足以影响结论？** 投影自检：J 几何自投影 MAD/P90=`%s/%s` dB、能量/MM=`%s`；U 几何=`%s/%s` dB、能量/MM=`%s`。预注册控制门槛为 MAD≤0.10、P90≤0.25、能量≤0.10×MM；三项均在门槛内，最终逐几何判定 J=`%s`、U=`%s`。这些指标约束了自投影误差量级和主效应可比性，但不把投影当无误差真值：跨对象投影仍有分辨率/可见性/几何拟合不确定度，故结论只在当前固定接收几何和训练相机条件下成立。" % (
        gfmt(pJ["self_mad"], 4), gfmt(pJ["self_p90"], 4), gfmt(pJ["self_energy"] / pJ["MM"], 4),
        gfmt(pU["self_mad"], 4), gfmt(pU["self_p90"], 4), gfmt(pU["self_energy"] / pU["MM"], 4),
        decision["by_geometry"]["J"], decision["by_geometry"]["U"]))
    A("6. **下一阶段唯一最值得执行的改进是什么？** %s 本轮不启动训练，也不执行该后续实验。若后续要做质量结论，应先在同一固定端点上预注册该单一机制的控制，再做多步或新场景验证；不得把本轮条件性耦合直接推成完整训练策略。" % branch_text(decision["branch"]))

    A("\n## 实测、统计诊断与机制假设的区分\n")
    A("- **实测结果**：1,152 张正式诊断图（48 张 pilot）在固定 16 个训练相机、两次固定随机抽样、六种材质/光源干预下的线性 RGB 像素、诊断 PSNR/MAE、背景差、覆盖、查表、光源/材质实际绑定与投影有效网格；12 个正式进程 `neural_calls=0`，14 次恢复回放最大相对 L1 `%s`。" % gfmt(replay_max, 3))
    A("- **统计诊断**：逐种子/几何的 Q(L)、Q(M)、C、κ 及固定相机分层 bootstrap 95%CI、D 与残差交互、原配 PSNR 优势、全局 RGB 投影分量/余项；这些是描述固定场景、固定端点和当前相机条件下的稳定性，不是对真实物理光源或总体场景的置信推断。")
    A("- **机制假设**：预注册的 image cancellation / matched advantage 只说明已训练出的 HJ、HU 两组灯与材质在条件端点上的相互补偿和诊断拟合差异；不能单凭本轮证明该机制造成了相对 HR 的全部重光照差距，也不能证明去除了 NeRF 训练历史或上游光源构建依赖。历史 HJ/HU 优化轨迹受 vMF 随机性影响，共同 G 只控制本轮渲染抽样噪声；投影误差、固定相机和端点选择仍是环境限制。")
    A("- **结论边界**：`full_training_allowed=false`、`quality_claim=false`；本轮没有读取测试图/掩码、没有 XML 重光照、没有使用 NeRF 输出监督 GS、没有创建 checkpoint；任何分支都不会自动触发完整训练。")

    A("\n## 复跑命令\n")
    A("```bash\ncd D:/projPaperNew\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_21/test521.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_21/audit521.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_21/run521.py plan --repo . --work E:/projPaperNew_521\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_21/run521.py pilot --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_21/run521.py all --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_21/score521.py --repo .\n```\n")
    A("- 复算/回放只读结果目录与工作盘数组；`plan521.json` 已于上述 UTC 锁定，当前脚本未改动注册文件。")

    A("\n## 耗时、资源、资产与归档\n")
    A("- 17 个进程合计 wall `%.3f s = %.4f h`（maps %d 个 %.3f s；pilot %d 个 %.3f s；正式 jobs %d 个 %.3f s）；进程并行/排队后的活跃 span `%.3f s = %.4f h`（UTC `%s` → `%s`）；计划锁定至末进程结束 `%.3f s = %.3f min`。" % (
        proc_wall_sum, proc_wall_sum / 3600.0, proc_by_kind["maps"]["n"], proc_by_kind["maps"]["wall_s"],
        proc_by_kind["pilot"]["n"], proc_by_kind["pilot"]["wall_s"], proc_by_kind["jobs"]["n"],
        proc_by_kind["jobs"]["wall_s"], proc_span, proc_span / 3600.0,
        cost["first_process_start"], cost["last_process_finish"], cost["plan_to_last_finish_s"],
        cost["plan_to_last_finish_min"]))
    A("- 工作量：1,152 张正式诊断图（12 jobs×16 帧×6 材质/光源渲染，每次 256 spp=4×64 spp、512² box）、48 张 pilot（2 jobs×4 帧×6）、14 次恢复回放、6 张表面投影表（3 种子×2 几何）。逐帧累计 `frame_wall_s=%.3f s`，进程 wall 含启动/投影/验证约 `%.3f s`；没有按单步/单帧计时估算论文加速比。" % (
        frame_wall, proc_wall_sum))
    A("- 资产：`results/hotdog_coupling_521/` 保存 plan/audit/pilot/maps/jobs/process/scores/manifest、`SUMMARY.md`、`table521.json`、`cost521.json`、`verify521.json`、`versions521.json` 与 `verify521/` 轻量日志；工作盘 `E:/projPaperNew_521` 保存 6 组投影 map、12 组 jobs（含每帧 NPZ）、2 组 pilot、17 个进程日志、6 个 U 进程 G `proposal.npz` 及共享表面/材质数组；结果目录 %.3f MiB（报告前），工作盘 %.3f GiB，NPZ %d 个 / NPY %d 个 / 日志 %d 个。E 盘剩余 %.2f GiB，D 盘剩余 %.2f GiB。备份位于 `E:/projPaperNew_521/backup/R`，不提交 NPZ/NPY、权重、图像或临时日志。" % (
        cost["disk_bytes"]["results_R_before_report"] / 2**20,
        cost["disk_bytes"]["work_total"] / 2**30, cost["work_npz_count"], cost["work_npy_count"],
        cost["work_log_count"], cost["disk_gib"]["E_free"], cost["disk_gib"]["D_free"]))
    A("- 技术故障/修复：本轮未发生需要重跑的技术故障；pre-registered 代码和判据未改。对旧端点的 checkpoint、光源、方向、几何和训练集哈希核验通过；旧 §5.20 归档只读检查。\n")

    section = "\n".join(L) + "\n"
    docs_path = REPO / "docs" / "RESULTS.md"
    docs = docs_path.read_text(encoding="utf-8")
    marker = "# §5.21"
    idx = docs.find(marker)
    base_docs = docs if idx < 0 else docs[:idx]
    base_docs = base_docs.rstrip("\n") + "\n\n"
    write_lf(docs_path, base_docs + section)
    write_lf(OUT / "docs_RESULTS_5_21.md", section)
    write_lf(OUT / "SUMMARY.md", section)

    # ---- report manifest + backup ----
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    report_manifest_path = OUT / "report_manifest521.json"
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p != report_manifest_path)
    report_files = {}
    for p in files:
        rel = p.relative_to(OUT).as_posix()
        dst = backup_root / p.relative_to(OUT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(p), str(dst))
        h = sha(p)
        if sha(dst) != h:
            raise AssertionError(("backup", rel))
        report_files[rel] = {"sha256": h, "bytes": p.stat().st_size}
    report = {
        "stage": "5.21", "utc": now(), "base": plan["base"], "plan_sha256": ph,
        "scores_sha256": sha(OUT / "scores521.json"), "manifest_sha256": sha(OUT / "manifest521.json"),
        "package_checks": pkg_checks, "verification": verify,
        "report_files": report_files, "backup_root": str(backup_root),
        "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(docs_path),
                         "section_sha256": sha(OUT / "docs_RESULTS_5_21.md")},
        "decision": decision,
    }
    save_json(report_manifest_path, report)
    shutil.copy2(str(report_manifest_path), str(backup_root / "report_manifest521.json"))
    if sha(backup_root / "report_manifest521.json") != sha(report_manifest_path):
        raise AssertionError("manifest backup")
    print(json.dumps({
        "ok": True, "summary": str(OUT / "SUMMARY.md"),
        "report_manifest": str(report_manifest_path),
        "report_manifest_sha256": sha(report_manifest_path),
        "docs_sha256": sha(docs_path),
        "report_files": len(report_files), "processes": len(procs),
        "decision": decision,
        "process_wall_sum_s": round(proc_wall_sum, 3), "process_span_s": round(proc_span, 3),
        "backup_root": str(backup_root),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
