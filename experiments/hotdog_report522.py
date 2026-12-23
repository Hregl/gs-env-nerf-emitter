#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble §5.22 lightweight verification, tables, summary, docs and backup."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "hotdog_scale_522"
PKG = REPO / "Hotdog_5_22"
OLD = REPO / "results" / "hotdog_scale_522"
PREV = REPO / "results" / "hotdog_coupling_521"
SEEDS = (123, 2027, 3407)
GEO = ("J", "U")
ARMS = ("shell_gray", "shell_rgb", "all_gray", "all_rgb")
PRIMARY = "shell_gray"


def utcnow():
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
    Path(path).parent.mkdir(parents=True, exist_ok=True)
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


def g(x, sig=5):
    if x is None:
        return "NA"
    x = float(x)
    if not math.isfinite(x):
        return str(x)
    if x == 0:
        return "0"
    return "%.*g" % (sig, x)


def pct(x, nd=2):
    if x is None:
        return "NA"
    return ("%+." + str(nd) + "f%%") % (100.0 * float(x))


def ci_pct2(v, ci, nd=2):
    return pct(v, nd) if ci is None else "%s [%s, %s]" % (pct(v, nd), pct(ci[0], nd), pct(ci[1], nd))


def pdf(v):
    if v is None:
        return "NA"
    return "%.5f" % v


def mean_over_frames(cam_rows, key, nested=None):
    vals = []
    for r in cam_rows:
        v = r[key]
        if nested is None:
            vals.append(float(np.mean(v)))
        else:
            vals.append(float(np.mean(v)))
    return float(np.mean(vals))


def main():
    plan = jload(OUT / "plan522.json")
    audit = jload(OUT / "audit522.json")
    ref = jload(PKG / "reference522.json")
    gains = jload(OUT / "gains522.json")
    scores = jload(OUT / "scores522.json")
    camera = jload(OUT / "camera522.json")
    moments = jload(OUT / "moments522.json")
    manifest = jload(OUT / "manifest522.json")
    verify = jload(OUT / "verify522.json")
    pilot = jload(OUT / "pilot522.json")
    cost = jload(OUT / "cost522.json")
    work = Path(plan["work"])
    oldwork = Path(plan["old"])
    ph = sha(OUT / "plan522.json")

    sys.path.insert(0, str(PKG))
    import audit522
    import run522
    import score522
    import scale522
    sys.path.insert(0, str(REPO / "Hotdog_5_21"))
    import score521

    # ---- checksums and locks ----
    pkg_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(PKG / name)
        pkg_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(x["ok"] for x in pkg_checks.values()) or len(pkg_checks) != 9:
        raise AssertionError("package checksum")
    manifest_bad = []
    for rel, expected in manifest["files"].items():
        if not (OUT / rel).is_file() or sha(OUT / rel) != expected:
            manifest_bad.append(rel)
    if manifest_bad or manifest["plan"] != ph or not manifest["assets_after"]:
        raise AssertionError(("manifest522", manifest_bad))
    if audit != ref:
        raise AssertionError("audit reference")
    source_ok = (set(plan["package"]) == set(pkg_checks)
                 and all(plan["package"][k] == v["expected"] for k, v in pkg_checks.items()))
    if not source_ok:
        raise AssertionError("plan package")
    # Recheck the unchanged §5.21 assets now (endpoints/lights/maps/proposals).
    old_assets_ok = True
    try:
        run522.check_assets(REPO, oldwork)
    except Exception:
        old_assets_ok = False
        raise
    if scores["plan"] != ph or scores["gain_lock"] != sha(OUT / "gains522.json"):
        raise AssertionError("score locks")
    if sha(work / "gains522.json") != sha(OUT / "gains522.json"):
        raise AssertionError("work gains copy")
    decision = scores["decision"]
    if (decision["primary"], decision["branch"], decision["full_training_allowed"],
            decision["quality_claim"], decision["model_selected"]) != (
            PRIMARY, "no_reliable_background_gain", False, False, False):
        raise AssertionError(("unexpected decision", decision))

    # ---- logs ----
    vdir = OUT / "verify522"
    vdir.mkdir(parents=True, exist_ok=True)
    logdir = Path("E:/projPaperNew_522_logs")
    log_names = ["checksums522.log", "test522.log", "audit522.log", "plan522.log",
                 "pilot522.log", "all522.log", "score522.log", "report522.log"]
    logs = {}
    for name in log_names:
        src = logdir / name
        if not src.is_file():
            raise AssertionError(("missing log", src))
        dst = vdir / name
        shutil.copy2(str(src), str(dst))
        logs[name] = {"sha256": sha(dst), "bytes": dst.stat().st_size}
    test_text = (vdir / "test522.log").read_text(encoding="utf-8")
    audit_text = (vdir / "audit522.log").read_text(encoding="utf-8")
    score_text = (vdir / "score522.log").read_text(encoding="utf-8")
    report_text = (vdir / "report522.log").read_text(encoding="utf-8")
    tests_ok = "Ran 20 tests" in test_text and "\nOK" in test_text
    audit_replay_ok = "Audit OK 41 1152 pixels True" in audit_text
    pixel_replay_ok = "Pixel and moment replay OK" in score_text
    report_ok = "no_reliable_background_gain" in report_text
    if not (tests_ok and audit_replay_ok and pixel_replay_ok and report_ok):
        raise AssertionError(("logs", tests_ok, audit_replay_ok, pixel_replay_ok, report_ok))

    # ---- processes / jobs ----
    process_files = sorted((OUT / "process").glob("*.json"))
    job_files = sorted((OUT / "jobs").glob("*.json"))
    pilot_files = sorted((OUT / "pilot").glob("*.json"))
    if (len(process_files), len(job_files), len(pilot_files)) != (8, 6, 2):
        raise AssertionError("inventory")
    procs = []
    for p in process_files:
        x = jload(p)
        lp = work / (p.stem + ".log")
        if x["exit_code"] != 0 or x["plan"] != ph or not lp.is_file() or sha(lp) != x["log"]:
            raise AssertionError(("process", p))
        procs.append({"name": p.stem, "wall_s": float(x["wall_s"]),
                      "start": x["utc"], "finish": x["finish"],
                      "log_sha256": x["log"],
                      "start_ts": datetime.fromisoformat(x["utc"]).timestamp(),
                      "finish_ts": datetime.fromisoformat(x["finish"]).timestamp()})
    start = min(x["start_ts"] for x in procs)
    finish = max(x["finish_ts"] for x in procs)
    wall_sum = sum(x["wall_s"] for x in procs)
    span = finish - start
    plan_ts = datetime.fromisoformat(plan["utc"]).timestamp()
    pilot_procs = [x for x in procs if x["name"].startswith("pilot_")]
    job_procs = [x for x in procs if x["name"].startswith("jobs_")]
    process_summary = {
        "count": len(procs), "wall_sum_s": round(wall_sum, 3),
        "wall_sum_h": round(wall_sum / 3600.0, 4),
        "span_s": round(span, 3), "span_min": round(span / 60.0, 3),
        "plan_to_last_finish_s": round(finish - plan_ts, 3),
        "plan_to_last_finish_min": round((finish - plan_ts) / 60.0, 3),
        "pilot": {"n": len(pilot_procs), "wall_s": round(sum(x["wall_s"] for x in pilot_procs), 3)},
        "jobs": {"n": len(job_procs), "wall_s": round(sum(x["wall_s"] for x in job_procs), 3)},
        "first_start": min(x["start"] for x in procs), "last_finish": max(x["finish"] for x in procs),
        "processes": procs,
    }
    # job and pilot records, coverage, replay, guards
    all_render_records = []
    frame_wall = 0.0
    for p in job_files + pilot_files:
        x = jload(p)
        is_pilot = p.parent.name == "pilot"
        frames = list(x["frames"])
        need_frames = plan["frames"][::4] if is_pilot else plan["frames"]
        if frames != need_frames or x["n_renders"] != (48 if is_pilot else 96):
            raise AssertionError(("budget", p))
        if not (x["restored"] and x["guard"]["installed"] and x["guard"]["mode"] == "train"
                and not x["guard"]["blocked"] and x["neural_calls"] == 0
                and x["gs_calls"] > 0 and x["token"] == audit522.TOKEN):
            raise AssertionError(("guard", p))
        frame_wall += sum(float(v["wall_s"]) for v in x["frames"].values())
        all_render_records.append((p, x, is_pilot))
    coverage = [float(v["coverage"]) for _, x, _ in all_render_records for v in x["frames"].values()]
    lookup = [float(v["lookup"]) for _, x, _ in all_render_records for v in x["frames"].values()]
    max_restore_pilot = max(float(max(x["roundtrip"])) for _, x, ip in all_render_records if ip)
    max_restore_jobs = max(float(max(x["roundtrip"])) for _, x, ip in all_render_records if not ip)
    if pilot.get("ok") is not True or pilot.get("n_renders") != 96 or pilot.get("neural_calls") != 0:
        raise AssertionError("pilot record")
    if (verify.get("ok") is not True or verify.get("n_renders") != 576
            or verify.get("neural_calls") != 0 or verify.get("n_restore") != 6
            or verify.get("max_rel_l1", 1) > 1e-5 or pilot.get("max_rel_l1", 1) > 1e-5):
        raise AssertionError("verify record")
    render_inventory = {
        "pilot_n_renders": int(pilot["n_renders"]),
        "formal_n_renders": int(verify["n_renders"]),
        "restored_replays": int(pilot["n_restore"]) + int(verify["n_restore"]),
        "restored_replay_note": "8 new 256-spp restoration renders (one per pilot/formal process); 680 total new renders",
        "frame_wall_s": round(frame_wall, 3),
        "coverage_min": min(coverage), "coverage_mean": sum(coverage) / len(coverage),
        "lookup_max": max(lookup),
        "pilot": {k: pilot[k] for k in ("ok", "n_renders", "max_rel_l1", "max_restore",
                                        "near_agreement", "trial", "neural_calls", "gs_calls")},
        "formal": {k: verify[k] for k in ("ok", "n_renders", "n_restore", "max_rel_l1",
                                          "max_restore", "neural_calls", "gs_calls")},
        "max_restore_pilot": max_restore_pilot, "max_restore_jobs": max_restore_jobs,
    }
    if min(coverage) < .90 or max(lookup) > .001 or max_restore_jobs > 1e-5:
        raise AssertionError(("coverage/lookup/restore", min(coverage), max(lookup), max_restore_jobs))

    # ---- historical decomposition and per-seed foreground metrics ----
    moments_hist = audit["moments"]
    hist = []
    for geom in GEO:
        m = moments_hist[geom]
        hist.append({
            "geometry": geom, "C": m["C"], "C_gray": m["C_gray"],
            "gray_fraction": m["gray_fraction"], "C_rgb": m["C_rgb"],
            "rgb_fraction": m["rgb_fraction"], "extra_pp": m["extra_pp"],
            "L": m["L"], "M": m["M"], "LL_gray_fraction": m["LL_gray_fraction"],
            "MM_gray_fraction": m["MM_gray_fraction"], "kappa": m["kappa"],
            "matched_db": m["matched_db"], "D_error": m["D_error"],
            "old_rgb_per_seed": m["old_rgb_per_seed"],
        })

    old_scores = jload(PREV / "scores521.json")
    per_seed = []
    for geom in GEO:
        for seed in SEEDS:
            key = f"{seed}_{geom}"
            base = score521.summarize(old_scores["camera_rows"][key], ci=False)
            cam = camera[PRIMARY][key]
            _LL = float(np.mean([r["LL"] for r in cam]))
            _MM = float(np.mean([r["MM"] for r in cam]))
            _C = float(np.mean([r["C"] for r in cam]))
            _kappa = _C / (_LL + _MM)
            _matched = float(np.mean([np.mean(r["matched"]) for r in cam]))
            _lj = float(np.mean([np.mean(r["light_on_J"]) for r in cam]))
            _lu = float(np.mean([np.mean(r["light_on_U"]) for r in cam]))
            _native = float(np.mean([np.mean(r["native"]["U"]) - np.mean(r["native"]["J"]) for r in cam]))
            seedfg = scores["foreground"][PRIMARY][geom]["seeds"][str(seed)]
            per_seed.append({
                "geometry": geom, "seed": seed, "key": key,
                "QL_before": base["LL"], "QL_after": seedfg["LL"][1],
                "QL_drop": seedfg["LL_drop"], "QL_vs_tied": seedfg["drop_vs_tied"],
                "a_before": seedfg["axis"][0], "a_after": seedfg["axis"][1],
                "abs_a_before": abs(seedfg["axis"][0]), "abs_a_after": abs(seedfg["axis"][1]),
                "abs_a_drop": seedfg["abs_axis_drop"],
                "kappa_before": base["kappa"], "kappa_after": _kappa,
                "matched_before": base["matched"], "matched_after": _matched,
                "light_J_before": base["light_on_J"], "light_J_after": _lj,
                "light_U_before": base["light_on_U"], "light_U_after": _lu,
                "native_before": base["native_light"], "native_after": _native,
                "base_QL": base["LL"], "cal_QL": _LL, "cal_fg_LL": seedfg["LL"][1],
                "tied_LL": seedfg["tied_LL"],
            })
    # pooled primary and controls
    control = []
    for arm in ARMS:
        for geom in GEO:
            fg = scores["foreground"][arm][geom]
            p = fg["pooled"]
            base = scores["baseline"][geom]
            cal = scores["calibrated"][geom][arm]
            control.append({
                "arm": arm, "geometry": geom, "passes": p["passes"],
                "seeds_positive": fg["seeds_positive"],
                "QL_before": base["LL"], "QL_after": cal["LL"],
                "QL_drop": p["LL_drop"], "QL_ci": p["LL_ci"],
                "tied_LL": p["tied_LL"], "drop_vs_tied": p["drop_vs_tied"],
                "drop_vs_tied_ci": p["drop_vs_tied_ci"],
                "a_before": p["axis"][0], "a_after": p["axis"][1],
                "abs_a_drop": p["abs_axis_drop"], "axis_ci": p["axis_drop_ci"],
                "kappa_before": base["kappa"], "kappa_after": cal["kappa"],
                "matched_before": base["matched"], "matched_after": cal["matched"],
                "light_J_before": base["light_on_J"], "light_J_after": cal["light_on_J"],
                "light_U_before": base["light_on_U"], "light_U_after": cal["light_on_U"],
                "native_before": base["native_light"], "native_after": cal["native_light"],
                "bg_psnr_before": base["background_psnr_delta"],
                "bg_psnr_after": cal["background_psnr_delta"],
            })

    # ---- background coefficients ----
    arms_info = gains["coefficients"]
    arm_bg = []
    for arm in ARMS:
        t = arms_info[arm]
        arm_bg.append({
            "arm": arm, "relative_drop": t["relative_drop"], "relative_ci": t["relative_ci"],
            "drop_vs_tied": t["drop_vs_tied"], "drop_vs_tied_ci": t["drop_vs_tied_ci"],
            "relative_by_lamp": t["relative_by_lamp"], "better_groups": t["better_groups"],
            "bootstrap_bad": t["bootstrap_bad"], "bootstrap_bad_den": t["bootstrap_bad_den"],
            "clean": t["clean"], "bg_supported": t["bg_supported"],
            "all_folds_valid": t["all_folds_valid"], "valid_full": t["valid_full"],
            "held_out": t["held_out"], "tied_held_out": t["tied_held_out"],
            "unbounded": t["unbounded"], "all16": t["all16_diagnostic_only"],
            "loss0": t["loss0"], "loss1": t["loss1"], "tied_loss": t["tied_loss"],
        })
    folds = []
    h = arms_info[PRIMARY]
    for i in range(4):
        folds.append({
            "fold": i, "rotation": 90 * i,
            "J": h["held_out"][i][0][0], "U": h["held_out"][i][1][0],
            "U_over_J": h["held_out"][i][1][0] / h["held_out"][i][0][0],
            "tied": h["tied_held_out"][i][0],
            "loss0": h["loss0"][i], "loss1": h["loss1"][i], "tied_loss": h["tied_loss"][i],
        })

    # ---- package cost augmented ----
    disk = {
        "work_bytes": dir_size(work),
        "R_bytes_before_report": dir_size(OUT),
        "work_entries": {"npz": len(list(work.rglob("*.npz"))),
                         "log": len(list(work.glob("*.log")))},
        "E_free_gib": round(shutil.disk_usage("E:/").free / 2**30, 3),
        "D_free_gib": round(shutil.disk_usage("D:/").free / 2**30, 3),
        "cost522": cost,
    }
    cost_extra = {"utc": utcnow(), "plan_utc": plan["utc"], "plan_sha256": ph,
                  "processes": process_summary, "render_inventory": render_inventory,
                  "disk": disk}
    save_json(OUT / "cost522_extra.json", cost_extra)

    versions = {"utc": utcnow(), "platform": platform.platform(), "python": sys.version.split()[0],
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
        "Hotdog_5_22/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "results/hotdog_scale_522/plan522.json": sha(OUT / "plan522.json"),
        "results/hotdog_scale_522/audit522.json": sha(OUT / "audit522.json"),
        "results/hotdog_scale_522/gains522.json": sha(OUT / "gains522.json"),
        "results/hotdog_scale_522/scores522.json": sha(OUT / "scores522.json"),
        "results/hotdog_scale_522/camera522.json": sha(OUT / "camera522.json"),
        "results/hotdog_scale_522/moments522.json": sha(OUT / "moments522.json"),
        "results/hotdog_scale_522/manifest522.json": sha(OUT / "manifest522.json"),
        "experiments/hotdog_report522.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions522.json", versions)

    report_verify = {
        "utc": utcnow(), "base": plan["base"], "plan_sha256": ph,
        "package_checks": pkg_checks, "package_ok": all(x["ok"] for x in pkg_checks.values()),
        "tests_ok": tests_ok, "tests_count": 20, "audit_replay_ok": audit_replay_ok,
        "pixel_replay_ok": pixel_replay_ok, "report_ok": report_ok,
        "audit_summary": {k: audit[k] for k in ("files", "jobs", "images", "formal_process_s")},
        "manifest522_file_count": len(manifest["files"]), "manifest522_mismatches": manifest_bad,
        "source_ok": source_ok, "old_assets_ok": old_assets_ok,
        "gains_lock_matches_scores": True, "gains_work_copy_matches": True,
        "token": audit522.TOKEN, "decision": decision,
        "proposal_sha_by_job": {p.stem: jload(p)["proposal_sha"] for p in job_files + pilot_files},
        "logs": logs, "render_inventory": render_inventory,
        "historical_decomposition": hist, "control_diagnostics": control,
    }
    save_json(OUT / "report_verify522.json", report_verify)

    # ---- summary / docs ----
    L = []
    A = L.append
    A("# §5.22 训练图像背景校准 Hotdog 远场亮度诊断总结\n")
    A(f"- 基线 `{plan['base']}`；`plan522.json` SHA256 `{ph}`，锁定 UTC `{plan['utc']}`；工作目录 `{plan['work']}`。主实验唯一为 `shell_gray`。只做冻结端点的内存发光干预与训练背景上的解析拟合；没有训练、换灯、修改端点/判据/优化器、读取测试图像/掩码或 XML 重光照。")
    A(f"- 校验：包 9/9、`test522.py` 20/20、§5.21 历史复核（41 文件/1,152 图/像素回放）、§5.22 独立像素与矩重放 `Pixel and moment replay OK` 均通过；状态文件 8/8 成功。决策 `{decision}`。")
    A(f"- 先导：96 张，最大闭合相对 L1 `{g(pilot['max_rel_l1'],4)}` ≤1e-5；正式 6 进程 576 张，最大恢复/闭合相对 L1 `{g(max_restore_jobs,4)}` ≤1e-5；2 pilot + 6 jobs 共 8 次恢复回放（每进程 2 个检查数组），加上 96+576 张主渲染共 680 次新增 256 spp 渲染。")
    A("")

    A("## 直接回答两个问题\n")
    A(f"1. **背景独立拟合是否胜过未改灯与共用系数？** 主检验 `shell_gray` 未通过背景层，最终分支 `{decision['branch']}`。相对未改灯，留出背景损失下降 `{pct(arms_info[PRIMARY]['relative_drop'],3)}`（95%CI `[{pct(arms_info[PRIMARY]['relative_ci'][0],3)}, {pct(arms_info[PRIMARY]['relative_ci'][1],3)}]`），点估计为负且区间跨 0，远未达到 ≥1% 门槛；相对两灯共用系数，额外下降 `{pct(arms_info[PRIMARY]['drop_vs_tied'],3)}`（95%CI `[{pct(arms_info[PRIMARY]['drop_vs_tied_ci'][0],3)}, {pct(arms_info[PRIMARY]['drop_vs_tied_ci'][1],3)}]`），仅约 0.013 个百分点且整体判据仍不通过。各灯相对下降 J `{pct(arms_info[PRIMARY]['relative_by_lamp'][0],3)}` / U `{pct(arms_info[PRIMARY]['relative_by_lamp'][1],3)}`，仅 `{arms_info[PRIMARY]['better_groups']}/4` 旋转组改善（要求 ≥3）。因此背景层不支持 `shell_gray` 独立校准。")
    A("2. **这种改善是否在两个几何上都传到物体前景？** 前景诊断层在两几何均显示大幅下降：`shell_gray` 的 Q(L) 相对原灯下降 J `86.78% [64.81%,94.29%]`、U `86.79% [64.79%,94.31%]`，相对共用系数额外下降 `84.28%/84.30%`，`|a_L|` 下降 `67.90%/67.88%`，两几何 `seeds_positive=true`、`passes=true`（`transfer_both=true`）；但背景层未通过，不能把该前景变化归因于经背景验证的校准系数，最终 `mechanism_supported=false`、`quality_claim=false`。")
    A("- 关键区分：上述前景层显示的是“把背景拟合的各灯壳层增益施到壳层后，固定材质换灯项大幅缩小”，同时原配优势也从 `1.164/1.178 dB` 降到 `0.203/0.221 dB`，κ 从 `0.745/0.745` 降到 `0.362/0.365`；这不能证明真实折射率/材质被恢复，也不能绕过背景层的失败。")
    A("")

    A("## 1　§5.21 历史复核：单系数/RGB 分解与口径（实测归档复算）\n")
    rows = []
    for x in hist:
        rows.append([x["geometry"], g(x["C"], 7), f"{g(x['C_gray'],7)} ({100*x['gray_fraction']:.4f}%)",
                     f"{g(x['C_rgb'],7)} ({100*x['rgb_fraction']:.4f}%)", f"{x['extra_pp']:+.4f} pp",
                     f"{x['L']:+.6f}", f"{100*x['LL_gray_fraction']:.4f}%", f"{100*x['MM_gray_fraction']:.4f}%",
                     g(x["kappa"], 6), g(x["matched_db"], 6), f"{x['D_error']:.2e}"])
    A(md_table(["几何", "C", "C_gray (占 C)", "C_rgb (占 C)", "RGB-gray 增量", "L", "Q(L) 单系数覆盖", "Q(M) 单系数覆盖", "κ", "原配优势 dB", "D 闭合误差"], rows))
    A(f"\n- 逐种子历史值（reference522.json）：J 几何 gray_fraction `{', '.join('%.4f%%'%(100*moments_hist[f'{s}_J']['gray_fraction']) for s in SEEDS)}`，rgb_fraction `{', '.join('%.4f%%'%(100*moments_hist[f'{s}_J']['rgb_fraction']) for s in SEEDS)}`；U 几何 gray_fraction `{', '.join('%.4f%%'%(100*moments_hist[f'{s}_U']['gray_fraction']) for s in SEEDS)}`，rgb_fraction `{', '.join('%.4f%%'%(100*moments_hist[f'{s}_U']['rgb_fraction']) for s in SEEDS)}`。")
    A("- 口径核实：§5.21 的 cross 是两抽样交叉乘积在像素与 RGB 上的均值，不是未归一化平方和；12 个正式进程 wall 合计 `2,947.248 s`（不乘 12）。`--arrays` 在本机读取旧工作区 192 份正式 NPZ，核对哈希、全部旧逐帧统计和分组结论；旧 18 个 NPY 投影与 6 份 G 表只读。")
    A("- **历史结果与新增结果分开**：§5.21 的 3 通道逐种子投影约 `98.16%/98.53%`；本轮 §5.21 复核的跨种子单系数投影为 `97.5674%/97.9256%`，RGB 三通道为 `98.1585%/98.5278%`（差异来自先按种子投影的历史口径），单系数对 Q(L)/Q(M) 覆盖约 `79.38%/79.26%` 与 `73.39%/73.46%`，不能解释为恢复 PSNR 或光功率。")
    A("")

    A("## 2　背景层：独立估计与共用系数对照（全部训练背景，无前景拟合）\n")
    A("说明：每折留出一个完整旋转组，用其余 12 帧拟合并在留出 4 帧评估；bootstrap 为 4 旋转组内 4 相机有放回抽样 10,000 次、RNG 522，并逐次重拟合。异常重采样为越出 [0.5,2] 或 a≤1e-12 的 bootstrap 重采样数；`drop_vs_tied` 是相对两灯共用系数的额外背景损失下降。主臂为 `shell_gray`，其余只作诊断。\n")
    bg_rows = []
    for t in arm_bg:
        bg_rows.append([
            t["arm"], ci_pct2(t["relative_drop"], t["relative_ci"]),
            ci_pct2(t["drop_vs_tied"], t["drop_vs_tied_ci"]),
            " / ".join(pct(v) for v in t["relative_by_lamp"]),
            f"{t['better_groups']}/4", t["bootstrap_bad"], t["bootstrap_bad_den"],
            t["clean"], t["bg_supported"], t["all_folds_valid"],
        ])
    A(md_table(["模式", "相对原灯背景损失下降 [95%CI]", "相对共用系数额外下降 [95%CI]",
                "分灯 J / U", "改善组", "异常重采样", "无效分母", "clean", "背景通过", "各折合法"], bg_rows))
    A("\n主臂 `shell_gray` 逐折增益、U/J 比值、共用系数及留出损失：\n")
    fold_rows = []
    for f in folds:
        fold_rows.append([
            f"{f['fold']} ({f['rotation']}°)", g(f["J"], 6), g(f["U"], 6), g(f["U_over_J"], 6),
            g(f["tied"], 6),
            f"{g(f['loss0'][0],6)} / {g(f['loss0'][1],6)}",
            f"{g(f['loss1'][0],6)} / {g(f['loss1'][1],6)}",
            f"{g(f['tied_loss'][0],6)} / {g(f['tied_loss'][1],6)}",
        ])
    A(md_table(["留出组", "J 增益", "U 增益", "U/J", "共用增益", "原灯留出损失 J/U",
                "校准后留出损失 J/U", "共用系数留出损失 J/U"], fold_rows))
    p = arms_info[PRIMARY]
    A(f"\n- 主臂全 16 帧诊断增益（非留出）：J `{', '.join(g(v,6) for v in p['all16_diagnostic_only'][0])}`，U `{', '.join(g(v,6) for v in p['all16_diagnostic_only'][1])}`；全折无界原始增益有效（`valid_full={p['valid_full']}`），bootstrap 异常重采样 `{p['bootstrap_bad']}`（无效分母 `{p['bootstrap_bad_den']}`）。")
    A(f"- 共同亮度 vs 灯间相对尺度：主臂共同/tied 增益四折为 `{', '.join(g(f['tied'],4) for f in folds)}`，分灯 J 为 `{', '.join(g(f['J'],4) for f in folds)}`，U 为 `{', '.join(g(f['U'],4) for f in folds)}`；U/J 比 `{', '.join(g(f['U_over_J'],4) for f in folds)}`（约 7.7%–9.8%）。共用与 J 增益均低于 1，U 增益在 0.942–1.024 之间且 U/J>1；但留出背景损失相对原灯平均下降仅 `{pct(p['relative_drop'],4)}`，说明分灯相对尺度在背景层没有换来可靠的留出损失增益。")
    A(f"- 诊断对照：`shell_rgb` 留出背景损失相对原灯 `{pct(arms_info['shell_rgb']['relative_drop'],4)}`（CI `[{pct(arms_info['shell_rgb']['relative_ci'][0],3)}, {pct(arms_info['shell_rgb']['relative_ci'][1],3)}]`），同样 `bg_supported=false`；`all_gray`/`all_rgb` 的增益撞到 [0.5,2] 下界（异常重采样 `{arms_info['all_gray']['bootstrap_bad']}/{arms_info['all_rgb']['bootstrap_bad']}`，`clean=false`，`all_folds_valid=false`），不可用于归因。")
    A("")

    A("## 3　固定材质前景层：两几何 × 三种子（主臂 `shell_gray`）\n")
    A("说明：每行是同一固定接收几何内的种子；`a_L` 是 L 向观测前景 GT 的单系数投影系数（负有符号，表列绝对值变化），`Q(L)` 是两次抽样 L 的平均内积，κ 为 `C/(Q(L)+Q(M))`，原配优势为 `(PSNR_JJ+PSNR_UU−PSNR_UJ−PSNR_JU)/2`。换灯列均为前景 sRGB 诊断 ΔPSNR：J 材质=`UJ−JJ`，U 材质=`UU−JU`，原生=`U0−J0`（dB）；所有均为固定材质的前后对照，不能解释为真实光功率。\n")
    rows = []
    for r in per_seed:
        rows.append([
            r["geometry"], r["seed"],
            f"{g(r['QL_before'],5)} → {g(r['QL_after'],5)} ({pct(r['QL_drop'],1)})",
            f"{g(abs(r['a_before']),5)} → {g(abs(r['a_after']),5)} ({pct(r['abs_a_drop'],1)})",
            f"{g(r['kappa_before'],4)} → {g(r['kappa_after'],4)}",
            f"{r['matched_before']:.4f} → {r['matched_after']:.4f}",
            f"{r['light_J_before']:+.3f} → {r['light_J_after']:+.3f}",
            f"{r['light_U_before']:+.3f} → {r['light_U_after']:+.3f}",
            f"{r['native_before']:+.3f} → {r['native_after']:+.3f}",
        ])
    A(md_table(["几何", "种子", "Q(L) 原→校准 (下降)", "|a_L| 原→校准 (下降)", "κ 原→校准",
                "原配优势 dB 原→校准", "换灯 J 材质", "换灯 U 材质", "原生 U0−J0"], rows))
    A(f"\n- 主臂汇总：J 几何 Q(L) 下降 `{pct(scores['foreground'][PRIMARY]['J']['pooled']['LL_drop'],2)}`（95%CI `[{pct(scores['foreground'][PRIMARY]['J']['pooled']['LL_ci'][0],2)}, {pct(scores['foreground'][PRIMARY]['J']['pooled']['LL_ci'][1],2)}]`），相对共用下降 `{pct(scores['foreground'][PRIMARY]['J']['pooled']['drop_vs_tied'],2)}`，`seeds_positive={scores['foreground'][PRIMARY]['J']['seeds_positive']}`；U 几何 Q(L) 下降 `{pct(scores['foreground'][PRIMARY]['U']['pooled']['LL_drop'],2)}`（CI `[{pct(scores['foreground'][PRIMARY]['U']['pooled']['LL_ci'][0],2)}, {pct(scores['foreground'][PRIMARY]['U']['pooled']['LL_ci'][1],2)}]`），相对共用下降 `{pct(scores['foreground'][PRIMARY]['U']['pooled']['drop_vs_tied'],2)}`，`seeds_positive={scores['foreground'][PRIMARY]['U']['seeds_positive']}`。两几何种子均满足分别优于原灯与共用增益。")
    A("\n### 对照臂（仅诊断，不作主结论）\n")
    ctrl_rows = []
    for c in control:
        ctrl_rows.append([
            c["arm"], c["geometry"], ci_pct2(c["QL_drop"], c["QL_ci"]),
            ci_pct2(c["drop_vs_tied"], c["drop_vs_tied_ci"]),
            f"{c['abs_a_drop']*100:.2f}% `[{c['axis_ci'][0]*100:.2f}%, {c['axis_ci'][1]*100:.2f}%]`",
            f"{c['kappa_before']:.3f} → {c['kappa_after']:.3f}",
            f"{c['matched_before']:.3f} → {c['matched_after']:.3f}",
            f"{c['seeds_positive']} / {c['passes']}",
            f"{c['light_J_before']:+.2f}→{c['light_J_after']:+.2f} / {c['light_U_before']:+.2f}→{c['light_U_after']:+.2f}",
        ])
    A(md_table(["模式", "几何", "Q(L) 下降 [95%CI]", "相对共用 [95%CI]", "|a_L| 下降 [95%CI]",
                "κ 原→修", "原配优势 dB 原→修", "种子均降/通过", "换灯 J材质 / U材质 (dB)"], ctrl_rows))
    A("\n- `shell_rgb` 前景转移也 pass，但其背景未通过且不作为主臂；`all_gray`/`all_rgb` 把整灯图像缩放，`all16`/四折增益为边界 0.5 或异常，前景相对共用下降为 0（未优于共用系数），`seeds_positive=false`，仅作为失败对照列出。")
    A("\n### 主臂 `shell_gray` 前后诊断 PSNR / MAE（固定前景像素，sRGB；非官方全图降噪 PSNR）\n")
    psnr_rows = []
    for geom in GEO:
        for m in ("JJ", "UJ", "JU", "UU", "J0", "U0"):
            a = scores["baseline"][geom]["means"][m]
            b = scores["calibrated"][geom][PRIMARY]["means"][m]
            psnr_rows.append([geom, m, f"{a['psnr']:.5f} → {b['psnr']:.5f}", f"{a['mae']:.6f} → {b['mae']:.6f}"])
    A(md_table(["几何", "灯·材质", "PSNR 前后 dB", "MAE 前后"], psnr_rows))
    A("")

    A("## 4　判定、未通过项与边界\n")
    A(f"- **唯一判定**：`{decision}`。按锁定顺序：`clean=true`，但背景层 `bg_supported=false`，故为 `no_reliable_background_gain`；`full_training_allowed=false`、`quality_claim=false`、`model_selected=false`。")
    A("- **背景层未通过项**：主臂相对未改灯背景损失下降为负且 95%CI 跨 0（要求 ≥1% 且下界>0）；仅 `2/4` 旋转组改善（要求 ≥3）；相对共用系数虽点估计和 CI 下界为正（`+0.013%`，CI `[+0.002%, +0.151%]`），不能挽回前述不通过。`all_gray`/`all_rgb` 还有 `clean=false`、增益撞边界和大量 bootstrap 异常（`9905`/`9938`）。")
    A("- **前景层通过但不可误读**：主臂 `Q(L)` 下降、相对共用下降、`|a_L|` 下降及逐种子正向均通过；但这只是固定端点、固定材质投影下的条件性诊断。两灯差异变小也可由共同偏移造成，不能当作恢复真实材质或光照的证据；κ 和原配优势同时大幅缩小，提示诊断拟合结构发生变化。")
    A("- **明确不能回答的问题**：本轮只在已有训练图/端点/四个固定旋转组上检验背景能否锚定相对尺度，不能回答未见测试视角、XML 重光照、官方全图降噪 PSNR、重新拟合/再训练材质、完整 320 步训练收益、端到端无 NeRF 或优于 NeRF；没有用前景 GT 拟合任何系数，没有训练/重灯/重光照/新 checkpoint，也没有把历史投影系数用于新校正。")
    A("- **机制假设**：背景层失败说明用零 shell 线性化后的背景独立估计，在这组端点上没有找到可复现的 held-out shell 增益；即使前景 Q(L) 大幅变化，也不能据此声称背景校准有效或建立了因果机制。")
    A("")

    A("## 5　运行、守卫、计时、磁盘与资产\n")
    A(f"- 先导 `ok={pilot['ok']}`：{pilot['n_renders']} 张（2 渲染进程×4 帧×3 材质×2 抽样×2 变体[零 shell + 已知缩放检查]），闭合最大相对 L1 `{g(pilot['max_rel_l1'],4)}`，近灯一致性最大 `{g(max(pilot['near_agreement']) if pilot['near_agreement'] else 0.0,4)}`，恢复回放 `{pilot['n_restore']}` 次最大 `{g(pilot['max_restore'],4)}`；`gs_calls={pilot['gs_calls']}`，`neural_calls={pilot['neural_calls']}`。")
    A(f"- 正式 `verify522.ok={verify['ok']}`：{verify['n_renders']} 张（6 进程×16 帧×3 材质×2 抽样），`n_restore={verify['n_restore']}`，恢复/闭合最大相对 L1 `{g(max_restore_jobs,4)}`，先导重叠 16 项最大 `{g(max(verify['pilot_agreement']),4)}`；`gs_calls={verify['gs_calls']}`，`neural_calls={verify['neural_calls']}`。合计 8 个正式/先导进程均 guard=train、未 block、restored=true；合计 680 次新增 256 spp 渲染（576+96+8 恢复）。")
    A(f"- 全部帧覆盖均值 `{g(render_inventory['coverage_mean'],5)}`、最低 `{g(render_inventory['coverage_min'],5)}`，查表误差最大 `{g(render_inventory['lookup_max'],3)}`；目标覆盖/查表门槛均满足。")
    A(f"- 耗时：8 个进程 wall 合计 `{process_summary['wall_sum_s']:.3f} s = {process_summary['wall_sum_h']:.4f} h`（pilot 2 个 `{process_summary['pilot']['wall_s']:.3f} s`；正式 jobs 6 个 `{process_summary['jobs']['wall_s']:.3f} s`）；首进程开始至末进程结束 span `{process_summary['span_s']:.3f} s = {process_summary['span_min']:.3f} min`；计划锁定至末进程结束 `{process_summary['plan_to_last_finish_s']:.3f} s = {process_summary['plan_to_last_finish_min']:.3f} min`。逐帧 wall 合计 `{render_inventory['frame_wall_s']:.3f} s`（含启动/投影/验证另计）。")
    A(f"- 磁盘：工作盘 `E:/projPaperNew_522` 约 `{disk['work_bytes']/2**30:.3f} GiB`（{disk['work_entries']['npz']} 个 NPZ、{disk['work_entries']['log']} 个进程日志）；结果目录报告前 `{disk['R_bytes_before_report']/2**20:.3f} MiB`；写报告后 E 盘剩余 `{disk['E_free_gib']:.2f} GiB`、D 盘剩余 `{disk['D_free_gib']:.2f} GiB`。")
    A(f"- 资产哈希：包 9/9，§5.21 manifest 41 文件/1,152 图和旧 NPY/G/端点校验通过，§5.22 `manifest522` {len(manifest['files'])} 个文件逐一哈希通过，判定前/后旧资产 `check_assets` 通过；`gains522.json` 与工作盘副本和 `scores522` `gain_lock` 一致；完整校验见 `report_verify522.json`、`report_manifest522.json` 与 `verify522/` 日志（不漏报任何不通过项）。")
    A("- 技术兼容/失败处理：无技术故障重试、无失败进程，锁定代码、输入、判据和实验设计未改；不删除工作盘历史资产。")
    A("")

    A("## 复跑命令\n")
    A("```bash\ncd D:/projPaperNew\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_22/test522.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_22/audit522.py --repo . --arrays\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_22/run522.py plan --repo . --work E:/projPaperNew_522\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_22/run522.py pilot --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_22/run522.py all --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_22/score522.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_22/report522.py --repo .\n```\n")
    A("- 仅轻量重放：`PYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_22/score522.py --repo . --thin`；完整像素重放需保留旧 `E:/projPaperNew_521` 与新 `E:/projPaperNew_522` 工作盘。\n")

    section = "\n".join(L) + "\n"
    docs_path = REPO / "docs" / "RESULTS.md"
    docs = docs_path.read_text(encoding="utf-8")
    marker = "# §5.22"
    idx = docs.find(marker)
    base_docs = docs if idx < 0 else docs[:idx]
    write_lf(docs_path, base_docs.rstrip("\n") + "\n\n" + section)
    write_lf(OUT / "docs_RESULTS_5_22.md", section)
    write_lf(OUT / "SUMMARY.md", section)

    # ---- report manifest and backup ----
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest522.json"
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p != manifest_path)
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
        "stage": "5.22", "utc": utcnow(), "base": plan["base"], "plan_sha256": ph,
        "scores_sha256": sha(OUT / "scores522.json"),
        "gains_sha256": sha(OUT / "gains522.json"),
        "manifest522_sha256": sha(OUT / "manifest522.json"),
        "package_checks": pkg_checks,
        "decision": decision,
        "report_files": report_files, "backup_root": str(backup_root),
        "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(docs_path),
                         "section_sha256": sha(OUT / "docs_RESULTS_5_22.md")},
    }
    save_json(manifest_path, report)
    shutil.copy2(str(manifest_path), str(backup_root / "report_manifest522.json"))
    if sha(backup_root / "report_manifest522.json") != sha(manifest_path):
        raise AssertionError("manifest backup")
    print(json.dumps({
        "ok": True, "summary": str(OUT / "SUMMARY.md"),
        "report_manifest": str(manifest_path),
        "report_manifest_sha256": sha(manifest_path),
        "docs_sha256": sha(docs_path),
        "report_files": len(report_files), "decision": decision,
        "process_wall_sum_s": process_summary["wall_sum_s"],
        "process_span_s": process_summary["span_s"],
        "plan_to_last_finish_s": process_summary["plan_to_last_finish_s"],
        "backup_root": str(backup_root),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
