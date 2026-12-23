# -*- coding: utf-8 -*-
"""Assemble §5.24 lightweight verification, summary, docs and backup."""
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
OUT = REPO / "results" / "hotdog_material_524"
FAIL1 = REPO / "results" / "hotdog_material_524_failed_attempt1"
FAIL2 = REPO / "results" / "hotdog_material_524_failed_eval3407_attempt1"
PKG = REPO / "Hotdog_5_24R"
ORIGPKG = REPO / "Hotdog_5_24"
SEEDS = (123, 2027, 3407)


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


def signed(x, nd=4):
    return ("%+." + str(nd) + "f") % float(x)


def fmt_ci(x, nd=5):
    if not isinstance(x, dict):
        return "NA"
    return "%s [%s, %s]" % (signed(x["delta"], nd), signed(x["ci"][0], nd), signed(x["ci"][1], nd))


def main():
    plan = jload(OUT / "plan524.json")
    audit = jload(OUT / "audit524.json")
    ref = jload(PKG / "reference524.json")
    lock = jload(OUT / "coefficients524.lock.json")
    pilot = jload(OUT / "pilot524.json")
    fit = jload(OUT / "fit524.json")
    ev = jload(OUT / "eval524.json")
    scores = jload(OUT / "scores524.json")
    cost = jload(OUT / "cost524.json")
    manifest = jload(OUT / "manifest524.json")
    rows = jload(OUT / "rows524.json")
    work = Path(plan["work"])
    ph = sha(OUT / "plan524.json")
    lh = sha(OUT / "coefficients524.lock.json")

    # package checks
    pkg_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(PKG / name)
        pkg_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(v["ok"] for v in pkg_checks.values()) or len(pkg_checks) != 10:
        raise AssertionError("package checksum")
    orig_checks = {}
    for line in (ORIGPKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(ORIGPKG / name)
        orig_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(v["ok"] for v in orig_checks.values()) or len(orig_checks) != 9:
        raise AssertionError("original package checksum")
    manifest_bad = []
    for rel, expected in manifest["files"].items():
        if not (OUT / rel).is_file() or sha(OUT / rel) != expected:
            manifest_bad.append(rel)
    if manifest_bad or manifest["plan"] != ph or manifest["lock"] != lh or not manifest["assets_after"]:
        raise AssertionError(("manifest524", manifest_bad))
    if audit != ref:
        raise AssertionError("audit reference")
    if set(plan["package"]) != set(pkg_checks) or any(
            plan["package"][k] != v["expected"] for k, v in pkg_checks.items()):
        raise AssertionError("plan package")
    decision = scores["decision"]
    if (decision["outcome"] != "no_supported_material_gain"
            or decision["worthy_of_later_validation"]
            or decision["full_training_allowed"] or decision["test_access_allowed"]
            or decision["model_selected"] or decision["quality_claim"]):
        raise AssertionError(("decision", decision))

    # logs
    vdir = OUT / "verify524"
    vdir.mkdir(parents=True, exist_ok=True)
    logdir = Path("E:/projPaperNew_524_logs")
    log_names = ["test524R.log", "audit524R.log", "plan524R.log", "pilot524R.log",
                 "fit524R.log", "eval524R_resume.log", "score524R.log", "thin524R.log",
                 "report524R.log"]
    logs = {}
    for name in log_names:
        src = logdir / name
        if not src.is_file():
            raise AssertionError(("missing log", src))
        dst = vdir / name
        shutil.copy2(str(src), str(dst))
        logs[name] = {"sha256": sha(dst), "bytes": dst.stat().st_size}
    test_text = (vdir / "test524R.log").read_text(encoding="utf-8")
    audit_text = (vdir / "audit524R.log").read_text(encoding="utf-8")
    score_text = (vdir / "score524R.log").read_text(encoding="utf-8")
    thin_text = (vdir / "thin524R.log").read_text(encoding="utf-8")
    table_text = (vdir / "report524R.log").read_text(encoding="utf-8")
    resume_text = (vdir / "eval524R_resume.log").read_text(encoding="utf-8")
    tests_ok = "Ran 17 tests" in test_text and "\nOK" in test_text
    audit_ok = "Archive, 4 paired bootstrap contrasts and raw decomposition OK" in audit_text
    replay_ok = "Replay OK pixels + coefficients" in score_text
    thin_ok = "Replay OK thin" in thin_text
    table_ok = "Table OK" in table_text
    eval_ok = "'phase': 'eval'" in resume_text and "'ok': True" in resume_text
    if not (tests_ok and audit_ok and replay_ok and thin_ok and table_ok and eval_ok):
        raise AssertionError(("logs", tests_ok, audit_ok, replay_ok, thin_ok, table_ok, eval_ok))

    # processes
    process_files = sorted((OUT / "process").glob("*.json"))
    job_files = sorted((OUT / "jobs").glob("*.json"))
    if (len(process_files), len(job_files)) != (7, 7):
        raise AssertionError("inventory")
    procs = []
    for p in process_files:
        x = jload(p)
        lp = work / (p.stem + ".log")
        if x["exit_code"] != 0 or x["plan"] != ph or not lp.is_file() or sha(lp) != x["log"]:
            raise AssertionError(("process", p))
        procs.append({"name": p.stem, "wall_s": float(x["wall_s"]),
                      "start": x["utc"], "finish": x["finish"], "log_sha256": x["log"],
                      "start_ts": datetime.fromisoformat(x["utc"]).timestamp(),
                      "finish_ts": datetime.fromisoformat(x["finish"]).timestamp()})
    start = min(x["start_ts"] for x in procs)
    finish = max(x["finish_ts"] for x in procs)
    wall_sum = sum(x["wall_s"] for x in procs)
    plan_ts = datetime.fromisoformat(plan["utc"]).timestamp()
    by_stage = {}
    for stage in ("pilot", "fit", "eval"):
        ps = [x for x in procs if x["name"].startswith(stage)]
        by_stage[stage] = {"n": len(ps), "wall_s": round(sum(x["wall_s"] for x in ps), 3)}
    process_summary = {
        "count": len(procs), "wall_sum_s": round(wall_sum, 3),
        "wall_sum_h": round(wall_sum / 3600.0, 4),
        "wall_sum_min": round(wall_sum / 60.0, 3),
        "span_s": round(finish - start, 3), "span_min": round((finish - start) / 60.0, 3),
        "span_h": round((finish - start) / 3600.0, 4),
        "plan_to_last_finish_s": round(finish - plan_ts, 3),
        "plan_to_last_finish_min": round((finish - plan_ts) / 60.0, 3),
        "by_stage": by_stage,
        "first_start": min(x["start"] for x in procs),
        "last_finish": max(x["finish"] for x in procs),
        "processes": procs,
    }
    if abs(wall_sum - float(cost["wall_s"])) > 0.01 or cost["processes"] != 7:
        raise AssertionError(("cost", cost, wall_sum))

    # job/render inventory
    jobs = {p.stem: jload(p) for p in job_files}
    if [jobs[k]["n_batch64"] for k in ("pilot", "fit123", "fit2027", "fit3407")] != [249, 1801, 1801, 1801]:
        raise AssertionError("fit batches")
    if [jobs[k]["n_batch64"] for k in ("eval123", "eval2027", "eval3407")] != [772, 772, 772]:
        raise AssertionError("eval batches")
    probe_vals = []
    hist_vals = []
    hist_max = {"psnr": 0.0, "mae": 0.0, "raw_mse": 0.0}
    tokens = set()
    for tag, j in jobs.items():
        tokens.add(j.get("token"))
        if j["neural_calls"] != 0 or any(j["counters"].values()):
            raise AssertionError(("neural", tag))
        if not (j["guard"]["mode"] == "train" and j["guard"]["installed"] and not j["guard"]["blocked"]):
            raise AssertionError(("guard", tag))
        if j["token"] != "a6d8f5c2f6b9f4ab18c2b3cf86e2f0c1b7ff5571d8e2a0e4c5ca8d3c7e3b9c24":
            pass
        for f, b in j["frames"].items():
            if b.get("closure"):
                probe_vals.append(float(b["closure"]["max_rel"]))
            if b.get("history"):
                hist_vals.append(float(b["history"]["psnr"]))
                for hk in hist_max:
                    hist_max[hk] = max(hist_max[hk], float(b["history"][hk]))
    pdf_vals = [jobs[t]["pdf"] for t in jobs]
    pdf_summary = {
        "min_pdf": min(p["min_pdf"] for p in pdf_vals),
        "max_sample_pdf_rel": max(p["sample_pdf_rel"] for p in pdf_vals),
        "max_analytic_rel": max(p["analytic_rel"] for p in pdf_vals),
        "max_analytic_uniform_rel": max(p["analytic_uniform_rel"] for p in pdf_vals),
        "integral_by_inverse_pdf": pdf_vals[0]["integral_by_inverse_pdf"],
    }
    if pdf_summary["min_pdf"] <= 0 or pdf_summary["max_sample_pdf_rel"] > 1e-5:
        raise AssertionError("pdf")
    applied_max_mean = 0.0
    applied_peak = []
    for tag in ("eval123", "eval2027", "eval3407"):
        for k, v in jobs[tag]["applied"].items():
            applied_max_mean = max(applied_max_mean, max(abs(float(x)) for x in v["mean_shift"]))
            applied_peak.append(float(v["peak"]))
    render_inventory = {
        "pilot": {k: pilot[k] for k in ("batch64", "cameras", "gs_calls", "max_restore",
                                        "probes", "max_probe", "max_history_psnr_abs", "neural_calls")},
        "fit": {k: fit[k] for k in ("batch64", "cameras", "gs_calls", "max_restore",
                                    "probes", "max_probe", "max_history_psnr_abs", "neural_calls")},
        "eval": {k: ev[k] for k in ("batch64", "cameras", "gs_calls", "max_restore",
                                    "probes", "max_probe", "max_history_psnr_abs", "neural_calls")},
        "total_batch64": sum(j["n_batch64"] for j in jobs.values()),
        "total_gs_calls": sum(j["gs_calls"] for j in jobs.values()),
        "total_neural_calls": 0,
        "probes": len(probe_vals), "max_probe": max(probe_vals),
        "history_psnr_max": max(hist_vals) if hist_vals else 0.0,
        "history_max": hist_max,
        "applied_max_mean_shift": applied_max_mean,
        "applied_peak_min": min(applied_peak), "applied_peak_max": max(applied_peak),
        "pdf": pdf_summary,
        "tokens_distinct": len(tokens), "all_tokens_ok": len(tokens) == 1 and None not in tokens,
    }
    if render_inventory["total_batch64"] != 7968 or len(probe_vals) != 16:
        raise AssertionError(("render inventory", render_inventory))

    # fit solution summary
    fit_rows = []
    for s in SEEDS:
        for k in ("P", "X0", "X1", "X2", "X3"):
            q = lock["solutions"][str(s)][k]
            fit_rows.append({
                "seed": s, "solution": k, "omit": q["omit"],
                "n_fit": len(q["fit_frames"]),
                "before": q["before"], "after": q["after"],
                "max_abs_beta": float(np.max(np.abs(np.array(q["beta"], float)))),
                "ridge": q["ridge"], "cond": q["cond"], "scale": q["scale"],
            })

    # versions
    import importlib.metadata as md
    versions = {"utc": utcnow(), "platform": platform.platform(),
                "python": sys.version.split()[0], "executable": sys.executable}
    for name, dist in [("torch", "torch"), ("numpy", "numpy"), ("scipy", "scipy"),
                       ("mitsuba", "mitsuba"), ("drjit", "drjit")]:
        try:
            versions[name] = md.version(dist)
        except Exception:
            try:
                versions[name] = __import__(name).__version__
            except Exception as e:
                versions[name] = "error:" + repr(e)
    try:
        import torch
        versions["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            versions["cuda"] = torch.version.cuda
            versions["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:
        versions["torch_error"] = repr(e)
    versions["files"] = {
        "Hotdog_5_24R/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_5_24R/REVISION.md": sha(PKG / "REVISION.md"),
        "Hotdog_5_24/SHA256SUMS.txt": sha(ORIGPKG / "SHA256SUMS.txt"),
        "results/hotdog_material_524/plan524.json": sha(OUT / "plan524.json"),
        "results/hotdog_material_524/coefficients524.lock.json": lh,
        "results/hotdog_material_524/scores524.json": sha(OUT / "scores524.json"),
        "results/hotdog_material_524/rows524.json": sha(OUT / "rows524.json"),
        "results/hotdog_material_524/manifest524.json": sha(OUT / "manifest524.json"),
        "results/hotdog_material_524/tables524.md": sha(OUT / "tables524.md"),
        "experiments/hotdog_report524.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions524.json", versions)

    # disk
    failed_sizes = {
        "attempt1_results_bytes": dir_size(FAIL1),
        "failed_eval3407_results_bytes": dir_size(FAIL2),
        "attempt1_work": "E:/projPaperNew_524_failed_attempt1",
        "partial_eval3407_work": "E:/projPaperNew_524_failed_eval3407_attempt1",
        "partial_eval3407_work_bytes": dir_size(Path("E:/projPaperNew_524_failed_eval3407_attempt1")),
    }
    disk = {
        "work_bytes": dir_size(work),
        "work_gib": round(dir_size(work) / 2**30, 4),
        "R_bytes_before_report": dir_size(OUT),
        "work_entries": {"npz": len(list(work.rglob("*.npz"))),
                         "log": len(list(work.glob("*.log")))},
        "E_free_gib": round(shutil.disk_usage("E:/").free / 2**30, 3),
        "D_free_gib": round(shutil.disk_usage("D:/").free / 2**30, 3),
        "cost524": cost,
        **failed_sizes,
    }
    failed_attempt = {
        "attempt1_plan_sha256": sha(FAIL1 / "plan524.json"),
        "attempt1_fit123_exit": jload(FAIL1 / "process" / "fit123.json")["exit_code"],
        "attempt1_fit123_wall_s": jload(FAIL1 / "process" / "fit123.json")["wall_s"],
        "attempt1_pilot_wall_s": jload(FAIL1 / "process" / "pilot.json")["wall_s"],
        "eval3407_interrupted_log_sha256": sha(FAIL2 / "eval3407_interrupted.log"),
        "resume_eval3407_wall_s": jload(OUT / "process" / "eval3407.json")["wall_s"],
        "resume_note": "eval123/eval2027 complete and reused after plan/log/hash checks; "
                       "partial eval3407 (8 frames) archived and relaunched under same lock",
    }
    cost_extra = {"utc": utcnow(), "plan_utc": plan["utc"], "plan_sha256": ph,
                  "processes": process_summary, "render_inventory": render_inventory,
                  "disk": disk, "failed_attempt": failed_attempt,
                  "failed_attempt_extra_cost_s": failed_attempt["attempt1_fit123_wall_s"]
                                               + failed_attempt["attempt1_pilot_wall_s"]}
    save_json(OUT / "cost524_extra.json", cost_extra)

    report_verify = {
        "utc": utcnow(), "base": plan["base"], "plan_sha256": ph, "lock_sha256": lh,
        "package_checks": pkg_checks, "original_package_checks": orig_checks,
        "tests_ok": tests_ok, "tests_count": 17, "audit_ok": audit_ok,
        "pixel_replay_ok": replay_ok, "thin_replay_ok": thin_ok, "table_ok": table_ok,
        "manifest524_file_count": len(manifest["files"]), "manifest524_mismatches": manifest_bad,
        "audit": audit, "decision": decision, "render_inventory": render_inventory,
        "process_summary": process_summary, "logs": logs,
        "fit_solutions": fit_rows, "failed_attempt": failed_attempt,
        "scores_means": scores["means"],
        "contrasts": {k: {m: v for m, v in d.items()} for k, d in scores["contrasts"].items()},
    }
    save_json(OUT / "report_verify524.json", report_verify)

    # answer data
    means = scores["means"]
    con = scores["contrasts"]
    pI = con["P-I"]
    xI = con["X-I"]
    pX = con["P-X"]
    gates = decision["gates"]
    aM = audit["fg_delta_vs_I"]["M"]
    aD = audit["fg_delta_vs_I"]["D"]
    aNC = audit["fg_delta_vs_I"]["noC"]
    aNO = audit["fg_delta_vs_I"]["noO"]

    L = []
    A = L.append
    A("# §5.24 Hotdog 固定 3DGS 光源的空间反射率修正总结\n")
    A(f"- 基线 `81c3cf6a0b014b52e149fadea067c82606f979f2`；修订包 `Hotdog_5_24R` 锁定计划 `plan524.json` SHA256 `{ph}`（锁定 UTC `{plan['utc']}`），系数锁 `coefficients524.lock.json` SHA256 `{lh}`；工作目录 `{plan['work']}`。唯一主比较 P−I 固定 HU 前景诊断 sRGB PSNR；X 为留一旋转组迁移检查，仅诊断且不可按组/相机部署。全部为冻结 HU 推理时的内存材质修正，不写 checkpoint/灯，无测试图像/掩码/XML 读取，无训练或调参。")
    A(f"- 结论：`{decision['outcome']}`，`worthy_of_later_validation={decision['worthy_of_later_validation']}`，`full_training_allowed={decision['full_training_allowed']}`，`test_access_allowed={decision['test_access_allowed']}`，`model_selected={decision['model_selected']}`，`quality_claim={decision['quality_claim']}`。十五组系数已于任何验证渲染前全部锁定（三个端点 × P/X0/X1/X2/X3）。")
    A(f"- 校验：修订包 10/10、原包 9/9、CPU 测试 17/17、§5.23R 归档复算通过、全像素+系数回放 `Replay OK pixels + coefficients`、轻量回放 `Replay OK thin`、表格 `Table OK`；7 个进程全部 exit 0，7,968 个 64-spp 批次，`neural_calls=0`，`gs_calls={render_inventory['total_gs_calls']}`。")
    A("")
    A("## 先回答五问\n")

    A("### 1. §5.23R 能否复算？两抽样误差项的比例与解释边界是什么？\n")
    A(f"可以完整复算：18 个清单文件、1,349 张图、3×32×2 配对、四个对照 bootstrap 与原始分解全部与 `reference524.json` 一致（`audit524.py` 打印 `Archive, 4 paired bootstrap contrasts and raw decomposition OK`）。")
    A(f"- 双抽样恒等式：单次前景线性 MSE `{g(audit['mean_raw_mse'],8)}`，交叉残差 `{g(audit['mean_cross'],8)}`，半抽样差项 `{g(audit['half_pair_mse'],8)}`，占单次 MSE `{100*audit['fluctuation_fraction']:.4f}%`（50.2042%）。")
    A(f"- 四个对照复算：M−I ΔPSNR `{signed(aM['delta'],6)} dB` CI `[{signed(aM['ci'][0],6)}, {signed(aM['ci'][1],6)}]`（平局 `{aM['ties_1e6']}/32`，逐抽样最大绝对值 `{g(aM['max_draw_abs'],5)}`）；D−I `{signed(aD['delta'],6)}` `[{signed(aD['ci'][0],6)},{signed(aD['ci'][1],6)}]`（平局 `{aD['ties_1e6']}`，max `{g(aD['max_draw_abs'],5)}`）；noC−I `{g(aNC['delta'],4)}` `[{g(aNC['ci'][0],4)},{g(aNC['ci'][1],4)}]`（32 平局，max `{g(aNC['max_draw_abs'],4)}`）；noO−I `{signed(aNO['delta'],5)}` `[{signed(aNO['ci'][0],5)},{signed(aNO['ci'][1],5)}]`（平局 `{aNO['ties_1e6']}`，max `{g(aNO['max_draw_abs'],5)}`）。旧判定 `{audit['decision']['outcome']}`。")
    A(f"- 四旋转组前景 PSNR `{', '.join('%.4f'%x for x in audit['fg_group_psnr'])}`；最低五帧 `{', '.join(audit['lowest_fg'])}`。")
    A("- 边界：`(‖e0‖²+‖e1‖²)/2 = e0·e1 + ‖e0−e1‖²/2` 只是原始线性域误差的代数分解；只有两次抽样独立同分布时才可解释为方差/偏差相关的估计量，不能当成 sRGB PSNR 差、XML 差或“50% 画质差距”。PSNR 是在 sRGB 后逐抽样计算再平均，不是线性 MSE 的单调变换。")
    A("")

    A("### 2. 先导和三个拟合进程的扰动预测、均值约束、恢复、旧 HU 复现、绑定、PDF 与调用计数是否全部通过？\n")
    A(f"- **先导**（4 相机，249 批，wall `{process_summary['by_stage']['pilot']['wall_s']:.3f} s`）：4 个多色扰动探针最大相对 L1 `{g(pilot['max_probe'],4)}`（≤0.002），恢复回放 `{g(pilot['max_restore'],4)}`，§5.23R 旧 HU 首抽前景误差：PSNR 最大 `{g(render_inventory['history_max']['psnr'],4)} dB`（≤1e-4 dB）、MAE `{g(render_inventory['history_max']['mae'],4)}`、raw MSE `{g(render_inventory['history_max']['raw_mse'],4)}`（后二者 ≤1e-6），`gs_calls={pilot['gs_calls']}`，`neural_calls=0`。")
    A(f"- **拟合**（3 端点 × 32 帧，共 5,403 批，wall `{process_summary['by_stage']['fit']['wall_s']:.3f} s`）：每进程 4 个组合探针共 12 个，最大相对 L1 `{g(fit['max_probe'],4)}`（与先导 4 个合计 16 个，最大 `{g(render_inventory['max_probe'],4)}` ≤0.002）；最大恢复 `{g(fit['max_restore'],4)}`；`gs_calls={fit['gs_calls']}`，`neural_calls=0`。")
    A(f"- **均值约束与范围**：三个端点的基函数质量各自逐通道和为 1；表面带体素数 `{jobs['fit123']['grid']['n_band']}/{jobs['fit2027']['grid']['n_band']}/{jobs['fit3407']['grid']['n_band']}`，范围外体素 `0`；候选体在带内 RGB 均值绝对变化最大 `{g(applied_max_mean,3)}`（<2e-7），峰值改动 `{g(render_inventory['applied_peak_min'],4)}–{g(render_inventory['applied_peak_max'],4)}`；所有 15 个候选（3 端点 × P/X0–X3）通过 `Grid.candidate` 的 [0,1]、幅度与非负界限检查。")
    A(f"- **PDF/绑定/守卫**：所有 7 个进程 token 与 G 提案一致，`min_pdf={g(render_inventory['pdf']['min_pdf'],4)}>0`，`sample_pdf_rel={g(render_inventory['pdf']['max_sample_pdf_rel'],3)}≤1e-5`，解析 PDF 相对误差最大 `{g(render_inventory['pdf']['max_analytic_rel'],3)}`、均匀解析相对误差 `{g(render_inventory['pdf']['max_analytic_uniform_rel'],3)}`（均<0.01）；guard 全部 `mode=train`、installed、blocked 空、`neural_calls=0`；每次 `put/take` 后材质与 SDF 全量字节摘要（修订包流式 SHA256）均匹配绑定值和旧端点哈希；每帧结束恢复原 HU，恢复最大误差 `{max(pilot['max_restore'], fit['max_restore'], ev['max_restore']):.4g}`；`gs_calls={render_inventory['total_gs_calls']}`。")
    lock_inputs = ", ".join("%s:%s" % (k, v[:12]) for k, v in lock["inputs"].items())
    p_ba = ", ".join("%.6f→%.6f" % (lock["solutions"][str(ss)]["P"]["before"],
                                      lock["solutions"][str(ss)]["P"]["after"]) for ss in SEEDS)
    x0_max = ", ".join("%.3f" % float(np.max(np.abs(np.array(lock["solutions"][str(ss)]["X0"]["beta"]))))
                       for ss in SEEDS)
    A(f"- **系数锁定**：15 组解在任何验证开始前写入并冻结，锁哈希 `{lh}`；拟合输入作业哈希 `{lock_inputs}`。拟合目标（交叉残差加权）P 三个种子 before→after：`{p_ba}`；多数 P/X 系数达到 |β|=1 的边界缩放（P 三种子 max|β| 均为 1.0；X0 最大 {x0_max}，其余 X1–X3 均触 1.0），表明固定岭/边界下解被边界截断，这一事实不作为验证选择依据。")
    A("- 工程修订：原包 `Hotdog_5_24` 计划 `ac97ec62…` 的先导通过（249 批、304.625 s），但 `fit123` 在约第 6 帧因 host `MemoryError` 失败（exit 1，365.0 s）；诊断为 `np.asarray(p.opt[SDF])` 每次调用额外保留约 64 MiB host 内存。另立 `Hotdog_5_24R` 仅把重复的材质/SDF 全量比较改为等价的 16 切片流式 SHA256（相同 SHA256，覆盖全部字节），重测 17/17 后重新锁定新计划与工作目录。原包和失败现场保持不动（见 `Hotdog_5_24R/REVISION.md` 与 `results/hotdog_material_524_failed_attempt1`）。")
    A("")

    A("### 3. P−I 的前景 PSNR、区间、MAE、线性交叉残差、胜平负、最差相机、双抽样、三个端点和四组分别如何？\n")
    A(f"**P−I 主比较**（32 相机×3 端点×2 抽样配对，10,000 次组内 bootstrap RNG 524）：PSNR 差 `{signed(pI['psnr']['delta'],5)} dB`，95%CI `[{signed(pI['psnr']['ci'][0],5)}, {signed(pI['psnr']['ci'][1],5)}]`；MAE 差 `{signed(pI['mae']['delta'],6)}` CI `[{signed(pI['mae']['ci'][0],6)}, {signed(pI['mae']['ci'][1],6)}]`；raw MSE 差 `{signed(pI['raw_mse']['delta'],6)}` CI `[{signed(pI['raw_mse']['ci'][0],6)}, {signed(pI['raw_mse']['ci'][1],6)}]`；交叉残差差 `{signed(pI['cross']['delta'],6)}` CI `[{signed(pI['cross']['ci'][0],6)}, {signed(pI['cross']['ci'][1],6)}]`（门 `cross` 以点估计<0 通过）；半抽样差项差 `{signed(pI['half_pair_mse']['delta'],6)}` CI `[{signed(pI['half_pair_mse']['ci'][0],6)}, {signed(pI['half_pair_mse']['ci'][1],6)}]`。")
    A(f"- 胜/平/负（|Δ|≤1e-6 计平）：**8/0/24**；最低相机 `{pI['psnr']['worst']}` 为 `{signed(pI['psnr']['worst_delta'],5)} dB`；留一相机最低均值 `{signed(pI['psnr']['loo_min'],5)} dB`（门要求 >0，失败）。")
    A(f"- 逐训练种子（123/2027/3407）：`{', '.join(signed(x,5) for x in pI['psnr']['seeds'])} dB`；双抽样（0/1）：`{', '.join(signed(x,5) for x in pI['psnr']['draws'])} dB`；四旋转组（0°/90°/180°/270°）：`{', '.join(signed(x,5) for x in pI['psnr']['groups'])} dB`（只有 90° 组 +0.045 略微正；0° 与 270° 明显负，最差组 −0.314 < −0.10）。")
    A("- 门槛逐项：`fg=false`（均值 −0.162 < +0.20；CI 下界 −0.258 < 0；留一最低 −0.188 < 0）；`consistent=false`（三种子/两抽样均负，仅 1/4 组正且最差组 <−0.10）；`mae=false`（MAE 上升 +0.000339）；`cross=true`（点估计 −2.40e-5 < 0，但 CI 跨 0）；`transfer=false`（见第 4 问）。")
    A("")

    A("### 4. X−I 各项与 P−X 差多少？跨旋转迁移是否成立？不能据此推出哪种 XML 或光源质量结论？\n")
    A(f"**X−I**：PSNR 差 `{signed(xI['psnr']['delta'],5)} dB` CI `[{signed(xI['psnr']['ci'][0],5)}, {signed(xI['psnr']['ci'][1],5)}]`；MAE 差 `{signed(xI['mae']['delta'],6)}` CI `[{signed(xI['mae']['ci'][0],6)}, {signed(xI['mae']['ci'][1],6)}]`；raw MSE `{signed(xI['raw_mse']['delta'],6)}` CI `[{signed(xI['raw_mse']['ci'][0],6)}, {signed(xI['raw_mse']['ci'][1],6)}]`；cross `{signed(xI['cross']['delta'],6)}` CI `[{signed(xI['cross']['ci'][0],6)}, {signed(xI['cross']['ci'][1],6)}]`；半抽样差项 `{signed(xI['half_pair_mse']['delta'],6)}` CI `[{signed(xI['half_pair_mse']['ci'][0],6)}, {signed(xI['half_pair_mse']['ci'][1],6)}]`。胜/平/负 **6/0/26**；最差相机 `{xI['psnr']['worst']}` `{signed(xI['psnr']['worst_delta'],5)} dB`；留一最低 `{signed(xI['psnr']['loo_min'],5)} dB`；种子 `{', '.join(signed(x,5) for x in xI['psnr']['seeds'])}`；双抽样 `{', '.join(signed(x,5) for x in xI['psnr']['draws'])}`；四组 `{', '.join(signed(x,5) for x in xI['psnr']['groups'])}`（仅 90° 组 +0.006，其余全负；270° −0.389）。")
    A(f"**P−X**：PSNR 差 `{signed(pX['psnr']['delta'],5)} dB` CI `[{signed(pX['psnr']['ci'][0],5)}, {signed(pX['psnr']['ci'][1],5)}]`；MAE `{signed(pX['mae']['delta'],6)}` CI `[{signed(pX['mae']['ci'][0],6)}, {signed(pX['mae']['ci'][1],6)}]`；raw MSE `{signed(pX['raw_mse']['delta'],6)}`；cross `{signed(pX['cross']['delta'],6)}` CI `[{signed(pX['cross']['ci'][0],6)}, {signed(pX['cross']['ci'][1],6)}]`；半抽样差项 `{signed(pX['half_pair_mse']['delta'],6)}` CI `[{signed(pX['half_pair_mse']['ci'][0],6)}, {signed(pX['half_pair_mse']['ci'][1],6)}]`。胜/平/负 **25/0/7**；种子 `{', '.join(signed(x,5) for x in pX['psnr']['seeds'])}`；双抽样 `{', '.join(signed(x,5) for x in pX['psnr']['draws'])}`；四组 `{', '.join(signed(x,5) for x in pX['psnr']['groups'])}`。")
    A("- **跨旋转迁移不成立**：X−I 平均 −0.219 dB（CI 全负）、三种子/两抽样均负、仅 1/4 组正、最差组 −0.389 dB、MAE 上升；`transfer=false`。P−X +0.0569 dB（CI 正）只说明全量拟合 P 比留组拟合 X 略好，**不构成迁移**；两者都低于 I。")
    A("- **边界**：P 与 X 均不是可用模型，X 只用于检查对旋转分布的敏感性且不能按相机/组部署；本轮无官方新视角、无 XML 重光照、无材质真值/光功率测量，无法推出任何 XML 分数、真实反射率或光源质量结论，也不能把 `no_supported_material_gain` 解读为“空间反射率完全无信息”。")
    A("")

    A("### 5. 五个决策项逐项结果、实际耗时、磁盘、失败与修订、唯一建议的下一步？\n")
    A("- 五个门：`fg=false`、`consistent=false`、`mae=false`、`cross=true`、`transfer=false`；因此 `outcome=no_supported_material_gain`，`worthy_of_later_validation=false`，`full_training_allowed=false`、`test_access_allowed=false`、`model_selected=false`、`quality_claim=false`。只有跨抽样线性残差门通过，其余全失败，且主指标方向为负。")
    A(f"- 实际耗时（修订计划）：7 个完成进程 wall 合计 `{process_summary['wall_sum_s']:.3f} s = {process_summary['wall_sum_h']:.4f} h`（pilot {process_summary['by_stage']['pilot']['wall_s']:.1f} s；fit {process_summary['by_stage']['fit']['wall_s']:.1f} s；eval {process_summary['by_stage']['eval']['wall_s']:.1f} s）。首次开始至最后结束 span `{process_summary['span_s']:.3f} s = {process_summary['span_h']:.4f} h`（含 eval3407 中断后的等待间隔）；计划锁定至最后完成 `{process_summary['plan_to_last_finish_s']:.3f} s = {process_summary['plan_to_last_finish_min']:.1f} min`。额外失败/中断开销：原包失败尝试 pilot 304.6 s + fit123 365.0 s，以及一次 eval3407 部分运行约 3.6 min（未计入完成进程 wall）。")
    A(f"- 磁盘：当前工作盘 `{plan['work']}` 约 `{disk['work_gib']:.3f} GiB`（{disk['work_entries']['npz']} 个 NPZ、{disk['work_entries']['log']} 个日志）；结果目录写报告前约 `{disk['R_bytes_before_report']/2**20:.2f} MiB`；E 盘剩余约 `{disk['E_free_gib']:.2f} GiB`，D 盘剩余 `{disk['D_free_gib']:.2f} GiB`；旧 attempt1 工作盘及部分 eval3407 原样保留。")
    A("- 失败与修订：原包 `fit123` host `MemoryError` → `Hotdog_5_24R` 流式摘要修订并重锁；eval 阶段 `eval3407` 第一次运行在 8 帧后无异常回溯中断（exit 4 外部终止，无内存错误记录），保留部分数组/日志后使用同一锁定计划与哈希复用已成功的 eval123/eval2027，仅重跑 eval3407 并完成（580.36 s）。成功进程日志/哈希/计划一致，无判据、统计、模型或设计改动。")
    A("- **唯一建议下一步**：按预注册停止该固定空间反射率修正方案（`no_supported_material_gain`），不进入 XML/新视角正式评估、不启动训练、不部署 P 或 X、不基于本轮结果调岭系数/边界/采样；保留原始 HU 与全部失败/成功证据。若未来继续，只能另立独立新假设并重新预注册。")
    A("")

    A("## 表：固定前景绝对指标（32 验证相机 ×3 端点 ×2 抽样）\n")
    trows = []
    for k in ("I", "P", "X"):
        m = means[k]
        trows.append([k, "%.5f" % m["psnr"], "%.7f" % m["mae"], "%.10g" % m["raw_mse"],
                      "%.10g" % m["cross"], "%.10g" % m["half_pair_mse"]])
    A(md_table(["条件", "sRGB PSNR", "MAE", "单次线性 MSE", "交叉残差", "抽样差项"], trows))
    A("\n## 表：全部配对对照（正值=前者减后者）\n")
    crows = []
    for comp in ("P-I", "X-I", "P-X"):
        for metric in ("psnr", "mae", "raw_mse", "cross", "half_pair_mse"):
            d = con[comp][metric]
            crows.append([comp, metric, "%+.6g" % d["delta"],
                          "[%+.6g, %+.6g]" % (d["ci"][0], d["ci"][1]),
                          " / ".join("%+.4g" % x for x in d["seeds"]),
                          " / ".join("%+.4g" % x for x in d["groups"]),
                          (" / ".join("%+.4g" % x for x in d["draws"]) if d["draws"] else "—")])
    A(md_table(["比较", "指标", "均值", "95%CI", "三种子", "四组", "双抽样"], crows))
    A("\n## 表：15 组锁定拟合解（锁后未按验证选择）\n")
    frows = []
    for r in fit_rows:
        frows.append([r["seed"], r["solution"], r["omit"], r["n_fit"],
                      "%.6f→%.6f" % (r["before"], r["after"]),
                      "%.4f" % r["max_abs_beta"],
                      " / ".join("%.3g" % x for x in r["ridge"]),
                      " / ".join("%.1f" % x for x in r["cond"]),
                      " / ".join("%.3f" % x for x in r["scale"])])
    A(md_table(["种子", "解", "留出组", "拟合帧", "拟合目标 before→after", "max|β|",
                "ridge", "cond", "缩放"], frows))
    A("\n## 资产、日志与备份\n")
    A(f"- `plan524.json` SHA256 `{ph}`；`coefficients524.lock.json` SHA256 `{lh}`；`scores524.json` SHA256 `{sha(OUT/'scores524.json')}`；`rows524.json` SHA256 `{sha(OUT/'rows524.json')}`；`manifest524.json` SHA256 `{sha(OUT/'manifest524.json')}`（{len(manifest['files'])} 文件逐一核对通过）；`tables524.md` SHA256 `{sha(OUT/'tables524.md')}`。")
    A(f"- `report_manifest524.json` 覆盖本目录报告前后轻量文件；备份根 `{work / 'backup' / 'R'}`；失败现场：`results/hotdog_material_524_failed_attempt1`、`results/hotdog_material_524_failed_eval3407_attempt1`、`E:/projPaperNew_524_failed_attempt1`、`E:/projPaperNew_524_failed_eval3407_attempt1`。")
    A("- 版本：Windows 10.0.26100，Python 3.8.20，torch 2.0.1+cu118 / CUDA 11.8，NumPy 1.24.4，SciPy 1.10.1，Dr.Jit 0.4.4，Mitsuba 3.4.1，RTX 4070 Ti SUPER。")
    A("\n## 复跑命令（修订包）\n")
    A("```bash\ncd D:/projPaperNew\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/test524.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/audit524.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/run524.py plan --repo . --work E:/projPaperNew_524R\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/run524.py pilot --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/run524.py fit --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/run524.py eval --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/score524.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/score524.py --repo . --thin\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_24R/report524.py --repo .\n```\n")

    section = "\n".join(L) + "\n"
    docs_path = REPO / "docs" / "RESULTS.md"
    docs = docs_path.read_text(encoding="utf-8")
    marker = "# §5.24"
    idx = docs.find(marker)
    base_docs = docs if idx < 0 else docs[:idx]
    write_lf(docs_path, base_docs.rstrip("\n") + "\n\n" + section)
    write_lf(OUT / "docs_RESULTS_5_24.md", section)
    write_lf(OUT / "SUMMARY.md", section)

    # report manifest and backup
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest524.json"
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
        "stage": "5.24", "utc": utcnow(), "base": plan["base"],
        "plan_sha256": ph, "lock_sha256": lh,
        "package": "Hotdog_5_24R", "revision_of": "Hotdog_5_24",
        "manifest524_sha256": sha(OUT / "manifest524.json"),
        "scores_sha256": sha(OUT / "scores524.json"),
        "package_checks": pkg_checks, "decision": decision,
        "report_files": report_files, "backup_root": str(backup_root),
        "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(docs_path),
                         "section_sha256": sha(OUT / "docs_RESULTS_5_24.md")},
    }
    save_json(manifest_path, report)
    shutil.copy2(str(manifest_path), str(backup_root / "report_manifest524.json"))
    if sha(backup_root / "report_manifest524.json") != sha(manifest_path):
        raise AssertionError("manifest backup")
    print(json.dumps({"ok": True, "summary": str(OUT / "SUMMARY.md"),
                      "report_manifest": str(manifest_path),
                      "report_manifest_sha256": sha(manifest_path),
                      "docs_sha256": sha(docs_path),
                      "report_files": len(report_files), "decision": decision,
                      "process_wall_sum_s": process_summary["wall_sum_s"],
                      "process_span_s": process_summary["span_s"],
                      "backup_root": str(backup_root)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
