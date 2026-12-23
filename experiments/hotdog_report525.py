# -*- coding: utf-8 -*-
"""Assemble §5.25 lightweight summary, versions, docs section and backup."""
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
OUT = REPO / "results" / "hotdog_groups_525"
PKG = REPO / "Hotdog_5_25"
SEEDS = (123, 2027, 3407)
VAL = None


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


def signed(x, nd=5):
    return ("%+." + str(nd) + "f") % float(x)


def per_endpoint(rows, seed, mask, comp, metric, idx):
    l, r = comp.split("-")
    d = np.array([np.asarray(rows["eval%d" % seed][f][mask][l][metric], float)
                  - np.asarray(rows["eval%d" % seed][f][mask][r][metric], float)
                  for f in VAL])
    a = d.mean(1) if d.ndim == 2 else d
    t = (a.sum() - a) / 31
    ci = np.percentile(a[idx].mean(1), [2.5, 97.5]).tolist()
    pos = int((a > 1e-6).sum())
    neg = int((a < -1e-6).sum())
    w = int(a.argmin())
    return dict(delta=float(a.mean()), ci=ci, pos=pos, neg=neg, ties=32 - pos - neg,
                worst=VAL[w], worst_delta=float(a[w]),
                groups=a.reshape(4, 8).mean(1).tolist(),
                loo=[float(t.min()), float(t.max())],
                draws=d.mean(0).tolist() if d.ndim == 2 else None)


def main():
    global VAL
    plan = jload(OUT / "plan525.json")
    VAL = plan["val"]
    audit = jload(OUT / "audit525.json")
    ref = jload(PKG / "reference525.json")
    lock = jload(OUT / "gains525.lock.json")
    pilot = jload(OUT / "pilot525.json")
    fit = jload(OUT / "fit525.json")
    ev = jload(OUT / "eval525.json")
    scores = jload(OUT / "scores525.json")
    rows = jload(OUT / "rows525.json")
    cost = jload(OUT / "cost525.json")
    manifest = jload(OUT / "manifest525.json")
    rverify = jload(OUT / "report_verify525.json")
    work = Path(plan["work"])
    ph = sha(OUT / "plan525.json")
    lh = sha(OUT / "gains525.lock.json")
    decision = scores["decision"]

    # package checks
    pkg_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(PKG / name)
        pkg_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(v["ok"] for v in pkg_checks.values()) or len(pkg_checks) != 9:
        raise AssertionError("package checksum")
    if set(plan["package"]) != set(pkg_checks) or any(
            plan["package"][k] != v["expected"] for k, v in pkg_checks.items()):
        raise AssertionError("plan package")
    if len(pkg_checks) != len(plan["package"]):
        raise AssertionError("package inventory")
    manifest_bad = []
    for rel, expected in manifest["files"].items():
        if not (OUT / rel).is_file() or sha(OUT / rel) != expected:
            manifest_bad.append(rel)
    if manifest_bad or len(manifest["files"]) != 19 or manifest["plan"] != ph \
            or manifest["lock"] != lh or not manifest["assets_after"]:
        raise AssertionError(("manifest525", manifest_bad))
    if audit != ref:
        raise AssertionError("audit reference")
    if rverify["manifest"] != sha(OUT / "manifest525.json") \
            or rverify["table"] != sha(OUT / "tables525.md") \
            or rverify["batch64"] != 4775:
        raise AssertionError("report_verify")
    if (decision["outcome"] != "stop_group_gain" or decision["full_training_allowed"]
            or decision["test_access_allowed"] or decision["model_selected"]
            or decision["quality_claim"]):
        raise AssertionError(("decision", decision))
    gates = decision["gates"]
    if gates != {"foreground": False, "increment": False, "rotations": True,
                 "mae": True, "transport": True, "background": True, "render": True}:
        raise AssertionError(("gates", gates))

    # processes / jobs inventory
    process_files = sorted((OUT / "process").glob("*.json"))
    job_files = sorted((OUT / "jobs").glob("*.json"))
    if (len(process_files), len(job_files)) != (5, 5):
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
    if abs(wall_sum - float(cost["wall_s"])) > 0.01 or cost["processes"] != 5:
        raise AssertionError(("cost", cost, wall_sum))
    by_stage = {}
    for stage in ("pilot", "fit", "eval"):
        ps = [x for x in procs if x["name"].startswith(stage)]
        by_stage[stage] = {"n": len(ps), "wall_s": round(sum(x["wall_s"] for x in ps), 3)}
    process_summary = {
        "count": len(procs), "wall_sum_s": round(wall_sum, 3),
        "wall_sum_min": round(wall_sum / 60.0, 3),
        "wall_sum_h": round(wall_sum / 3600.0, 4),
        "span_s": round(finish - start, 3), "span_min": round((finish - start) / 60.0, 3),
        "plan_to_last_finish_s": round(finish - plan_ts, 3),
        "plan_to_last_finish_min": round((finish - plan_ts) / 60.0, 3),
        "by_stage": by_stage,
        "first_start": min(x["start"] for x in procs),
        "last_finish": max(x["finish"] for x in procs),
        "processes": procs,
    }

    jobs = {p.stem: jload(p) for p in job_files}
    expected_batches = {"pilot": 105, "fit": 1586, "eval123": 1028,
                        "eval2027": 1028, "eval3407": 1028}
    if {k: jobs[k]["n_batch64"] for k in expected_batches} != expected_batches:
        raise AssertionError("batches")
    gs_total = sum(j["gs_calls"] for j in jobs.values())
    if gs_total != 1222400 or any(j["neural_calls"] != 0 or any(j["counters"].values())
                                  for j in jobs.values()):
        raise AssertionError("calls")
    pdfs = [jobs[k]["pdf"] for k in jobs]
    pdf_summary = {
        "min_pdf": min(p["min_pdf"] for p in pdfs),
        "max_sample_pdf_rel": max(p["sample_pdf_rel"] for p in pdfs),
        "max_analytic_rel": max(p["analytic_rel"] for p in pdfs),
        "max_analytic_uniform_rel": max(p["analytic_uniform_rel"] for p in pdfs),
        "integral_by_inverse_pdf": pdfs[0]["integral_by_inverse_pdf"],
    }
    if pdf_summary["min_pdf"] <= 0 or pdf_summary["max_sample_pdf_rel"] > 1e-5 \
            or max(pdf_summary["max_analytic_rel"], pdf_summary["max_analytic_uniform_rel"]) >= .01:
        raise AssertionError("pdf")
    if any(not (j["guard"]["mode"] == "train" and j["guard"]["installed"]
                and not j["guard"]["blocked"]) for j in jobs.values()):
        raise AssertionError("guard")
    if min(j["restore"] for j in jobs.values()) < 0 or max(j["restore"] for j in jobs.values()) > 1e-5:
        raise AssertionError("restore")
    hist_max = {"psnr": 0.0, "mae": 0.0, "raw_mse": 0.0}
    for f, b in jobs["pilot"]["frames"].items():
        for k in hist_max:
            hist_max[k] = max(hist_max[k], float(b["history"][k]))
    if hist_max["psnr"] > 1e-4 or max(hist_max["mae"], hist_max["raw_mse"]) > 1e-6:
        raise AssertionError("history")
    train_keys = jobs["pilot"]["keys"]
    eval_keys = jobs["eval123"]["keys"]
    if any(jobs[k]["keys"] != train_keys for k in ("pilot", "fit")) \
            or any(jobs[k]["keys"] != eval_keys for k in ("eval123", "eval2027", "eval3407")):
        raise AssertionError("keys")
    if eval_keys["I"] != train_keys["I"] or eval_keys["S"] != train_keys["S"]:
        raise AssertionError("shared keys")
    keys = dict(train_keys)
    keys.update(eval_keys)
    render_inventory = {
        "pilot": {k: pilot[k] for k in ("batch64", "cameras", "gs_calls", "max_restore",
                                        "max_closure", "neural_calls")},
        "fit": {k: fit[k] for k in ("batch64", "cameras", "gs_calls", "max_restore",
                                    "max_closure", "neural_calls")},
        "eval": {k: ev[k] for k in ("batch64", "cameras", "gs_calls", "max_restore",
                                    "max_closure", "neural_calls")},
        "total_batch64": sum(j["n_batch64"] for j in jobs.values()),
        "total_gs_calls": gs_total,
        "total_neural_calls": 0,
        "max_restore": max(j["restore"] for j in jobs.values()),
        "max_closure": max(v["max_closure"] for v in (pilot, fit, ev)),
        "history_max": hist_max,
        "pdf": pdf_summary,
        "tokens_distinct": len({j["token"] for j in jobs.values()}),
    }
    if render_inventory["total_batch64"] != 4775 or render_inventory["tokens_distinct"] != 1:
        raise AssertionError("render inventory")

    # response / job details
    resp = {}
    for stage in ("pilot", "fit"):
        j = jobs[stage]
        den = sum(float(b["closure"]["den"]) for b in j["frames"].values())
        diff = sum(float(b["closure"]["diff"]) for b in j["frames"].values())
        rel = max(float(b["closure"]["rel"]) for b in j["frames"].values())
        resp[stage] = {"den": den, "diff": diff, "diff_over_den": diff / den,
                       "max_rel": rel, "frames": len(j["frames"])}
    if resp["pilot"]["max_rel"] > 1e-5 or resp["fit"]["max_rel"] > 1e-5 \
            or max(resp["pilot"]["diff_over_den"], resp["fit"]["diff_over_den"]) > 1e-4:
        raise AssertionError("response closure")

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
        "Hotdog_5_25/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_5_25/RUN_5_25.md": sha(PKG / "RUN_5_25.md"),
        "results/hotdog_groups_525/plan525.json": ph,
        "results/hotdog_groups_525/gains525.lock.json": lh,
        "results/hotdog_groups_525/scores525.json": sha(OUT / "scores525.json"),
        "results/hotdog_groups_525/rows525.json": sha(OUT / "rows525.json"),
        "results/hotdog_groups_525/manifest525.json": sha(OUT / "manifest525.json"),
        "results/hotdog_groups_525/tables525.md": sha(OUT / "tables525.md"),
        "experiments/hotdog_report525.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions525.json", versions)

    disk = {
        "work_bytes": dir_size(work),
        "work_gib": round(dir_size(work) / 2**30, 4),
        "R_bytes_before_report": dir_size(OUT),
        "work_entries": {"npz": len(list(work.rglob("*.npz"))),
                         "log": len(list(work.glob("*.log")))},
        "E_free_gib": round(shutil.disk_usage("E:/").free / 2**30, 3),
        "D_free_gib": round(shutil.disk_usage("D:/").free / 2**30, 3),
        "cost525": cost,
        "failed_attempts": [],
    }
    cost_extra = {
        "utc": utcnow(), "plan_utc": plan["utc"], "plan_sha256": ph, "lock_sha256": lh,
        "processes": process_summary, "render_inventory": render_inventory,
        "response_closure": resp, "disk": disk, "failed_attempts": [],
        "failed_attempt_extra_cost_s": 0.0,
    }
    save_json(OUT / "cost525_extra.json", cost_extra)

    # derived per-endpoint diagnostics
    idx = (np.random.default_rng(525).integers(0, 8, (10000, 4, 8))
           + 8 * np.arange(4)[None, :, None]).reshape(-1, 32)
    ep = {}
    for seed in SEEDS:
        ep[str(seed)] = {}
        for metric in ("psnr", "mae"):
            ep[str(seed)][metric] = {}
            for comp in ("B-I", "B-T", "T-I"):
                ep[str(seed)][metric][comp] = per_endpoint(rows, seed, "fg", comp, metric, idx)
    bg_ep = {}
    for seed in SEEDS:
        bg_ep[str(seed)] = per_endpoint(rows, seed, "bg", "B-I", "psnr", idx)
    timing = scores["timing"]
    mass = scores["mass"]
    means = scores["means"]
    con = scores["contrasts"]

    L = []
    A = L.append
    A("# §5.25 Hotdog 固定 HU 近灯分组亮度校准总结\n")
    A(f"- 基线 `40336928affca21018ea8565766af326ae5fbe79`；包 `Hotdog_5_25`（SHA256SUMS 9/9 项核对通过），沿用 `Hotdog_5_24R` 代码与资产链；锁定计划 `plan525.json` SHA256 `{ph}`（计划 UTC `{plan['utc']}`），增益锁 `gains525.lock.json` SHA256 `{lh}`；工作目录 `{plan['work']}`。只在冻结 HU 端点、训练相机上做固定增益推理诊断，无训练、部署灯/模型、测试图像或掩码、NeRF 输出监督或 XML。")
    A(f"- 结论：`{decision['outcome']}`，`full_training_allowed={decision['full_training_allowed']}`，`test_access_allowed={decision['test_access_allowed']}`，`model_selected={decision['model_selected']}`，`quality_claim={decision['quality_claim']}`。建议不另拟配对重训，保留原 HU。")
    A(f"- 校验：CPU 测试 20/20；§5.24R 独立审计与 `reference525.json` 完全一致；先导/拟合/验证进程 5/5 exit 0；4,775 个 64-spp 批次（pilot 105、fit 1,586、三端点验证 3×1,028）；`neural_calls=0`、`gs_calls={gs_total}`；全像素+增益回放 `Replay OK pixels + gains`、轻量回放 `Replay OK thin`、报告 `Table OK`；`manifest525.json` 19 个 JSON 逐一核对。")
    A("")
    A("## 先回答五问\n")

    A("### 1. §5.24R 的触限数、0091 敏感性是否复现，是否保留全部相机？\n")
    A(f"- 独立审计 23 个历史文件、15 个配对区间、7 个历史进程，与参考值完全一致：旧系数触限 `at_bound={audit['at_bound']}/{audit['entries']}`，P 解触限 `{audit['P_bound']}/{audit['P_entries']}`，触限解数 {audit['solutions_touching']}；历史 64-spp 批次 {audit['batch64']:,}，GS 调用 {audit['gs_calls']:,}。")
    A(f"- P−I 交叉残差均值 `{audit['contrasts']['P-I']['cross']['mean']:.7g}`，32 帧中 {audit['contrasts']['P-I']['cross']['neg']} 帧下降；留一相机范围 `[{audit['contrasts']['P-I']['cross']['loo'][0]:.7g}, {audit['contrasts']['P-I']['cross']['loo'][1]:.7g}]`，最大影响留出帧/相机为 `{audit['contrasts']['P-I']['cross']['max_loo_remove']}`，与 §5.24R 审计复现一致。")
    A("- 0091 仅作影响度诊断，不剔除；全部 32 台训练相机均保留在汇总与本次验证中（验证统计仍为 32 相机）。")
    A("")

    A("### 2. 57 行映射、实际方向绑定、响应叠加、恢复和 proposal 检查是否通过？组权重、T、B、有效秩和触限有多少？\n")
    A(f"- **几何映射**：57 个局域行全局编号严格为 4551–4607（`near_global == arange(4551,4608)`），中心坐标与 Fibonacci 网格中心最大差 ≤1e-6；8 组行数 `{plan['geometry']['size']}`（和 57），最小点积间隔 `{plan['geometry']['min_dot_margin']:.3g}`。全视图重投影中位误差 >8 px 的组（组5 {plan['geometry']['allview_median_px'][5]:.2f} px、组6 {plan['geometry']['allview_median_px'][6]:.2f} px、组7 {plan['geometry']['allview_median_px'][7]:.2f} px）全部保留，未按误差剔除；组号映射与分组系数一致。")
    A(f"- **方向绑定**：`I` 键 `{keys['I']}` 等于原 HU 方向键，`S={keys['S']}`、`T={keys['T']}`、`B={keys['B']}`、`probe={keys['probe']}`；先导/拟合进程共享训练条件键 `I,S,L0…L7,probe`，三个验证进程共享 `I,T,B,S`，同阶段各进程键一致且共享 I/S 键一致；每个条件 `q.dir_key` 均匹配对应键且 `q.dir_calls` 为正，逐条件绑定后验证恢复回原 I 方向；每次 `put/take` 材质/SDF 流式 SHA256 匹配绑定值，最终恢复原 HU（SDF/材质摘要一致）。")
    A(f"- **响应叠加**：`check_fit` 在每帧固定 4,096 个前景像素与两抽样上检查 `I=S+Σu_j` 和 `probe=S+Σprobe_j u_j`；pilot 4 帧最大相对 L1 `{resp['pilot']['max_rel']:.4g}`（≤1e-5），合计差/近灯信号 `{resp['pilot']['diff_over_den']:.4g}`（≤1e-4）；fit 36 帧最大相对 L1 `{resp['fit']['max_rel']:.4g}`，合计差/近灯信号 `{resp['fit']['diff_over_den']:.4g}`；拟合输入 `diff/den` 校验通过。`restore` 最大 `{render_inventory['max_restore']:.4g}`（≤1e-5），其中 pilot/fit 为 0、eval 最大 1.41e-12；pilot 历史回放 §5.23R 首抽样误差 PSNR `{hist_max['psnr']:.4g} dB`（≤1e-4）、MAE `{hist_max['mae']:.4g}`、raw MSE `{hist_max['raw_mse']:.4g}`（均≤1e-6）。")
    A(f"- **proposal/守卫**：所有进程 `min_pdf={pdf_summary['min_pdf']:.5g}`>0，`sample_pdf_rel={pdf_summary['max_sample_pdf_rel']:.3g}`≤1e-5，解析相对误差 `{pdf_summary['max_analytic_rel']:.4g}`、均匀解析相对误差 `{pdf_summary['max_analytic_uniform_rel']:.4g}`（均<0.01）；guard 均 `mode=train`、installed、无 blocked，所有计数器为 0，`neural_calls=0`、`gs_calls={gs_total}`；全部进程同一环境 token（{render_inventory['tokens_distinct']} 个）。")
    A(f"- **拟合并锁定**：Q 权重为拟合集等帧等权 `Y(u_j)` 归一化；T=`{lock['T'][0]:.8f}`（统一标量，8 组相同），B 八组见表，全在 [0.5,1.5] 内部（最小 {min(lock['B']):.6f}、最大 {max(lock['B']):.6f}，触限 0/8），`|q·(B−T)|={abs(lock['mass_mismatch']):.4g}`（≤1e-8）。训练目标 I/T/B `{lock['objective']['I']:.7f}/{lock['objective']['T']:.7f}/{lock['objective']['B']:.7f}`；SLSQP 迭代 {lock['iterations']}；响应闭合 `{lock['closure']:.4g}`。相对奇异值 `{' / '.join('%.6g'%x for x in lock['sv_relative'])}`；高于 1% 的方向数（有效秩）`{lock['effective_rank']}`；响应形状相对 RMS `{lock['relative_shape_rms']:.5g}`。弱信号组（q 很小的组 4、6 等）不作参数辨识解释，不宣称全局最优。")
    A("")
    A("|组|行数|q|T|B|B−T|")
    A("|---|---:|---:|---:|---:|---:|")
    for j, (ng, q, t, b) in enumerate(zip(plan["geometry"]["size"], lock["q"],
                                          lock["T"], lock["B"])):
        A("|%d|%d|%.8g|%.8g|%.8g|%+.8g|" % (j, ng, q, t, b, b - t))
    A("")

    A("### 3. 对端点 2027 和 3407，B−I、B−T、T−I 配对 PSNR、MAE、区间、胜平负、最差帧、分组与留一分别如何？123 另列。\n")
    A("**主统计**（32 台验证相机；2027/3407 等权；每帧先平均两抽样再配对；10,000 次组内 bootstrap RNG 525；正/平/负按 ±1e-6）：\n")
    prim_rows = []
    for metric in ("psnr", "mae"):
        for comp in ("B-I", "B-T", "T-I"):
            x = con["fg"][comp][metric]
            prim_rows.append([comp, metric, "%+.6g" % x["delta"],
                              "[%+.6g, %+.6g]" % (x["ci"][0], x["ci"][1]),
                              "%d/%d/%d" % (x["pos"], 32 - x["pos"] - x["neg"], x["neg"]),
                              "%s %+.6g" % (x["worst"], x["worst_delta"]),
                              " / ".join("%+.6g" % z for z in x["groups"]),
                              "[%.6g, %.6g]" % (x["loo"][0], x["loo"][1]),
                              " / ".join("%+.6g" % z for z in x["draws"])
                              if x["draws"] else "—"])
    A(md_table(["配对", "指标", "均值", "95%CI", "胜/平/负", "最差帧", "四旋转组", "留一范围", "两抽样"],
               prim_rows))
    A("\n**逐端点诊断**（同一配对/区间/留一公式；端点为训练种子；123 为拟合端点单独列出，不替换主统计；主汇总仍是 2027/3407 等权）：\n")
    ep_rows = []
    for seed in SEEDS:
        for metric in ("psnr", "mae"):
            for comp in ("B-I", "B-T", "T-I"):
                x = ep[str(seed)][metric][comp]
                ep_rows.append([seed, comp, metric, "%+.6g" % x["delta"],
                                "[%+.6g, %+.6g]" % (x["ci"][0], x["ci"][1]),
                                "%d/%d/%d" % (x["pos"], x["ties"], x["neg"]),
                                "%s %+.6g" % (x["worst"], x["worst_delta"]),
                                " / ".join("%+.6g" % z for z in x["groups"]),
                                "[%.6g, %.6g]" % (x["loo"][0], x["loo"][1]),
                                " / ".join("%+.6g" % z for z in x["draws"])
                                if x["draws"] else "—"])
    A(md_table(["端点", "配对", "指标", "均值", "95%CI", "胜/平/负", "最差帧", "四旋转组", "留一范围", "两抽样"],
               ep_rows))
    A("\n- 主统计 PSNR：B−I `+0.02220 dB` CI `[+0.00594,+0.04016]`，16/5/11，最差帧 0066 `−0.04135 dB`；B−T `+0.01179 dB` CI `[+0.00052,+0.02389]`，13/5/14，最差帧 0161 `−0.03251 dB`；T−I `+0.01041 dB` CI `[+0.00013,+0.02094]`，12/6/14，最差帧 0044 `−0.06012 dB`。两抽样分别 B−I `+0.02318/+0.02123`、B−T `+0.01276/+0.01082`、T−I `+0.01042/+0.01041 dB`。")
    A("- 端点 2027：B−I `+0.02335 dB` CI `[+0.00501,+0.04410]`，14/5/13，最差 0066 `−0.04759`；B−T `+0.01250 dB` CI `[+0.00099,+0.02530]`，12/5/15，最差 0023 `−0.03201`；T−I `+0.01085 dB` CI `[+0.00091,+0.02133]`，12/6/14，最差 0044 `−0.04355`。端点 3407：B−I `+0.02106 dB` CI `[+0.00558,+0.03799]`，16/4/12，最差 0023 `−0.04054`；B−T `+0.01108 dB` CI `[−0.00155,+0.02534]`，13/4/15，最差 0161 `−0.04665`；T−I `+0.00998 dB` CI `[−0.00104,+0.02109]`，12/6/14，最差 0044 `−0.07670`。端点 123：B−I `+0.02405 dB` CI `[+0.00655,+0.04345]`，16/5/11；B−T `+0.01281 dB` CI `[+0.00034,+0.02579]`，13/5/14；T−I `+0.01124 dB` CI `[+0.00058,+0.02221]`，14/6/12。3407 的单端点 B−T 与 T−I 区间跨 0，但三者均值均为很小的正；主汇总区间下界仅由 2027/3407 平均后略高于 0。")
    A("")

    A("### 4. 验证集亮度匹配能否迁移，背景及速度是否退步？有没有由个别相机或端点驱动的结论？\n")
    A(f"- **亮度匹配迁移**：全前景等帧平均 `Y(B−S)/Y(T−S)` 为 123 `{mass['B_over_T'][0]:.7f}`、2027 `{mass['B_over_T'][1]:.7f}`、3407 `{mass['B_over_T'][2]:.7f}`，均在 [0.97,1.03]（最大偏离 {max(abs(x-1) for x in mass['B_over_T']):.6g}），迁移匹配成立；`Y(T−S)/Y(I−S)` 为 {mass['T_over_I'][0]:.7f}（=t），T≈S+t(I−S) 逐像素闭合最大 {ev['max_closure']:.4g}。分组比值（组0–7）：123 `{', '.join('%.6g'%x for x in mass['B_over_T_groups'][0])}`；2027 `{', '.join('%.6g'%x for x in mass['B_over_T_groups'][1])}`；3407 `{', '.join('%.6g'%x for x in mass['B_over_T_groups'][2])}`，组内亦均在 [0.97,1.03]（组3约 0.989，仍近 1%）。匹配只在指定抽样前景亮度统计上成立，不能推广为全空间功率守恒。")
    A(f"- **背景**：B−I 背景 ΔPSNR `+0.00397 dB` CI `[−0.00309,+0.01093]`（14/16/4），MAE `−3.808e−5`；B−T 背景 ΔPSNR `+0.00265 dB` CI `[−0.00427,+0.00972]`；背景诊断门 `+0.00397 ≥ −0.10` 通过，CI 跨 0，无退步（但仅诊断，不作独立背景质量主张）。")
    A(f"- **速度**：逐帧两次抽样平均的渲染秒中位数 B/I：123 `{timing['B_over_I'][0]:.5f}`、2027 `{timing['B_over_I'][1]:.5f}`、3407 `{timing['B_over_I'][2]:.5f}`，两迁移端点均 ≤1.10（≤1.0042）；I/T/B/S 中位数（s）分别 {', '.join('%.4g/%.4g/%.4g/%.4g'%tuple(timing[k][j] for k in ('I','T','B','S')) for j in range(3))}。计时不含建灯、绑定、I/O 和指标。")
    A(f"- **驱动性**：B−I 前景主均值 +0.02220 dB 的留一相机范围 `[+0.01789,+0.02425]`（去任一相机仍 >0）、B−T 留一范围 `[+0.00901,+0.01322]`（仍 >0）；2027/3407/123 三端点均值 +0.02335/+0.02106/+0.02405 dB 同量级；四旋转组全正但都 ≤0.0366 dB；两抽样全正。单相机极值：最高 0025 `+0.15597`、最低 0066 `−0.04135`，11/32 相机为负、5 平；去掉最高相机后均值仍 +0.0179。结论：**没有个别相机或端点把符号拉正**，正号广泛但幅度极小；同样也不能把结论归因于某一端点/相机，整体远低于预定实用门槛。B−T 的 3407 单端点 CI 跨 0（主汇总 CI 下界仅 +0.00052）。")
    A("")

    A("### 5. 七项守卫逐条如何？区分实测、统计判断与机制假设。仅报告是否值得另拟配对重训，保留原 HU，不自动训练。\n")
    gate_rows = [
        ["foreground", "B−I ΔPSNR ≥ +0.20 dB；CI 下界>0；两端点>0；两抽样>0；留一最小>0",
         "+0.02220 dB，CI [+0.00594,+0.04016]，端点 +0.02335/+0.02106，抽样 +0.02318/+0.02123，留一最小 +0.01789",
         "**FAIL**（仅均值门槛差约 9 倍；其余子项过）"],
        ["increment", "B−T ΔPSNR ≥ +0.10 dB；同样区间/端点/抽样/留一",
         "+0.01179 dB，CI [+0.00052,+0.02389]，端点 +0.01250/+0.01108，抽样 +0.01276/+0.01082，留一最小 +0.00901",
         "**FAIL**（仅均值门槛差约 8.5 倍；3407 单端点 CI 跨 0）"],
        ["rotations", "B−I 至少 3/4 旋转组为正，最差组 ≥ −0.10 dB",
         "四组 +0.03663/+0.02469/+0.01877/+0.00873 dB（4/4 正，最差 +0.00873 ≥ −0.10）",
         "PASS"],
        ["mae", "B−I 与 B−T 前景 ΔMAE 均 <0",
         "B−I −6.975e−5（CI [−1.353e−4,−1.233e−5]）；B−T −4.089e−5（CI [−8.787e−5,+2.214e−6]）",
         "PASS（点估计均<0；B−T CI 含 0 边界）"],
        ["transport", "两迁移端点全前景等帧平均 Y(B−S)/Y(T−S) ∈ [0.97,1.03]",
         "2027 1.00201；3407 1.00198（四组 1.00287–1.00526 / 0.98892–1.00340）",
         "PASS"],
        ["background", "B−I 背景诊断 ΔPSNR 均值 ≥ −0.10 dB",
         "+0.00397 dB（CI [−0.00309,+0.01093]，14/16/4）",
         "PASS（诊断，CI 跨 0）"],
        ["render", "两迁移端点逐帧两抽样平均 B/I 渲染用时中位数之比 ≤1.10",
         "2027 0.99610；3407 1.00417（123 0.99584）",
         "PASS"],
    ]
    A(md_table(["守卫", "预注册要求", "实测/统计值", "判定"], gate_rows))
    A("\n- **实测**：只有固定训练相机、冻结 HU 三个端点上的推理干预与计时；无测试访问、无 XML、无重训。B−I 和 B−T 的点估计与门槛差约一个数量级；背景与速度无退步。")
    A("- **统计**：B−I/B−T 主汇总 95%CI 下界为正（分别 +0.006/+0.0005），留一最小值分别 +0.0179/+0.0090，两抽样与三端点均正；但胜/平/负仅 16/5/11 与 13/5/14，B−T 的 3407 单端点 CI 跨 0，效应量比预设的最小实用阈值小约 8–9 倍。统计上“略高于零”，但不足以支持可部署或值得重训的实际增益。")
    A(f"- **机制**：T 先统一拟合得 `{lock['T'][0]:.6f}`，B 在 `|q·(B−T)|≤1e-8` 的近灯亮度匹配约束下重分配八组增益，八组全在界内（无触限），有效秩 8（相对奇异值 {lock['sv_relative'][0]:.3g} 到 {lock['sv_relative'][-1]:.3g}，1% 阈值内 8/8，但 q 极小组 4/6 不具参数辨识解释）。B 仅在训练目标上比 T 多 `{lock['objective']['T']-lock['objective']['B']:.4g}`、T 比 I 多 `{lock['objective']['I']-lock['objective']['T']:.4g}`，验证上 B−T 仅 +0.01179 dB。因此“按几何组重新分配亮度可带来超出统一调光/原灯的画质提升”这一机制假设未达到预注册实用尺度；亮度匹配可迁移但未转化为实用画质收益。")
    A("- **唯一决定**：`stop_group_gain`，七项中前景与增量两项失败；不建议另拟配对重训、不启动训练、不部署 B/T 或新光源、不改判据/种子/分组、不进入 XML 或测试评估；保留原 HU 与历史结果。`full_training_allowed`、`test_access_allowed`、`model_selected`、`quality_claim` 均 false。")
    A("")

    A("## 自动生成表：固定端点外诊断（全部端点/抽样均值）\n")
    trows = []
    for mask in ("fg", "bg"):
        for k in ("I", "T", "B", "S"):
            m = means[mask][k]
            trows.append([mask, k, "%.5f" % m["psnr"], "%.7f" % m["mae"],
                          "%.8g" % m["raw_mse"], "%.8g" % m["cross"], "%.8g" % m["half"],
                          "%.7g" % m["luma"]])
    A(md_table(["区域", "模式", "sRGB PSNR", "MAE", "线性 raw MSE", "交叉残差", "半抽样差项", "亮度 luma"], trows))
    A("\n## 自动生成表：完整配对对照（正值=前者减后者）\n")
    crows = []
    for mask in ("fg", "bg"):
        for comp in ("B-I", "B-T", "T-I"):
            for metric in ("psnr", "mae", "raw_mse", "cross", "half", "luma"):
                x = con[mask][comp][metric]
                crows.append([mask, comp, metric, "%+.6g" % x["delta"],
                              "[%+.6g, %+.6g]" % (x["ci"][0], x["ci"][1]),
                              " / ".join("%+.5g" % z for z in x["seeds"]),
                              " / ".join("%+.5g" % z for z in x["groups"]),
                              " / ".join("%+.5g" % z for z in x["draws"])
                              if x["draws"] else "—",
                              "%d/%d/%d" % (x["pos"], 32 - x["pos"] - x["neg"], x["neg"]),
                              "%s %+.5g" % (x["worst"], x["worst_delta"]),
                              "[%.5g, %.5g]" % (x["loo"][0], x["loo"][1])])
    A(md_table(["区域", "配对", "指标", "均值", "95%CI", "三种子", "四旋转组", "两抽样",
                "胜/平/负", "最差帧", "留一范围"], crows))
    A("\n## 自动生成表：逐端点前景配对（PSNR/MAE）\n")
    A(md_table(["端点", "配对", "指标", "均值", "95%CI", "胜/平/负", "最差帧", "四旋转组", "留一范围", "两抽样"],
               ep_rows))
    A("\n## 表：增益、响应秩与目标\n")
    grows = []
    for j, (ng, q, t, b) in enumerate(zip(plan["geometry"]["size"], lock["q"],
                                          lock["T"], lock["B"])):
        grows.append([j, ng, "%.8g" % q, "%.8g" % t, "%.8g" % b, "%+.8g" % (b - t)])
    A(md_table(["组", "行数", "q", "T", "B", "B−T"], grows))
    A(f"\n- T=`{lock['T'][0]:.8f}`；B 范围 [{min(lock['B']):.8f}, {max(lock['B']):.8f}]；触限 0/8；`q·(B−T)={lock['mass_mismatch']:.4g}`；训练目标 I/T/B `{lock['objective']['I']:.7f}/{lock['objective']['T']:.7f}/{lock['objective']['B']:.7f}`；SLSQP 迭代 {lock['iterations']}；响应闭合 `{lock['closure']:.4g}`；相对奇异值 `{' / '.join('%.6g'%x for x in lock['sv_relative'])}`；有效秩 {lock['effective_rank']}（>1% 奇异值数）；响应形状相对 RMS `{lock['relative_shape_rms']:.6g}`。")
    A("\n## 保护条件与成本\n")
    A(md_table(["端点", "前景近灯 T/I", "B/T", "B/T 四组", "渲染秒 I/T/B/S 中位数", "B/I"],
               [[seed, "%.7f" % mass["T_over_I"][j], "%.7f" % mass["B_over_T"][j],
                 " / ".join("%.6g" % z for z in mass["B_over_T_groups"][j]),
                 " / ".join("%.5g" % timing[k][j] for k in ("I", "T", "B", "S")),
                 "%.6g" % timing["B_over_I"][j]] for j, seed in enumerate(SEEDS)]))
    A("\n|阶段|64 spp 批次|GS 调用|神经查询|恢复误差|闭合误差|进程秒|")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for x in (pilot, fit, ev):
        A("|%s|%d|%d|%d|%.5g|%.5g|%.2f|" % (x["phase"], x["batch64"], x["gs_calls"],
              x["neural_calls"], x["max_restore"], x["max_closure"], x["wall_s"]))
    A(f"\n- 成本：进程 wall 合计 `{process_summary['wall_sum_s']:.3f} s = {process_summary['wall_sum_min']:.3f} min = {process_summary['wall_sum_h']:.4f} h`（pilot {by_stage['pilot']['wall_s']:.2f} s + fit {by_stage['fit']['wall_s']:.2f} s + eval {by_stage['eval']['wall_s']:.2f} s）；首进程开始至末进程结束 span `{process_summary['span_s']:.3f} s = {process_summary['span_min']:.2f} min`；计划锁至末完成 `{process_summary['plan_to_last_finish_s']:.3f} s = {process_summary['plan_to_last_finish_min']:.2f} min`。")
    A(f"- 存储/空闲：工作目录 `{plan['work']}` 写入 {disk['work_entries']['npz']} 个 NPZ、{disk['work_entries']['log']} 个日志，共 `{disk['work_bytes']:,}` 字节 = `{disk['work_gib']:.3f} GiB`；E 盘当前剩余 `{disk['E_free_gib']:.3f} GiB`、D 盘剩余 `{disk['D_free_gib']:.3f} GiB`；计划要求开始 >5 GiB，成本记录结束时 E free `{cost['free']:,}` 字节。本轮无失败尝试（5 进程均 exit 0，无中断、无修订）。")
    A(f"- 版本：{versions['platform']}，Python {versions['python']}，torch {versions.get('torch')} / CUDA {versions.get('cuda')}，NumPy {versions.get('numpy')}，SciPy {versions.get('scipy')}，Dr.Jit {versions.get('drjit')}，Mitsuba {versions.get('mitsuba')}，GPU {versions.get('gpu')}。")
    A(f"- 证据：`plan525.json` {ph}；`gains525.lock.json` {lh}；`manifest525.json` {sha(OUT/'manifest525.json')}（19 JSON）；`scores525.json` {sha(OUT/'scores525.json')}；`rows525.json` {sha(OUT/'rows525.json')}；`tables525.md` {sha(OUT/'tables525.md')}；`report_manifest525.json` 另生成并校验，备份根 `{work / 'backup' / 'R'}`。")
    A("\n## 复跑命令（原包 Hotdog_5_25，无修订）\n")
    A("```bash\ncd D:/projPaperNew\n$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONUTF8='1'\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/test525.py --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/audit525.py --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/run525.py plan --repo . --work E:/projPaperNew_525\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/run525.py pilot --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/run525.py fit --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/run525.py eval --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/score525.py --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/score525.py --repo . --thin\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_25/report525.py --repo .\n```\n")

    section = "\n".join(L) + "\n"
    write_lf(OUT / "SUMMARY.md", section)
    docs_path = REPO / "docs" / "RESULTS.md"
    docs_before = docs_path.read_text(encoding="utf-8")
    marker = "# §5.25"
    idx = docs_before.find(marker)
    prefix = docs_before if idx < 0 else docs_before[:idx]
    docs_after = prefix.rstrip("\n") + "\n\n" + section
    write_lf(docs_path, docs_after)
    if not docs_path.read_text(encoding="utf-8").startswith(prefix.rstrip("\n")):
        raise AssertionError("docs prefix changed")

    # lightweight backup and separate report manifest
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest525.json"
    if manifest_path.exists():
        manifest_path.unlink()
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
        "stage": "5.25", "utc": utcnow(), "base": plan["base"],
        "plan_sha256": ph, "lock_sha256": lh, "package": "Hotdog_5_25",
        "manifest525_sha256": sha(OUT / "manifest525.json"),
        "scores_sha256": sha(OUT / "scores525.json"),
        "package_checks": pkg_checks, "decision": decision,
        "report_files": report_files, "backup_root": str(backup_root),
        "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(docs_path),
                         "summary_sha256": sha(OUT / "SUMMARY.md"),
                         "prefix_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
                         "prefix_preserved": docs_path.read_text(encoding="utf-8").startswith(prefix.rstrip("\n"))},
    }
    save_json(manifest_path, report)
    dst = backup_root / "report_manifest525.json"
    shutil.copy2(str(manifest_path), str(dst))
    if sha(dst) != sha(manifest_path):
        raise AssertionError("manifest backup")
    # verify every backup file again
    for rel, meta in report_files.items():
        if sha(backup_root / rel) != meta["sha256"]:
            raise AssertionError(("backup verify", rel))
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
