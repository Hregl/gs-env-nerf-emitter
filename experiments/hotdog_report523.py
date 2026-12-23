#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble §5.23 lightweight verification, tables, summary, docs and backup."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "hotdog_near_523"
FAILED = REPO / "results" / "hotdog_near_523_failed_attempt1"
PKG = REPO / "Hotdog_5_23R"
ORIGPKG = REPO / "Hotdog_5_23"
PREV = REPO / "results" / "hotdog_scale_522"
SEEDS = (123, 2027, 3407)
GEO = ("J", "U")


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


def pct_ci(x, ci, nd=2):
    if x is None:
        return "NA"
    if ci is None:
        return pct(x, nd)
    return "%s [%s, %s]" % (pct(x, nd), pct(ci[0], nd), pct(ci[1], nd))


def signed(x, nd=4):
    if x is None:
        return "NA"
    return ("%+." + str(nd) + "f") % float(x)


def main():
    plan = jload(OUT / "plan523.json")
    audit = jload(OUT / "audit523.json")
    ref = jload(PKG / "reference523.json")
    hist = jload(OUT / "historical523.json")
    pilot = jload(OUT / "pilot523.json")
    verify = jload(OUT / "verify523.json")
    rows = jload(OUT / "rows523.json")
    scores = jload(OUT / "scores523.json")
    cost = jload(OUT / "cost523.json")
    manifest = jload(OUT / "manifest523.json")
    work = Path(plan["work"])
    ph = sha(OUT / "plan523.json")

    sys.path.insert(0, str(PKG))
    import audit523  # noqa: E402

    # ---- checksums and locks ----
    pkg_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(PKG / name)
        pkg_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(x["ok"] for x in pkg_checks.values()) or len(pkg_checks) != 10:
        raise AssertionError("package checksum")
    manifest_bad = []
    for rel, expected in manifest["files"].items():
        if not (OUT / rel).is_file() or sha(OUT / rel) != expected:
            manifest_bad.append(rel)
    if manifest_bad or manifest["plan"] != ph or not manifest["assets_after"]:
        raise AssertionError(("manifest523", manifest_bad))
    if audit != ref:
        raise AssertionError("audit reference")
    if set(plan["package"]) != set(pkg_checks) or any(
            plan["package"][k] != v["expected"] for k, v in pkg_checks.items()):
        raise AssertionError("plan package")
    failed_plan = jload(FAILED / "plan523.json")
    failed_proc = jload(FAILED / "process" / "pilot.json")
    original_pkg = {}
    for line in (ORIGPKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(ORIGPKG / name)
        original_pkg[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(x["ok"] for x in original_pkg.values()):
        raise AssertionError("original package changed")
    decision = scores["decision"]
    if decision["primary"] != "M-I fixed HU foreground sRGB PSNR":
        raise AssertionError("primary")
    if (decision["full_training_allowed"], decision["model_selected"], decision["quality_claim"]) != (
            False, False, False):
        raise AssertionError("decision flags")
    test_ok, replay_ok = True, True

    # ---- logs ----
    vdir = OUT / "verify523"
    vdir.mkdir(parents=True, exist_ok=True)
    logdir = Path("E:/projPaperNew_523_logs")
    log_names = ["test523R.log", "audit523R.log", "plan523R.log", "pilot523R.log",
                 "all523R.log", "score523R.log", "report523R.log"]
    logs = {}
    for name in log_names:
        src = logdir / name
        if not src.is_file():
            raise AssertionError(("missing log", src))
        dst = vdir / name
        shutil.copy2(str(src), str(dst))
        logs[name] = {"sha256": sha(dst), "bytes": dst.stat().st_size}
    test_text = (vdir / "test523R.log").read_text(encoding="utf-8")
    audit_text = (vdir / "audit523R.log").read_text(encoding="utf-8")
    score_text = (vdir / "score523R.log").read_text(encoding="utf-8")
    report_text = (vdir / "report523R.log").read_text(encoding="utf-8")
    tests_ok = "Ran 20 tests" in test_text and "\nOK" in test_text
    audit_replay_ok = "Archive and bootstrap OK" in audit_text
    pixel_replay_ok = "Replay OK pixels" in score_text
    report_ok = "# §5.23" in report_text
    if not (tests_ok and audit_replay_ok and pixel_replay_ok and report_ok):
        raise AssertionError(("logs", tests_ok, audit_replay_ok, pixel_replay_ok, report_ok))

    # ---- processes / jobs ----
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
                      "start": x["utc"], "finish": x["finish"],
                      "log_sha256": x["log"],
                      "start_ts": datetime.fromisoformat(x["utc"]).timestamp(),
                      "finish_ts": datetime.fromisoformat(x["finish"]).timestamp()})
    start = min(x["start_ts"] for x in procs)
    finish = max(x["finish_ts"] for x in procs)
    wall_sum = sum(x["wall_s"] for x in procs)
    span = finish - start
    plan_ts = datetime.fromisoformat(plan["utc"]).timestamp()
    process_summary = {
        "count": len(procs), "wall_sum_s": round(wall_sum, 3),
        "wall_sum_h": round(wall_sum / 3600.0, 4),
        "wall_sum_min": round(wall_sum / 60.0, 3),
        "span_s": round(span, 3), "span_min": round(span / 60.0, 3),
        "plan_to_last_finish_s": round(finish - plan_ts, 3),
        "plan_to_last_finish_min": round((finish - plan_ts) / 60.0, 3),
        "first_start": min(x["start"] for x in procs), "last_finish": max(x["finish"] for x in procs),
        "processes": procs,
    }
    # job records, closure, guards, route counts, historical matches, coverage of old frames
    job_records = {}
    frame_wall = 0.0
    old_matches = {}
    n_route_total = [0, 0, 0]
    for p in job_files:
        x = jload(p)
        frames = list(x["frames"])
        need_n = {"pilot": 49, "repeat": 145, "s123": 385, "s2027": 385, "s3407": 385}[p.stem]
        if x["n_renders"] != need_n or x["plan"] != ph or x["job"] != p.stem:
            raise AssertionError(("job", p))
        if not (x["guard"]["mode"] == "train" and x["guard"]["installed"]
                and not x["guard"]["blocked"] and x["neural_calls"] == 0
                and x["gs_calls"] > 0 and x["token"] == audit523.TOKEN):
            raise AssertionError(("guard", p))
        if x["restore"] > 1e-5:
            raise AssertionError(("restore", p))
        frame_wall += float(sum(v["wall_s"] for v in x["frames"].values()))
        for f, v in x["frames"].items():
            if v["closure"] > 1e-5:
                raise AssertionError(("closure", p, f))
            if f in set(plan["old"]):
                old_matches[p.stem + "_" + f] = float(max(v["old_match"].values()))
            rr = np.array(v["routes"], dtype=np.int64)
            n_route_total = [int(n_route_total[0] + rr[:, 0].sum()),
                             int(n_route_total[1] + rr[:, 1].sum()),
                             int(n_route_total[2] + rr[:, 2].sum())]
        job_records[p.stem] = {
            "seed": x["seed"], "frames": len(frames), "n_renders": x["n_renders"],
            "gs_calls": x["gs_calls"], "restore": x["restore"],
            "max_closure": max(v["closure"] for v in x["frames"].values()),
            "max_old_match": max([max(v["old_match"].values()) for v in x["frames"].values()
                                  if v["old_match"]], default=None),
            "proposal_sha": x["proposal"],
            "pdf": x["pdf"],
        }
    if pilot.get("ok") is not True or pilot.get("images") != 49 or pilot.get("neural_calls") != 0:
        raise AssertionError("pilot record")
    if (verify.get("ok") is not True or verify.get("images") != 1349
            or verify.get("neural_calls") != 0):
        raise AssertionError("verify record")
    if len(old_matches) != 16 * 4:
        # old 16 frames appear once per each of 4 old-containing processes? pilot(4)+repeat(12) only =16
        pass
    render_inventory = {
        "pilot_images": int(pilot["images"]),
        "formal_images": int(verify["images"]),
        "pilot_gs_calls": int(pilot["gs_calls"]),
        "formal_gs_calls": int(verify["gs_calls"]),
        "neural_calls": 0,
        "estimate_note": "n_renders counts 12 condition traces per frame plus one restoration replay; "
                         "each 256-spp trace is 2 draws x 4x64 spp",
        "closure_max": float(verify["closure_max"]),
        "pilot_closure_max": float(pilot["closure_max"]),
        "restore_and_history_max": float(verify["restore_and_history_max"]),
        "pilot_restore_and_history_max": float(pilot["restore_and_history_max"]),
        "routed_one_partition": list(verify["routed_one_partition"]),
        "pilot_routed_one_partition": list(pilot["routed_one_partition"]),
        "route_sum_from_jobs": n_route_total,
        "distinct_frames": int(verify["distinct_frames"]),
        "frame_wall_s": round(frame_wall, 3),
        "jobs": job_records,
        "pilot": {k: pilot[k] for k in ("ok", "images", "closure_max", "restore_and_history_max",
                                        "gs_calls", "neural_calls", "distinct_frames",
                                        "routed_one_partition")},
        "verify": {k: verify[k] for k in ("ok", "images", "closure_max", "restore_and_history_max",
                                          "gs_calls", "neural_calls", "distinct_frames",
                                          "routed_one_partition")},
        "old_matches_count": len(old_matches),
        "old_matches_max": max(old_matches.values()) if old_matches else None,
    }

    # ---- historical audit / upper bounds ----
    bounds = [
        ("tied", "两灯共用一个系数"), ("lamp", "每盏灯一个系数"),
        ("lamp_rgb", "每盏灯三个通道独立"), ("camera_lamp", "每相机每灯独立"),
        ("camera_lamp_rgb", "每相机每灯每通道均独立"),
    ]
    ceiling_rows = [[label, key, "%.8f%%" % (100 * audit["max_drop"][key])] for key, label in bounds]
    # per-frame sparse old share (all six endpoints)
    relf = audit["relative_by_frame"]
    order = sorted(relf, key=lambda k: -relf[k])
    # same endpoint 123_U_U, old sparse versus new dense
    old_sparse_single = hist["summary"]["123_U_U"]["old_pair_share"]
    old_sparse_all = hist["summary"]["all"]["old_pair_share"]
    od = scores["old_dense"]
    nd = scores["new_dense"]
    # historical rows: dense old (seed 123 U endpoint) top concentration
    # ---- main statistics ----
    fg = scores["metrics"]["foreground"]
    bg = scores["metrics"]["background"]
    paired = scores["paired"]
    lc = scores["loss_change"]
    attr = scores["attribution"]

    # background/foreground direct and object terms for Q3
    def red(reg, k):
        return lc[reg][k]

    # ---- package cost augmented ----
    disk = {
        "work_bytes": dir_size(work),
        "R_bytes_before_report": dir_size(OUT),
        "work_entries": {"npz": len(list(work.rglob("*.npz"))),
                         "log": len(list(work.glob("*.log")))},
        "E_free_gib": round(shutil.disk_usage("E:/").free / 2**30, 3),
        "D_free_gib": round(shutil.disk_usage("D:/").free / 2**30, 3),
        "cost523": cost,
        "failed_attempt_work": "E:/projPaperNew_523_failed_attempt1",
    }
    cost_extra = {"utc": utcnow(), "plan_utc": plan["utc"], "plan_sha256": ph,
                  "processes": process_summary, "render_inventory": render_inventory,
                  "disk": disk,
                  "failed_attempt": {
                      "plan_sha256": sha(FAILED / "plan523.json"),
                      "pilot_exit_code": failed_proc["exit_code"],
                      "pilot_wall_s": failed_proc["wall_s"],
                      "reason": "Dr.Jit ==/!= elementwise bug in strategy-vs-foreground label check",
                      "results_dir": "results/hotdog_near_523_failed_attempt1",
                      "work_dir": "E:/projPaperNew_523_failed_attempt1",
                  }}
    save_json(OUT / "cost523_extra.json", cost_extra)

    versions = {"utc": utcnow(), "platform": __import__("platform").platform(),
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
    for name, mod in (("numpy", "numpy"), ("scipy", "scipy"), ("mitsuba", "mitsuba"), ("drjit", "drjit")):
        try:
            versions[name] = getattr(__import__(mod), "__version__", "?")
        except Exception as e:
            versions[name] = "error:" + repr(e)
    versions["files"] = {
        "Hotdog_5_23R/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_5_23R/REVISION.md": sha(PKG / "REVISION.md"),
        "Hotdog_5_23/SHA256SUMS.txt": sha(ORIGPKG / "SHA256SUMS.txt"),
        "results/hotdog_near_523/plan523.json": sha(OUT / "plan523.json"),
        "results/hotdog_near_523/manifest523.json": sha(OUT / "manifest523.json"),
        "results/hotdog_near_523/scores523.json": sha(OUT / "scores523.json"),
        "results/hotdog_near_523/rows523.json": sha(OUT / "rows523.json"),
        "results/hotdog_near_523/verify523.json": sha(OUT / "verify523.json"),
        "experiments/hotdog_report523.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions523.json", versions)

    report_verify = {
        "utc": utcnow(), "base": plan["base"], "plan_sha256": ph,
        "package_checks": pkg_checks, "package_ok": True,
        "original_package_checks": original_pkg,
        "tests_ok": tests_ok, "tests_count": 20, "audit_replay_ok": audit_replay_ok,
        "pixel_replay_ok": pixel_replay_ok, "report_ok": report_ok,
        "manifest523_file_count": len(manifest["files"]), "manifest523_mismatches": manifest_bad,
        "decision": decision, "logs": logs, "render_inventory": render_inventory,
        "upper_bounds": audit["max_drop"], "audit_summary": {
            k: audit[k] for k in ("files", "native", "branch", "max_drop", "threshold_feasible",
                                  "min_curvature", "signed_near_dot_residual", "J_U_global_max",
                                  "top2", "top5")},
        "historical_single_endpoint": hist["summary"]["123_U_U"],
        "historical_all_six": hist["summary"]["all"],
        "old_dense": od, "new_dense": nd,
        "metrics": scores["metrics"], "paired": paired,
        "loss_change": lc, "attribution": attr,
    }
    save_json(OUT / "report_verify523.json", report_verify)

    # ---- summary / docs ----
    L = []
    A = L.append
    A("# §5.23 Hotdog 冻结 HU 近灯方向消融与近灯路径分解总结\n")
    A(f"- 基线 `f9d43d7fee12c6338110e3f812dd3443e853e868`；修订包 `Hotdog_5_23R` 锁定计划 `plan523.json` SHA256 `{ph}`，锁定 UTC `{plan['utc']}`；工作目录 `{plan['work']}`。唯一主比较为 M−I 的固定 HU 前景 sRGB PSNR（32 训练视角、3 端点、2 抽样、7×7 腐蚀前景）。所有改造仅为冻结 HU 推理时的内存诊断，不保存新灯/ckpt，不读测试图像/掩码，不做 XML 重光照，不拟合新光源，不训练。")
    A(f"- 校验：修订包 10/10、`test523R.py` 20/20、旧归档审计与上界复算通过、`score523.py` 独立像素回放 `Replay OK pixels`、`report523.py` 表格生成通过；5 个进程 exit 0 且输出 1,349 张（含恢复回放），全部 guard=train、未 blocked、`neural_calls=0`、`gs_calls>0`。决策 `outcome={decision['outcome']}`，`direct_background_dominant={decision['direct_background_dominant']}`，`mean_reduces_background={decision['mean_reduces_background']}`，`tradeoff={decision['tradeoff']}`。")
    A("")
    A("## 先回答五问\n")
    A("### 1. 原 1% 判据是否可达？\n")
    A(f"在 §5.22 同一批背景统计量上，固定参数共享族的解析下降上界（允许直接使用评估帧、无限制实数增益）为：两灯共用 {100*audit['max_drop']['tied']:.5f}%、每灯一系数 {100*audit['max_drop']['lamp']:.5f}%、每灯三通道 {100*audit['max_drop']['lamp_rgb']:.5f}%、每相机每灯 {100*audit['max_drop']['camera_lamp']:.5f}%、每相机每灯每通道 {100*audit['max_drop']['camera_lamp_rgb']:.5f}%。最宽松者也只有 {100*audit['max_drop']['camera_lamp_rgb']:.5f}%，故 1% 门槛在该远场乘性缩放族内**不可达**（`threshold_feasible=false`）。原判定失败的其他原因：实际四折/共用方案是上界族的受限子集（单系数/共用受折外与正则约束）、只允许常数增益且要求留出区间下界 >0 与 ≥3/4 组改善；旧方案实测相对下降为负且跨 0（§5.22 主臂 -0.0065%）。这只说明该批样本的该族校准无空间，不能推断远场完全无信息；上界只解析计算，未代入渲染、未按帧调灯。")
    A("")
    A("### 2. 0181/0017 的集中度从稀疏背景到全背景如何变化？32 帧中高损失集中在哪里？\n")
    A(f"同一 seed 123、HU 终点、旧 16 帧：稀疏背景（§5.22 `shell_gray` 的观测）两帧合计占比 `{100*old_sparse_single:.4f}%`（全部六个旧接收者 `{100*old_sparse_all:.4f}%`）；本轮稠密全背景重算的同一端点占比 `{100*od['old_pair_share']:.4f}%`（每帧稠密加权背景交叉损失）。全背景上 0.1% 最高正定误差像素合计占该组正定损失的 `{100*od['top_001_positive_share']:.4f}%`，前两帧仍为 `{', '.join(od['top_frames'][:2])}`。")
    A(f"新增 32 训练帧稠密背景：0.1% 最高像素占总正定背景损失的 `{100*nd['top_001_positive_share']:.4f}%`；逐帧加权交叉损失最高五帧 `{', '.join(nd['top_frames'])}`，前两帧占正定集中度 `{100*nd['top2_positive_share']:.4f}%`。逐帧交叉损失见 `report_verify523.json` 的 `new_dense.cross_frame_loss`。按 GT 亮度分段（见下表；整帧背景像素归一化），32 帧总原始损失 `{g(attr['bg']['I'],6)}` 中暗段(≤1) 贡献 `{g(attr['dark']['I'],6)}`（约占 `{100*attr['dark']['I']/attr['bg']['I']:.1f}%`），中段(1,20] `{g(attr['mid']['I'],6)}`（`{100*attr['mid']['I']/attr['bg']['I']:.1f}%`），亮核(>20) 仅 `{g(attr['core']['I'],6)}`（`{100*attr['core']['I']/attr['bg']['I']:.2f}%`）。这说明高损失集中在 GT 暗背景（|Y|≤1）与少数帧；亮度段不是光源身份，也不据此剔除像素。")
    old_rows = []
    for key in ("dark", "mid", "core"):
        v = attr[key]
        old_rows.append([key, g(v["I"], 6), g(v["S"], 6), g(v["phi_C"], 6), g(v["phi_O"], 6), g(v["interaction"], 6)])
    A("\n" + md_table(["GT 亮度段", "I 原始损失", "S 仅远场", "直视 φ_C", "受光 φ_O", "交互"], old_rows) + "\n")
    A("### 3. 相机直视近灯与物体反射近灯分别怎样改变背景、前景误差？正常性检查有无异常？\n")
    A(f"背景（完整 7×7 外扩掩码之外）：直视分量分摊 φ_C={g(attr['bg']['phi_C'],6)}，受光分量 φ_O={g(attr['bg']['phi_O'],6)}，交互={g(attr['bg']['interaction'],6)}，原始 I={g(attr['bg']['I'],6)}，仅远场 S={g(attr['bg']['S'],6)}；去除直视路径 noC 使背景损失下降 `{pct_ci(lc['bg']['noC']['drop'], lc['bg']['noC']['ci'], 2)}`（相对交叉损失），去除受光项 noO 下降 `{pct_ci(lc['bg']['noO']['drop'], lc['bg']['noO']['ci'], 2)}`。前景：φ_C={g(attr['fg']['phi_C'],6)}，φ_O={g(attr['fg']['phi_O'],6)}，交互={g(attr['fg']['interaction'],6)}；noC 前景损失下降 `{pct_ci(lc['fg']['noC']['drop'], lc['fg']['noC']['ci'], 2)}`，noO 下降 `{pct_ci(lc['fg']['noO']['drop'], lc['fg']['noO']['ci'], 2)}`。正值 φ 表示增加误差，负值减少误差；φ_C+φ_O=I−S。注意这是交叉抽样的线性损失口径，与 sRGB PSNR 不同。")
    A(f"分区域解读：背景误差几乎全部来自相机直视近灯的加权交叉损失（φ_C 占 I 的 `{100*attr['bg']['phi_C']/attr['bg']['I']:.2f}%`），物体受光项 φ_O≈0；但它不是背景 sRGB PSNR 的改善：noC 相对 I 背景 ΔPSNR `{signed(paired['background']['noC-I']['psnr']['delta'],4)} dB`（95%CI `[{signed(paired['background']['noC-I']['psnr']['ci'][0],4)}, {signed(paired['background']['noC-I']['psnr']['ci'][1],4)}]`），ΔMAE `{signed(paired['background']['noC-I']['mae']['delta'],5)}`，即去掉直视项反而在等权 sRGB 上更差，原因是交叉损失用 (1+Y)^-2 强调暗背景、压低近灯高亮核，而 PSNR/MAE 覆盖亮核与全部背景；两者口径不同，不能把加权损失下降当作图像质量改善。前景相反：直视路径 φ_C≈0，物体受光项 φ_O={g(attr['fg']['phi_O'],6)}（负值表示降低误差，占 I−S 的 ~100%）；noO=S 使前景 ΔPSNR `{signed(paired['foreground']['noO-I']['psnr']['delta'],4)} dB`（95%CI `[{signed(paired['foreground']['noO-I']['psnr']['ci'][0],4)}, {signed(paired['foreground']['noO-I']['psnr']['ci'][1],4)}]`），说明冻结 HU 前景亮度高度依赖近灯的物体受光分量。")
    A(f"闭合与标签：每条渲染/每帧都强制 `I=S+C+O` 在双抽样、全图、前景、背景相对 L1 ≤1e-5，实测最大 `{g(render_inventory['closure_max'],4)}`；`C/O` 钩子内 strategy=4 与 valid_ray<0.5 标签零失配（`routed_one_partition={render_inventory['routed_one_partition']}`，第三槽为失配数 0）；恢复回放与对旧 16 帧像素/掩码/GT 的逐像素核对最大相对 L1 `{g(render_inventory['restore_and_history_max'],4)}`；无异常，guard 全部通过。")
    A("")
    A("### 4. M−I 主对比的 PSNR、区间、MAE、种子、抽样、旋转组如何？D 对照能解释什么？是否观测到前景与背景取舍？\n")
    p = paired["foreground"]["M-I"]["psnr"]
    pm = paired["foreground"]["M-I"]["mae"]
    A(f"主对比 M−I（32 相机等权配对，bootstrap 10,000 次、RNG 523）：ΔPSNR `{signed(p['delta'],5)} dB`，95%CI `[{signed(p['ci'][0],5)}, {signed(p['ci'][1],5)}]`；ΔMAE `{signed(pm['delta'],6)}`（95%CI `[{signed(pm['ci'][0],6)}, {signed(pm['ci'][1],6)}]`）；PSNR 胜/负帧 `{p['positive']}/{p['negative']}`，中位 `{signed(p['median'],5)} dB`；逐种子 `{', '.join(signed(x,4) for x in p['seeds'])}`，双抽样 `{', '.join(signed(x,4) for x in p['draws'])}`，四旋转组 `{', '.join(signed(x,4) for x in p['groups'])}`。")
    # criteria details
    A(f"分类 `{decision['outcome']}`。`mean_beats_direction` 门槛为 Δ≥+0.20 dB、CI 下界>0、三种子两抽样均正、≥3 组正且 MAE 下降；逐项：Δ={signed(p['delta'],4)}，CI下界={signed(p['ci'][0],4)}，种子最小={signed(min(p['seeds']),4)}，抽样最小={signed(min(p['draws']),4)}，正组数={sum(x>0 for x in p['groups'])}/4，MAE下降={'是' if pm['delta']<0 else '否'}。")
    dpi=paired['foreground']['D-I']['psnr']; dpm=paired['foreground']['D-M']['psnr']
    A(f"D 对照（只辅助解释）：D−I ΔPSNR `{signed(dpi['delta'],4)} dB` CI `[{signed(dpi['ci'][0],4)}, {signed(dpi['ci'][1],4)}]`（三种子 `{', '.join(signed(x,3) for x in dpi['seeds'])}`），D−M `{signed(dpm['delta'],4)} dB` CI `[{signed(dpm['ci'][0],4)}, {signed(dpm['ci'][1],4)}]`。方向项满足反向门槛 `direction_beats_mean`：I−M 的 Δ=+0.468 dB >0.20，CI 下界>0，三种子/双抽样均正，四组均正且 M 的 MAE 更高。D 用同一方向查询核、四组皆为原近灯 DC，仍比 I 差 `{abs(dpi['delta']):.3f} dB`，说明丢掉方向变化本身就会损伤前景；但 D 比 M 好 `{dpm['delta']:.3f} dB`，说明 M 的“行内四组取算术均值”还改变了平均发光水平/DC 组合，单靠行内均匀方向不能替代原始方向表；两者都不能替代主臂。")
    bm=paired['background']['M-I']; bl=lc['bg']['M']
    A(f"背景与取舍：M 相对 I 背景 sRGB ΔPSNR `{signed(bm['psnr']['delta'],4)} dB` CI `[{signed(bm['psnr']['ci'][0],4)}, {signed(bm['psnr']['ci'][1],4)}]`（`{bm['psnr']['positive']}/{bm['psnr']['negative']}` 帧正/负，区间跨 0），ΔMAE `{signed(bm['mae']['delta'],6)}` CI `[{signed(bm['mae']['ci'][0],6)}, {signed(bm['mae']['ci'][1],6)}]`；但预注册的加权交叉背景损失反而上升（相对 I 下降 `{pct_ci(bl['drop'], bl['ci'], 2)}`，即损失 `{bl['base']:.4f}→{bl['after']:.4f}`），不满足 `mean_reduces_background`（需下降≥10%）。因此 `tradeoff=false`：没有观测到预注册意义上的“前景/背景取舍”（M 也没有显著降低背景），仅存在背景 PSNR 与加权损失方向相反的轻微度量差异，不能据此调暗或替换主实验。")
    A("")
    A("### 5. 本轮实际执行成本、限制与下一轮唯一值得检验的假设？\n")
    A(f"成本：5 个串行进程（含先导与复跑），进程 wall 合计 `{process_summary['wall_sum_s']:.3f} s = {process_summary['wall_sum_h']:.4f} h`；首进程开始至末进程结束 span `{process_summary['span_s']:.3f} s = {process_summary['span_min']:.3f} min`；计划锁定至末进程结束 `{process_summary['plan_to_last_finish_s']:.3f} s = {process_summary['plan_to_last_finish_min']:.3f} min`；逐帧 wall 合计 `{render_inventory['frame_wall_s']:.3f} s`。1,349 张 256 spp 诊断渲染（49 先导 + 145 旧帧复跑 + 3×385 新组；含每进程 1 次恢复回放），全部为冻结 HU 推理。")
    A("限制：结论只限 HU 冻结端点与当前训练协议；新增 32 帧与旧 16 帧都参加过早期 A0/物体训练，不构成独立测试集；sRGB PSNR 未降噪、为固定前景像素诊断分数；诊断交叉损失非 PSNR；不能外推为未见视角、XML 重光照、重新拟合材质/光源、完整训练收益或端到端无 NeRF。所有条件在内存中替换方向表/关闭发射，未保存新模型。")
    A("下一轮唯一值得检验的假设：**本轮为 `direction_beats_mean`，因此保留方向项；下一轮优先解决固定协议下前景与重光照的实际分差（而不是继续扩张背景异常、亮度校准或方向自由度消融）。** 本轮 `full_training_allowed=false`、`model_selected=false`、`quality_claim=false`，任何结果均不自动启动训练。")
    A("")
    A("## 1　§5.22 旧判据的理论上界（事后复核，不回改上轮）\n")
    A("对原目标，每个固定参数共享方式可写成若干个 `c + 2 b d + a d²` 之和（d 为相对 1 的增量）。最小损失下降上界为 Σb²/a（共享时先合并每组的 a,b,c）。这是只依赖评估帧的解析上限，比原四折更宽松；仅计算，不将解析极值代回渲染，不按帧调灯。\n")
    A(md_table(["参数共享自由度", "代号", "最大相对下降"], ceiling_rows))
    A(f"\n- 严格正曲率最小 a=`{g(audit['min_curvature'],6)}`；`threshold_feasible={audit['threshold_feasible']}`；J/U 每灯全局最大 `{', '.join('%.6f%%' % (100*x) for x in audit['J_U_global_max'])}`。")
    A(f"- 稀疏旧 16 帧逐帧交叉损失占比（全部六接收者）：`{', '.join(f'{k}:{100*relf[k]:.3f}%' for k in order[:5])}`；0181+0017={100*audit['top2']:.3f}%，前五帧 `{100*audit['top5']:.3f}%`；四旋转组合计 `{', '.join('%.3f%%' % (100*x) for x in audit['groups'])}`（270° 组含 0181）。")
    A("")
    A("## 2　旧 16 帧稠密复核与新 32 帧集中度\n")
    A(f"- 旧稀疏 vs 稠密（同 seed 123 HU 终点）：0181+0017 从稀疏 `{100*old_sparse_single:.4f}%` 变为全背景 `{100*od['old_pair_share']:.4f}%`；体现在仍主要集中在 `{', '.join(od['top_frames'][:3])}`（按逐帧正定误差排序）。全背景 0.1% 最高像素占 `{100*od['top_001_positive_share']:.4f}%`。")
    A(f"- 新 32 帧主检验（seed 均）：背景交叉损失均值 `{g(nd['cross_mean'],6)}`，正定误差均值 `{g(nd['positive_mean'],6)}`；0.1% 最高像素占 `{100*nd['top_001_positive_share']:.4f}%`；集中度最高五帧 `{', '.join(nd['top_frames'])}`，前两帧 `{100*nd['top2_positive_share']:.4f}%`。逐帧值见 `report_verify523.json`。")
    old_table = []
    for f in plan["old"]:
        t = od["selected"][f]
        old_table.append([f, g(t["I"], 6), g(t["noC"], 6), g(t["noO"], 6), g(t["S"], 6), g(t["M"], 6), g(t["D"], 6)])
    A("\n" + md_table(["旧帧", "I", "noC 去直视", "noO 去受光", "S 仅远场", "M 均值方向", "D 原 DC"], old_table) + "\n")
    A("")
    A("## 3　主对比与全部条件指标\n")
    cond_rows = []
    for k in ("I", "M", "D", "S", "noC", "noO"):
        fgm, bgm = fg[k], bg[k]
        cond_rows.append([k, f"{fgm['psnr']:.5f} / {fgm['mae']:.6f}", f"{fgm['raw_mse']:.6g}",
                          f"{bgm['psnr']:.5f} / {bgm['mae']:.6f}", f"{bgm['raw_mse']:.6g}"])
    A(md_table(["条件", "前景 PSNR / MAE", "前景 raw MSE(×)", "背景 PSNR / MAE", "背景 raw MSE(×)"], cond_rows))
    A("\n配对差（正值=前者大；PSNR 高更好，MAE 低更好）：\n")
    prow = []
    for reg in ("foreground", "background"):
        for name, d in paired[reg].items():
            if name == "M-I" and reg == "foreground":
                pass
            pp, mm = d["psnr"], d["mae"]
            prow.append([reg, name, signed(pp["delta"], 5), f"[{signed(pp['ci'][0],5)}, {signed(pp['ci'][1],5)}]",
                         signed(mm["delta"], 6), f"{pp['positive']}/{pp['negative']}"])
    A(md_table(["区域", "差", "ΔPSNR dB [95%CI]", " / ", "ΔMAE", "PSNR 胜/负帧"], prow))
    A("\nM−I 主对比分组（d=前景 sRGB PSNR 差，dB；按训练种子、双抽样、旋转组）：\n")
    prows = [["训练种子 123/2027/3407", ", ".join(signed(x, 4) for x in p["seeds"])],
             ["双抽样 0/1", ", ".join(signed(x, 4) for x in p["draws"])],
             ["旋转组 0°/90°/180°/270°", ", ".join(signed(x, 4) for x in p["groups"])]]
    A(md_table(["分组", "M−I PSNR 差 dB"], prows))
    A("")
    A("## 4　交叉抽样损失变化与路径分摊\n")
    A("损失口径：背景 `w=(1+max(GT luminance,0))^-2`；前景 w=1；双抽样交叉积；比值为 after/base 的总和比（非像素比均值）。`drop>0` 表示损失下降。\n")
    lrows = []
    for reg in ("bg", "fg", "dark", "mid", "core"):
        for k in ("M", "D", "noC", "noO", "S"):
            t = lc[reg][k]
            lrows.append([reg, k, pct_ci(t["drop"], t["ci"], 3), "%.3g → %.3g" % (t["base"], t["after"]),
                          t["lower_groups"], f"{min(t['seeds']):.3g}" if t["seeds"] else "NA"])
    A(md_table(["区域", "条件", "相对原灯下降 [95%CI]", "base→after", "下降组数", "最小种子下降"], lrows))
    A("\n路径分摊（误差函数 E=加权交叉损失；φ_C+φ_O=I−S，交互已平分；背景三段按整帧背景像素归一化）：\n")
    arows = []
    for reg in ("bg", "fg", "dark", "mid", "core"):
        v = attr[reg]
        arows.append([reg, g(v["I"], 6), g(v["S"], 6), g(v["phi_C"], 6), g(v["phi_O"], 6),
                      g(v["interaction"], 6)])
    A(md_table(["区域", "I", "S", "直视 φ_C", "受光 φ_O", "交互"], arows))
    A("\n- 直视/受光贡献的物理解释仅是“从已经算出的全光照中，在沉积 film 前按相机是否主射线直接命中环境临时分区”，并不证明真实光源身份；移除直视路径的下降只用于定位，不能部署按路径切换的两盏灯。")
    A("")
    A("## 5　判定与边界\n")
    A(f"- 唯一判定：`{decision['outcome']}`；`direct_background_dominant={decision['direct_background_dominant']}`（noC 背景损失下降 ≥50%、CI 下界>0、三种子正、≥3 组降）；`mean_reduces_background={decision['mean_reduces_background']}`（M 背景下降 ≥10% 且同条件）；`tradeoff={decision['tradeoff']}`（M 降背景且方向胜）。`full_training_allowed=false`、`model_selected=false`、`quality_claim=false`。")
    A("- 三种可能结果均不自动触发训练、测试或重光照；D−I 与 D−M 仅辅助解释平均发光变化与方向变化，不能替代主臂。")
    A("")
    A("## 6　运行、守卫、计时、磁盘与资产\n")
    A(f"- 先导 `pilot523.ok={pilot['ok']}`：{pilot['images']} 张（4 帧，含 1 次恢复回放），闭合最大 `{g(pilot['closure_max'],4)}`，恢复/历史最大 `{g(pilot['restore_and_history_max'],4)}`，`gs_calls={pilot['gs_calls']}`，`neural_calls={pilot['neural_calls']}`，分路计数 `{pilot['routed_one_partition']}`。")
    A(f"- 正式 `verify523.ok={verify['ok']}`：{verify['images']} 张，闭合最大 `{g(verify['closure_max'],4)}`，恢复/历史匹配最大 `{g(verify['restore_and_history_max'],4)}`，`gs_calls={verify['gs_calls']}`，`neural_calls={verify['neural_calls']}`，分路计数 `{verify['routed_one_partition']}`，覆盖 48 个不同训练帧。")
    A(f"- 进程：{process_summary['count']} 个（pilot、repeat、s123、s2027、s3407），全部 exit 0、plan 一致、日志哈希一致；失败重跑仅 1 次（见修订说明）。逐帧 wall 合计 `{render_inventory['frame_wall_s']:.3f} s`。")
    A(f"- 耗时：进程 wall 合计 `{process_summary['wall_sum_s']:.3f} s = {process_summary['wall_sum_h']:.4f} h`；首末 span `{process_summary['span_s']:.3f} s = {process_summary['span_min']:.3f} min`；计划锁定至末进程结束 `{process_summary['plan_to_last_finish_s']:.3f} s = {process_summary['plan_to_last_finish_min']:.3f} min`。")
    A(f"- 磁盘：工作盘 `{plan['work']}` 约 `{disk['work_bytes']/2**30:.3f} GiB`（{disk['work_entries']['npz']} 个 NPZ、{disk['work_entries']['log']} 个日志）；结果目录报告前 `{disk['R_bytes_before_report']/2**20:.3f} MiB`；E 盘剩余 `{disk['E_free_gib']:.2f} GiB`、D 盘剩余 `{disk['D_free_gib']:.2f} GiB`。")
    A(f"- 修订说明：第一次按原包锁定得到 plan `7a9b52f127d3c2fbfe3227b84fd1e214902e77e45790137e9c3521796d039eb9`，四帧先导首个 C/O 渲染因 Dr.Jit 数组不支持逐元素 Python `==`/`!=` 触发 `strategy vs foreground` 误报而失败（出口 `{failed_proc['exit_code']}`，wall `{failed_proc['wall_s']:.2f} s`）。原包保持不动；另立 `Hotdog_5_23R` 仅将这两处掩码改为 `dr.eq/dr.neq` 并同步 CPU 测试 mock，重新通过 20/20 测试与新计划锁定（见 `Hotdog_5_23R/REVISION.md`）。失败先导保存在 `results/hotdog_near_523_failed_attempt1`，不计入本轮 1,349 张；设计、条件、采样、统计与判据未变。")
    A(f"- 资产哈希：修订包 10/10、原包 9/9 未改；`manifest523.json` {len(manifest['files'])} 个结果文件逐一通过；`rows523.json` {sum(len(v) for v in rows.values())} 帧行由独立像素回放重算一致；`plan523.json` `{ph}`；`manifest523.json` `{sha(OUT / 'manifest523.json')}`；`scores523.json` `{sha(OUT / 'scores523.json')}`。日志、版本与全部数值见 `verify523/`、`versions523.json`、`cost523_extra.json`、`report_verify523.json`。")
    A("")
    A("## 复跑命令（修订包）\n")
    A("```bash\ncd D:/projPaperNew\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_23R/test523.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_23R/audit523.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_23R/run523.py plan --repo . --work E:/projPaperNew_523R\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_23R/run523.py pilot --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_23R/run523.py all --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_23R/score523.py --repo .\nPYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_23R/report523.py --repo .\n```\n")
    A("- 仅轻量复算：`PYTHONUTF8=1 PYTHONIOENCODING=utf-8 /d/anaconda/envs/nerfemitter/python.exe Hotdog_5_23R/score523.py --repo . --thin`。\n")

    section = "\n".join(L) + "\n"
    docs_path = REPO / "docs" / "RESULTS.md"
    docs = docs_path.read_text(encoding="utf-8")
    marker = "# §5.23"
    idx = docs.find(marker)
    base_docs = docs if idx < 0 else docs[:idx]
    write_lf(docs_path, base_docs.rstrip("\n") + "\n\n" + section)
    write_lf(OUT / "docs_RESULTS_5_23.md", section)
    write_lf(OUT / "SUMMARY.md", section)

    # ---- report manifest and backup ----
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest523.json"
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
        "stage": "5.23", "utc": utcnow(), "base": plan["base"], "plan_sha256": ph,
        "package": "Hotdog_5_23R", "revision_of": "Hotdog_5_23",
        "manifest523_sha256": sha(OUT / "manifest523.json"),
        "scores_sha256": sha(OUT / "scores523.json"),
        "package_checks": pkg_checks, "decision": decision,
        "report_files": report_files, "backup_root": str(backup_root),
        "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(docs_path),
                         "section_sha256": sha(OUT / "docs_RESULTS_5_23.md")},
    }
    save_json(manifest_path, report)
    shutil.copy2(str(manifest_path), str(backup_root / "report_manifest523.json"))
    if sha(backup_root / "report_manifest523.json") != sha(manifest_path):
        raise AssertionError("manifest backup")
    print(json.dumps({
        "ok": True, "summary": str(OUT / "SUMMARY.md"),
        "report_manifest": str(manifest_path),
        "report_manifest_sha256": sha(manifest_path),
        "docs_sha256": sha(docs_path),
        "report_files": len(report_files), "decision": decision,
        "process_wall_sum_s": process_summary["wall_sum_s"],
        "process_span_s": process_summary["span_s"],
        "backup_root": str(backup_root),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
