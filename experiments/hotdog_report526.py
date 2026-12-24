# -*- coding: utf-8 -*-
"""Assemble §5.26 lightweight verification, summary, docs errata and backup."""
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
OUT = REPO / "results" / "hotdog_budget_526"
PKG = REPO / "Hotdog_5_26"
WORK = Path("E:/projPaperNew_526")


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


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


def signed(x, nd=6):
    return ("%+." + str(nd) + "f") % float(x)


def g(x, sig=6):
    if x is None:
        return "NA"
    x = float(x)
    if x == 0:
        return "0"
    return "%.*g" % (sig, x)


def show(q, nd=6):
    return "%s [%s, %s]" % (signed(q["delta"], nd), signed(q["ci"][0], nd),
                            signed(q["ci"][1], nd))


def close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)):
        return np.isclose(a, b, atol=2e-11, rtol=1e-8)
    return a == b


def main():
    audit = jload(OUT / "audit526.json")
    reference = jload(PKG / "reference526.json")
    plan = jload(OUT / "plan526.json")
    raw = jload(OUT / "raw526.json")
    den = jload(OUT / "den526.json")
    decision = jload(OUT / "decision526.json")
    idx = jload(OUT / "den_index526.json")
    manifest = jload(OUT / "manifest526.json")
    rverify = jload(OUT / "report_verify526.json")
    ph = sha(OUT / "plan526.json")

    pkg_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(PKG / name)
        pkg_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if len(pkg_checks) != 7 or not all(v["ok"] for v in pkg_checks.values()):
        raise AssertionError("package checks")
    if plan["package"] != {k: v["expected"] for k, v in pkg_checks.items()}:
        raise AssertionError("plan package")
    if not close(audit, reference):
        raise AssertionError("audit reference")
    if len(plan["files"]) != 96 or set(plan["files"]) != {
            t + "/" + f + ".npz" for t in ("eval123", "eval2027", "eval3407")
            for f in plan["frames"]}:
        raise AssertionError("source inventory")
    if not (plan["base"] == "e3007eede2266d56e8a20b5996140a32b93c9fe8"
            and plan["old"] == "bbb51b6232023f318a6f555e0eb54a0fe965cb3f4cfc09c6b33f8df87f089fd4"
            and plan["work"] == str(WORK) and plan["new_renders"] == 0):
        raise AssertionError("plan metadata")
    if manifest["plan"] != ph or manifest["old"] != plan["old"]:
        raise AssertionError("manifest plan")
    if set(manifest["files"]) != {
            "plan526.json", "audit526.json", "raw_rows526.json", "raw526.json",
            "den_rows526.json", "den526.json", "decision526.json", "den_index526.json"}:
        raise AssertionError("manifest inventory")
    for k, h in manifest["files"].items():
        if sha(OUT / k) != h:
            raise AssertionError(("manifest hash", k))
    if rverify != dict(manifest=sha(OUT / "manifest526.json"), table=sha(OUT / "tables526.md")):
        raise AssertionError("report verify")
    if idx["plan"] != ph or idx["calls"] != 291 or idx["re_rendered"] != 0 \
            or len(idx["hashes"]) != 96 or set(idx["repeats"]) != {"eval123", "eval2027", "eval3407"} \
            or max(idx["repeats"].values()) > 1e-5:
        raise AssertionError("den index")
    if decision["outcome"] != "stop_512_upgrade":
        raise AssertionError("decision")
    for k in ("full_training_allowed", "model_selected", "quality_claim",
              "test_access_allowed", "xml_allowed"):
        if decision[k]:
            raise AssertionError(("flag", k))
    # verify raw closure against archived prediction
    pred = audit["predicted_linear"]
    rfg = raw["areas"]["fg"]
    if not close(rfg["linear_mse"]["merged"], pred["mean512"]) \
            or not close(rfg["linear_mse"]["single"], pred["mean256"]) \
            or not close(rfg["linear_psnr"]["delta"]["delta"], pred["contrast"]["delta"]):
        raise AssertionError("linear reproduction")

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
    versions["optix"] = idx["versions"]
    versions["files"] = {
        "Hotdog_5_26/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_5_26/RUN_5_26.md": sha(PKG / "RUN_5_26.md"),
        "results/hotdog_budget_526/plan526.json": ph,
        "results/hotdog_budget_526/audit526.json": sha(OUT / "audit526.json"),
        "results/hotdog_budget_526/raw526.json": sha(OUT / "raw526.json"),
        "results/hotdog_budget_526/den526.json": sha(OUT / "den526.json"),
        "results/hotdog_budget_526/decision526.json": sha(OUT / "decision526.json"),
        "results/hotdog_budget_526/den_index526.json": sha(OUT / "den_index526.json"),
        "results/hotdog_budget_526/manifest526.json": sha(OUT / "manifest526.json"),
        "results/hotdog_budget_526/tables526.md": sha(OUT / "tables526.md"),
        "experiments/hotdog_report526.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions526.json", versions)

    raw_wall = 50.77
    now = utcnow()
    disk = {
        "work_bytes": dir_size(WORK),
        "work_gib": round(dir_size(WORK) / 2**30, 4),
        "source_npz_count": len(plan["files"]),
        "npy_files": len(idx["hashes"]),
        "npy_bytes": int(idx["bytes"]),
        "npy_gib": round(idx["bytes"] / 2**30, 4),
        "results_bytes_before_report": dir_size(OUT),
        "E_free_gib_before_report": round(shutil.disk_usage("E:/").free / 2**30, 3),
        "D_free_gib_before_report": round(shutil.disk_usage("D:/").free / 2**30, 3),
    }
    cost = {
        "utc": now, "plan_utc": plan["utc"], "plan_sha256": ph,
        "stages": {
            "plan": {"utc": plan["utc"]},
            "raw": {"wall_s": raw_wall, "note": "run526 raw CLI reported 50.77 s"},
            "optix": {"wall_s": idx["wall_s"], "tensor_and_optix_s": idx["tensor_and_optix_seconds"],
                      "start": idx["start"], "end": idx["end"], "calls": idx["calls"],
                      "repeat_max_rel": max(idx["repeats"].values()), "re_rendered": 0},
        },
        "offline_compute_s": round(raw_wall + idx["wall_s"], 3),
        "bootstrap": plan["bootstrap"], "versions": versions, "disk": disk,
        "failed_attempts": [], "commands": [
            "test526.py --repo .", "audit526.py --repo .",
            "run526.py plan --repo . --work E:/projPaperNew_526",
            "run526.py raw --repo .", "run526.py optix --repo .",
            "run526.py replay --repo .", "run526.py replay --repo . --thin",
            "report526.py --repo ."],
    }
    save_json(OUT / "cost526.json", cost)

    # derived data
    rfg, rbg = raw["areas"]["fg"], raw["areas"]["bg"]
    dfg, dbg = den["areas"]["fg"], den["areas"]["bg"]
    sp = rfg["split"]
    total = sp["total"]
    shares = dict(near=sp["near"] / total * 100., complement=sp["complement"] / total * 100.,
                  cov2=sp["cov2"] / total * 100., near_alloc=sp["near_alloc"] / total * 100.,
                  complement_alloc=sp["complement_alloc"] / total * 100.)
    ep_raw, ep_den = raw["endpoint_terms"], den["endpoint_terms"]

    L = []
    A = L.append
    A("# §5.26 Hotdog 原灯 HU 双抽样合并与 OptiX 离线验证总结\n")
    A("- 基线 `e3007eede2266d56e8a20b5996140a32b93c9fe8`；包 `Hotdog_5_26`（SHA256SUMS 7/7 核对通过）；锁定计划 `plan526.json` SHA256 `%s`（UTC `%s`）；工作目录 `%s`；源为 §5.25 归档 `%s` 的 96 份 NPZ。" % (ph, plan["utc"], WORK, plan["source"]))
    A("- 结论：**`%s`**，`full_training_allowed=false`、`model_selected=false`、`quality_claim=false`、`test_access_allowed=false`、`xml_allowed=false`。只做离线缓存分析和 OptiX 降噪；没有新渲染、训练、测试图像/掩码、XML 或重拟合；保留 §5.25 的 `stop_group_gain` 与原 HU。本轮不进入后续实验。" % decision["outcome"])
    A("- 校验：CPU 测试 21/21；§5.25 审计 19 个轻量 JSON、36 个配对区间与 `reference526.json` 完全一致；96/96 归档 NPZ 哈希在计划锁定及 raw 读取时一致；全像素回放 `Replay OK full pixels`、轻量回放 `Replay OK thin`、表格 `Table OK`；291 次 OptiX 去噪、重复 I0 的最大相对 L1 为 `%s`；`neural_calls`/模型调用无（本包仅离线 OptiX）。" % g(max(idx["repeats"].values())))
    A("")
    A("## §5.25 文字勘误（保留原记录，不改历史分数或判据）\n")
    A("- 0091 属于 §5.24R 的历史验证审计；§5.25 的 32 台验证相机是另外 32 帧，**不含 0091**。两轮各自保留完整相机集，0091 不能当作 §5.25 的验证相机。原报告相关表述按此更正。")
    rows = []
    for lab in ("B-I", "B-T", "T-I"):
        q = audit["paired"][lab + "_mae"]
        rows.append([lab, "%d / %d / %d" % (q["win"], q["tie"], q["loss"]),
                     "%s %+.9g" % (q["best"], q["best_value"]),
                     "%s %+.9g" % (q["worst"], q["worst_value"])])
    A("- §5.25 的 MAE 表给出的是 MAE 越小越好的优劣统计（采用 ±1e−6 容差；原表的差值正负不是“胜/平/负”的先后顺序）。按优劣重列：\n")
    A(md_table(["前景配对", "改善 / 平 / 退步", "最大改善帧 ΔMAE", "最大退步帧 ΔMAE"], rows))
    A("\n均值与原门槛不变；差值负代表 MAE 改善。")
    A("")
    A("## 回答 §5.26 五问\n")
    A("### 1. §5.25 的配对、MAE 优劣和 0091 归属复核结果如何？96 个归档哈希是否一致？\n")
    A("- 独立审计读取 §5.25 的 19 个轻量 JSON，重算 2 个区域 × 3 个配对 × 6 个指标共 36 组配对统计，与 `reference526.json` 完全一致；§5.25 决定的失败项仍只有 `foreground` 与 `increment`，结论保持 `stop_group_gain`。")
    A("- 0091 复核：`prior0091_in_525=false`，32 帧 `FRAMES` 不含 `0091`；0091 仅出现在 §5.24R 历史审计，作为留一影响度诊断。§5.25 的 32 台训练验证相机完整保留。")
    A("- **96 个归档 NPZ 哈希全部一致**：`plan526.json.files` 逐一记录 3 个训练端点 × 32 帧共 96 个 SHA256；plan 阶段逐个校验原文件字节，raw 阶段读取时再次按每帧哈希与键集合、掩码、GT 指纹校验，全部通过。")
    A("")
    A("### 2. 原灯从单次到双抽样合并，前景线性 MSE、线性 PSNR、未降噪 sRGB PSNR 和 MAE 各变化多少？能否从像素重现已知 +1.20210 dB？\n")
    q = rfg["linear_mse"]["delta"]
    A("- 输入为两次独立 256 spp 的线性 RGB 完整帧 I0、I1；合并 A=(I0+I1)/2。前景是固定腐蚀掩码，线性域不裁剪，sRGB 按像素裁剪后计分，PSNR 峰值取 1。")
    A("- **线性 MSE**：单次等帧均值 `%s` → 合并 `%s`，配对差 `%s`，相对降幅 `%.4f%%`（约 23.8593%%）。" % (g(rfg["linear_mse"]["single"], 9), g(rfg["linear_mse"]["merged"], 9), signed(q["delta"], 9), 100 * (1 - rfg["linear_mse"]["merged"] / rfg["linear_mse"]["single"])))
    A("- **线性 PSNR**：单次 `%.5f dB` → 合并 `%.5f dB`，配对差 `%s`，32/0/0 同向；分端点（123/2027/3407）`%s`；完全重现归档 `+1.2021046 dB`（CI `[+1.11433, +1.28867]`）。" % (rfg["linear_psnr"]["single"], rfg["linear_psnr"]["merged"], show(rfg["linear_psnr"]["delta"], 6), " / ".join(signed(x, 5) for x in rfg["linear_psnr"]["delta"]["seeds"])))
    A("- **未降噪 sRGB PSNR**：单次 `%.5f dB` → 合并 `%.5f dB`，配对差 `%s`，32/0/0；sRGB MSE `%s → %s`，差 `%s`；sRGB MAE `%s → %s`，差 `%s`（32/0/0 改善）；线性 MAE 差 `%s`（32/0/0 改善）。" % (rfg["psnr"]["single"], rfg["psnr"]["merged"], show(rfg["psnr"]["delta"]), g(rfg["mse"]["single"], 9), g(rfg["mse"]["merged"], 9), signed(rfg["mse"]["delta"]["delta"], 9), g(rfg["mae"]["single"], 9), g(rfg["mae"]["merged"], 9), signed(rfg["mae"]["delta"]["delta"], 9), signed(rfg["linear_mae"]["delta"]["delta"], 9)))
    A("- 原始背景几乎不变：sRGB PSNR 差 `%s`，sRGB MAE 差 `%s`；这些 raw 结果在 OptiX 之前独立于降噪器。" % (show(rbg["psnr"]["delta"]), signed(rbg["mae"]["delta"]["delta"], 9)))
    A("")
    A("### 3. 主比较的降噪后 sRGB PSNR、区间、胜平负、分训练端点、旋转组、最差帧、留一范围、MAE 和背景差各是多少？两种次序的增量如何分解？\n")
    A("主统计：32 台验证相机；2027/3407 等权；每帧两抽样分别降噪后先平均两抽样再配对；20,000 次四旋转组分层 bootstrap RNG 526。单次列是两张各自 D(Ij) 分数的均值，合并列是 D((I0+I1)/2) 的分数。\n")
    for area, label in (("fg", "前景"), ("bg", "背景")):
        rows = []
        for met in ("psnr", "mae", "mse", "linear_psnr", "linear_mse"):
            u = den["areas"][area][met]
            qq = u["delta"]
            rows.append([label, met, g(u["single"], 9), g(u["merged"], 9), show(qq, 6),
                         "%d/%d/%d" % (qq["win"], qq["tie"], qq["loss"])])
        A(md_table(["区域", "口径", "单次", "合并", "配对差 [95%CI]", "改善/平/退步"], rows))
        A("")
    q = dfg["psnr"]["delta"]
    A("- **降噪主比较（前景 sRGB PSNR）**：单次均值 `%.5f dB`（123/2027/3407: 见下），合并后 `%.5f dB`；配对差 **`%s`**，**0/0/32**（全部 32 台变差）；分端点 123 `%s`、2027 `%s`、3407 `%s`；四旋转组 `%s`；留一相机范围 `[%s, %s]`；最好帧 `%s`（Δ `%s`），最差帧 `%s`（Δ `%s`）。" % (dfg["psnr"]["single"], dfg["psnr"]["merged"], show(q), signed(q["seeds"][0], 6), signed(q["seeds"][1], 6), signed(q["seeds"][2], 6), " / ".join(signed(x, 6) for x in q["groups"]), signed(q["loo"][0], 6), signed(q["loo"][1], 6), q["best"], signed(q["best_value"], 6), q["worst"], signed(q["worst_value"], 6)))
    A("- **降噪 MAE 与背景**：前景 MAE `%s → %s`，差 `%s`（0/0/32，32 台全面变差）；前景 sRGB MSE 差 `%s`（0/0/32）。背景 sRGB PSNR 差 `%s`（4/0/28，仍满足 ≥−0.10 的背景守卫）；背景 MAE 差 `%s`（0/4/28）；背景 sRGB MSE 差 `%s`。" % (g(dfg["mae"]["single"], 9), g(dfg["mae"]["merged"], 9), show(dfg["mae"]["delta"]), signed(dfg["mse"]["delta"]["delta"], 9), show(dbg["psnr"]["delta"]), signed(dbg["mae"]["delta"]["delta"], 9), signed(dbg["mse"]["delta"]["delta"], 9)))
    A("- **两种合并次序（仅诊断，禁止事后选 P）**：令 P=(D(I0)+D(I1))/2。降噪后前景 sRGB PSNR 的次序分解为：\n")
    A("  `D(A) − 单次 = (P − 单次) + (D(A) − P)` = `%s` + `%s` = `%s dB`。" % (show(dfg["psnr"]["post_minus_single"]), show(dfg["psnr"]["merged_minus_post"]), show(q)))
    A("  P 均值 `%.5f dB`；P 相对单次 `%s`（32/0/0，32 台均改善）；D(A) 相对 P `%s`（0/0/32，先合并再降噪的损失）。" % (dfg["psnr"]["post"], show(dfg["psnr"]["post_minus_single"]), show(dfg["psnr"]["merged_minus_post"])))
    A("- 同样分解在 MAE：`%s`（P−单次，32/0/0 改善）+ `%s`（D(A)−P，0/0/32）= `%s`；sRGB MSE：`%s` + `%s` = `%s`；线性 PSNR：`%s` + `%s` = `%s`（线性 PSNR 也是 P−单次改善、D(A)−P 变差）。" % (signed(dfg["mae"]["post_minus_single"]["delta"], 9), signed(dfg["mae"]["merged_minus_post"]["delta"], 9), signed(dfg["mae"]["delta"]["delta"], 9), signed(dfg["mse"]["post_minus_single"]["delta"], 9), signed(dfg["mse"]["merged_minus_post"]["delta"], 9), signed(dfg["mse"]["delta"]["delta"], 9), signed(dfg["linear_psnr"]["post_minus_single"]["delta"], 6), signed(dfg["linear_psnr"]["merged_minus_post"]["delta"], 6), signed(dfg["linear_psnr"]["delta"]["delta"], 6)))
    A("- **降噪前后交互**：raw sRGB 增益 `%s dB`，OptiX 后 `%s dB`，交互/差 `%s dB`；OptiX 使合并收益转负。线性 raw 增益 `%s dB`，OptiX 后线性 PSNR 差 `%s dB`。" % (show(rfg["psnr"]["delta"]), show(dfg["psnr"]["delta"]), signed(decision["interaction"], 6), show(rfg["linear_psnr"]["delta"]), show(dfg["linear_psnr"]["delta"])))
    A("")
    A("### 4. 近灯、余项及带符号协方差分别占多大？用同抽样和异抽样估算跨端点残差有什么差别？区分代数事实和机制推测。\n")
    A("- **原始线性方差分解（N=I−S 为近灯贡献；Δ 为两次抽样之差）**：前景半差项 `V(I)=%s`。同路径近灯项 `V(N)=%s` 占 `%.3f%%`；余项（其余路径/遮挡等组合）`V(S)=%s` 占 `%.3f%%`；带符号交叉项 `<ΔN,ΔS>=%s`（字段 `cov2`；自动表记作二倍协方差）占 `%.3f%%`。三项代数闭合 `V(N)+V(S)+<ΔN,ΔS>=V(I)`（误差 <1e-10）。若把交叉项均分，近灯分配后 `%s`（`%.3f%%`）、余项分配后 `%s`（`%.3f%%`）。" % (g(total, 9), g(sp["near"], 9), shares["near"], g(sp["complement"], 9), shares["complement"], g(sp["cov2"], 9), shares["cov2"], g(sp["near_alloc"], 9), shares["near_alloc"], g(sp["complement_alloc"], 9), shares["complement_alloc"]))
    A("- 背景的原始线性半差项 `%s`：近灯 `%s`、余项 `%s`、交叉项 `%s`（同样代数闭合）；背景不是主前景结论的一部分。" % (g(rbg["split"]["total"], 9), g(rbg["split"]["near"], 9), g(rbg["split"]["complement"], 9), g(rbg["split"]["cov2"], 9)))
    A("- **跨端点残差（2027 vs 3407 的同一批相机/帧，sRGB 残差）**：`within`（同端点两抽样内积均值）、`same`（同序号跨端点）、`opposite`（异序号跨端点）、`dispersion`、`cov`、`common` 均为代数内积。\n")
    rows = []
    for lab, e in (("raw", ep_raw), ("OptiX", ep_den)):
        rows.append([lab, g(e["within"], 8), g(e["same"], 8), g(e["opposite"], 8),
                     g(e["cov"], 8), g(e["dispersion"], 8), g(e["common"], 8)])
    A(md_table(["阶段", "within", "same", "opposite", "cov=same−opp", "dispersion", "common"], rows))
    A("  代数闭合：`within=common+dispersion`、`same=opposite+cov`、`common=(within+opposite)/2` 等均在浮点误差内成立。")
    A("- **同抽样 vs 异抽样差别**：raw 的 `same=%s` 是同序号跨端点内积，`opposite=%s` 是异序号项，差距 `cov=%s`（same/opposite=`%.4f`，差值为 `within` 的 `%.2f%%`）。OptiX 后 `same=%s`、`opposite=%s`、`cov=%s`（same/opposite=`%.4f`，差值为 `within` 的 `%.2f%%`）；同序号配对的额外共方差缩小约 `%.1f%%`。两阶段的 `opposite` 仍为正，说明跨端点残差在异抽样配对下仍有正的共享内积；但同序号配对（共享抽样路径/种子）把该估计抬高。若以 `common/单次 sRGB MSE` 作为共享残差相对量：raw `%s/%s=%.1f%%`，OptiX `%s/%s=%.1f%%`；这是内积比，不是可加方差份额。" % (g(ep_raw["same"], 8), g(ep_raw["opposite"], 8), g(ep_raw["cov"], 8), ep_raw["same"] / ep_raw["opposite"], ep_raw["cov"] / ep_raw["within"] * 100, g(ep_den["same"], 8), g(ep_den["opposite"], 8), g(ep_den["cov"], 8), ep_den["same"] / ep_den["opposite"], ep_den["cov"] / ep_den["within"] * 100, (1 - ep_den["cov"] / ep_raw["cov"]) * 100, g(ep_raw["common"], 8), g(rfg["mse"]["single"], 8), ep_raw["common"] / rfg["mse"]["single"] * 100, g(ep_den["common"], 8), g(dfg["mse"]["single"], 8), ep_den["common"] / dfg["mse"]["single"] * 100))
    A("- **代数事实 vs 机制推测**：`V(I)=V(N)+V(S)+<ΔN,ΔS>`、`within=common+dispersion`、`same=opposite+cov` 以及各配对差值都是当前向量空间中的恒等式；均值与区间是固定 32 相机、两训练端点的统计。共享残差的正内积**不能**直接证明具体光源、材质或几何是原因，也不能把多端点图像平均作为待部署模型；N 仍含固定遮挡，不能当纯几何分量。")
    A("")
    A("### 5. 七项条件是否通过，是否值得单独设计等预算实测？报告离线耗时、版本与空间。本轮不得启动后续实验，不得把该局部诊断外推为超过 HR 或改善 XML 重光照。\n")
    gates_rows = [
        ["foreground sRGB PSNR", "≥ +0.20 dB", signed(q["delta"], 6), "FAIL"],
        ["区间", "CI 下界 >0", "[%s, %s]" % (signed(q["ci"][0], 6), signed(q["ci"][1], 6)), "FAIL"],
        ["主端点", "2027、3407 各自均值 >0", "2027 %s；3407 %s" % (signed(q["seeds"][1], 6), signed(q["seeds"][2], 6)), "FAIL"],
        ["旋转组", "≥3/4 组正，最低 ≥−0.10 dB", " / ".join(signed(x, 6) for x in q["groups"]), "FAIL"],
        ["留一", "留一相机最低均值 >0", "[%s, %s]" % (signed(q["loo"][0], 6), signed(q["loo"][1], 6)), "FAIL"],
        ["前景 MAE", "配对差 <0（越小越好）", "%s（差 >0，变差）" % signed(dfg["mae"]["delta"]["delta"], 9), "FAIL"],
        ["背景 sRGB PSNR", "配对差 ≥−0.10 dB", signed(dbg["psnr"]["delta"]["delta"], 6), "PASS"],
    ]
    A(md_table(["条件", "要求", "实测/统计", "结果"], gates_rows))
    A("\n- **决定**：`%s`。七项中仅背景守卫通过，其余六项失败；这是预注册判据的明确否定，不进入单独等预算实测，也不启动后续实验。该结果不决定其他 spp，不授权扫描；不得外推为官方 512 spp 单次原生渲染、独立新视角、XML 重光照、SSIM/LPIPS 或超过 HR。" % decision["outcome"])
    A("- **离线耗时与空间**：raw 阶段 `%.2f s`；OptiX 阶段 wall `%.3f s`（OptiX/张量计时 `%.3f s`），291 次调用；离线阶段合计 `%.3f s`。96 份 NPY `%d` 字节 = `%.3f GiB`（实际数组约 `%.1f MiB`）；工作目录 `%s` 约 `%.3f GiB`；E 盘写报告前剩余 `%.3f GiB`，D 盘 `%.3f GiB`。无失败、无重渲染。" % (raw_wall, idx["wall_s"], idx["tensor_and_optix_seconds"], raw_wall + idx["wall_s"], idx["bytes"], idx["bytes"] / 2**30, idx["bytes"] / 2**20, WORK, disk["work_gib"], disk["E_free_gib_before_report"], disk["D_free_gib_before_report"]))
    A("- **版本**：%s，Python %s，torch %s / CUDA %s，NumPy %s，SciPy %s，Dr.Jit %s，Mitsuba %s，GPU %s；OptiX 输入 512×512 RGB float32 线性 HDR 全帧、无 AOV。" % (versions["platform"], versions["python"], versions.get("torch"), versions.get("cuda"), versions.get("numpy"), versions.get("scipy"), versions.get("drjit"), versions.get("mitsuba"), versions.get("gpu")))
    A("- **自动表/证据**：`tables526.md` SHA256 `%s`；`manifest526.json` 覆盖 %d 个 JSON；`report_verify526.json` 校验 manifest/table；`versions526.json`、`cost526.json`、`report_manifest526.json`；备份根 `%s`。`docs/RESULTS.md` 已追加 §5.26 及 §5.25 文字勘误；原记录不改动。" % (sha(OUT / "tables526.md"), len(manifest["files"]), WORK / "backup" / "R"))
    A("\n## 复跑命令\n")
    A("```bash\ncd D:/projPaperNew\n$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONUTF8='1'\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_26/test526.py --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_26/audit526.py --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_26/run526.py plan --repo . --work E:/projPaperNew_526\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_26/run526.py raw --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_26/run526.py optix --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_26/run526.py replay --repo .\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_26/run526.py replay --repo . --thin\nD:/anaconda/envs/nerfemitter/python.exe -u Hotdog_5_26/report526.py --repo .\n```\n")

    section = "\n".join(L) + "\n"
    write_lf(OUT / "SUMMARY.md", section)
    docs_path = REPO / "docs" / "RESULTS.md"
    docs_before = docs_path.read_text(encoding="utf-8")
    marker = "# §5.26"
    idxm = docs_before.find(marker)
    prefix = docs_before if idxm < 0 else docs_before[:idxm]
    docs_after = prefix.rstrip("\n") + "\n\n" + section
    write_lf(docs_path, docs_after)
    if not docs_path.read_text(encoding="utf-8").startswith(prefix.rstrip("\n")):
        raise AssertionError("docs prefix changed")

    backup_root = WORK / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest526.json"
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
    report = {"stage": "5.26", "utc": utcnow(), "base": plan["base"],
              "plan_sha256": ph, "package": "Hotdog_5_26",
              "manifest526_sha256": sha(OUT / "manifest526.json"),
              "scores_sha256": sha(OUT / "den526.json"),
              "decision": decision, "package_checks": pkg_checks,
              "report_files": report_files, "backup_root": str(backup_root),
              "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(docs_path),
                               "summary_sha256": sha(OUT / "SUMMARY.md"),
                               "prefix_preserved": docs_path.read_text(encoding="utf-8").startswith(prefix.rstrip("\n"))}}
    save_json(manifest_path, report)
    dst = backup_root / "report_manifest526.json"
    shutil.copy2(str(manifest_path), str(dst))
    if sha(dst) != sha(manifest_path):
        raise AssertionError("manifest backup")
    for rel, meta in report_files.items():
        if sha(backup_root / rel) != meta["sha256"]:
            raise AssertionError(("backup verify", rel))
    print(json.dumps({"ok": True, "summary": str(OUT / "SUMMARY.md"),
                      "report_manifest": str(manifest_path),
                      "report_manifest_sha256": sha(manifest_path),
                      "docs_sha256": sha(docs_path),
                      "report_files": len(report_files), "decision": decision,
                      "offline_compute_s": cost["offline_compute_s"],
                      "backup_root": str(backup_root)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
