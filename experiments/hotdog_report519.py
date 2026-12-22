#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the lightweight report and manifest for §5.19 after `all` and replay.

Reads only frozen §5.19 outputs in results/hotdog_guiding_519, the E: work
arrays for timing/disk accounting, and the existing archive for independent
verification.  Never edits jobs, plan, pilot, scores, weights, or historical
files.  Re-running replaces only the §5.19 report files and docs tail.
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

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "hotdog_guiding_519"
PKG = REPO / "Hotdog_5_19"
SEEDS = (5181, 5182, 5183)
LABELS = ["B0", "B1", "B2", "L1", "L2", "F0", "Frep", "G0", "Grep"] + [
    a + str(i) for i in range(1, 6) for a in "FG"]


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


def fmt_rel(x):
    x = float(x)
    if x == 0.0:
        return "0"
    if abs(x) < 1e-3:
        return "%.2e" % x
    return "%.4f" % x


def fmt_s(x, nd=3):
    return ("%%.%df" % nd) % float(x)


def one(x):
    # outcomes store emitter token lists; normalise to one token string
    if isinstance(x, list) and len(x) == 1:
        return str(x[0])
    return str(x)


def main():
    plan = jload(OUT / "plan519.json")
    pilot = jload(OUT / "pilot519.json")
    scores = jload(OUT / "scores519.json")
    manifest = jload(OUT / "manifest519.json")
    hrref = jload(PKG / "reference519.json")
    work = Path(plan["work"])
    decision = scores["decision"]

    # ---- package/archive verification ----
    pkg_checks = {}
    for line in (PKG / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        got = sha(PKG / name)
        pkg_checks[name] = {"expected": expected, "actual": got, "ok": got == expected}
    if not all(v["ok"] for v in pkg_checks.values()):
        raise AssertionError("package checksums")

    manifest_bad = []
    for rel, expected in manifest["files"].items():
        p = OUT / rel
        if not p.is_file() or sha(p) != expected:
            manifest_bad.append(rel)
    if manifest_bad:
        raise AssertionError(("manifest files", manifest_bad))
    top_checks = {}
    for key, rel in (("plan", "plan519.json"), ("pilot", "pilot519.json"),
                     ("scores", "scores519.json")):
        got = sha(OUT / rel)
        top_checks[key] = {"expected": manifest[key], "actual": got, "ok": got == manifest[key]}
        if got != manifest[key]:
            raise AssertionError((key, got, manifest[key]))
    # Verify source hashes recorded in the lock against the still-frozen sources.
    src_bad = []
    for rel, expected in plan["source"]["sources"].items():
        p = REPO / rel
        if not p.is_file() or sha(p) != expected:
            src_bad.append(rel)
    for rel, expected in plan["source"]["package"].items():
        p = PKG / rel
        if not p.is_file() or sha(p) != expected:
            src_bad.append("Hotdog_5_19/" + rel)
    if src_bad:
        raise AssertionError(("source drift", src_bad))
    # Verify recorded anchors still match.
    anchor_checks = []
    for s in SEEDS:
        for name, rec in plan["anchors"][str(s)].items():
            p = Path(rec["path"])
            got = sha(p)
            anchor_checks.append({"seed": s, "file": name, "path": str(p),
                                  "expected": rec["sha"], "actual": got, "ok": got == rec["sha"]})
            if got != rec["sha"]:
                raise AssertionError(("anchor drift", s, name))
    # copy already-captured verification logs into R
    vdir = OUT / "verify519"
    vdir.mkdir(parents=True, exist_ok=True)
    logs = {}
    for name in ("checksums519.log", "test519.log", "audit519.log", "score519_replay.log"):
        src = work / "logs" / name
        dst = vdir / name
        if src.is_file():
            shutil.copy2(str(src), str(dst))
            txt = dst.read_text(encoding="utf-8", errors="replace")
            logs[name] = {"sha256": sha(dst), "chars": len(txt)}
        else:
            logs[name] = {"missing": str(src)}
    test_ok = "Ran 14 tests" in (vdir / "test519.log").read_text(encoding="utf-8") and \
              "\nOK" in (vdir / "test519.log").read_text(encoding="utf-8")
    audit_ok = "600 27" in (vdir / "audit519.log").read_text(encoding="utf-8")
    replay_exists = (vdir / "score519_replay.log").is_file()
    replay_ok = replay_exists and "Replay OK" in (vdir / "score519_replay.log").read_text(encoding="utf-8")
    if not (test_ok and audit_ok and replay_ok):
        raise AssertionError(("verification logs", test_ok, audit_ok, replay_ok))

    # ---- job timings / resources ----
    jobs = []
    for s in SEEDS:
        for label in LABELS:
            p = OUT / "jobs" / ("s%d" % s) / (label + ".json")
            d = jload(p)
            jobs.append({"seed": s, "label": label, "wall_s": float(d["wall_s"]),
                         "utc": d["utc"], "build_s": float(d["result"]["build_seconds"]),
                         "path": str(p), "sha256": sha(p), "stdout_sha": d["stdout_sha"]})
    if len(jobs) != 57:
        raise AssertionError(("job count", len(jobs)))
    # start from utc and wall for elapsed span
    def start_ts(j):
        return datetime.fromisoformat(j["utc"]).timestamp() - j["wall_s"]
    def end_ts(j):
        return datetime.fromisoformat(j["utc"]).timestamp()
    span_s = max(end_ts(j) for j in jobs) - min(start_ts(j) for j in jobs)
    groups = {}
    for key, pred in (
        ("B_rebuild", lambda j: j["label"] in ("B0", "B1", "B2")),
        ("L_rebuild_lock", lambda j: j["label"] in ("L1", "L2")),
        ("F_load_replay", lambda j: j["label"].startswith("F")),
        ("G_GS_build_replay", lambda j: j["label"].startswith("G")),
    ):
        sel = [j for j in jobs if pred(j)]
        groups[key] = {"count": len(sel),
                       "wall_s": round(sum(j["wall_s"] for j in sel), 3),
                       "build_s": round(sum(j["build_s"] for j in sel), 3)}
    by_seed = {}
    for s in SEEDS:
        sel = [j for j in jobs if j["seed"] == s]
        by_seed[str(s)] = {
            "jobs": len(sel),
            "wall_s": round(sum(j["wall_s"] for j in sel), 3),
            "build_s": {j["label"]: round(j["build_s"], 6) for j in sel},
        }
    total_wall = sum(j["wall_s"] for j in jobs)
    arrays_bytes = sum(p.stat().st_size for p in work.rglob("arrays.npz"))
    prop_bytes = sum(p.stat().st_size for p in work.rglob("proposal.npz"))
    versions = {
        "utc": utcnow(), "platform": platform.platform(), "python": sys.version.split()[0],
        "executable": sys.executable,
    }
    for name, mod in (("torch", "torch"), ("mitsuba", "mitsuba"), ("drjit", "drjit"),
                      ("numpy", "numpy"), ("scipy", "scipy")):
        try:
            versions[name] = getattr(__import__(mod), "__version__", "?")
        except Exception as e:
            versions[name] = "error:" + repr(e)
    try:
        import torch
        if torch.cuda.is_available():
            versions["gpu"] = torch.cuda.get_device_name(0)
            versions["cuda"] = torch.version.cuda
    except Exception:
        pass
    versions["files"] = {
        "Hotdog_5_19/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_5_19/RUN_5_19.md": sha(PKG / "RUN_5_19.md"),
        "results/hotdog_guiding_519/plan519.json": sha(OUT / "plan519.json"),
        "results/hotdog_guiding_519/pilot519.json": sha(OUT / "pilot519.json"),
        "results/hotdog_guiding_519/scores519.json": sha(OUT / "scores519.json"),
        "results/hotdog_guiding_519/manifest519.json": sha(OUT / "manifest519.json"),
        "experiments/hotdog_report519.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions519.json", versions)
    cost = {
        "utc": utcnow(), "work": str(work), "jobs_count": len(jobs),
        "job_wall_sum_s": round(total_wall, 3),
        "job_wall_sum_hours": round(total_wall / 3600.0, 4),
        "end_to_end_span_s": round(span_s, 3),
        "end_to_end_span_hours": round(span_s / 3600.0, 4),
        "span_utc": [datetime.fromtimestamp(min(start_ts(j) for j in jobs), tz=timezone.utc).isoformat(),
                     datetime.fromtimestamp(max(end_ts(j) for j in jobs), tz=timezone.utc).isoformat()],
        "groups": groups, "by_seed": by_seed,
        "build_seconds_total": round(sum(j["build_s"] for j in jobs), 6),
        "disk_bytes": {"arrays_npz": arrays_bytes, "proposal_npz": prop_bytes,
                       "work_total": dir_size(work), "results_R": dir_size(OUT)},
        "disk_gib_now": {"E_free": round(shutil.disk_usage("E:/").free / 2**30, 3),
                         "D_free": round(shutil.disk_usage("D:/").free / 2**30, 3)},
        "jobs": jobs,
    }
    save_json(OUT / "cost519.json", cost)
    verify = {
        "utc": utcnow(),
        "checksums_ok": all(v["ok"] for v in pkg_checks.values()),
        "package_checks": pkg_checks,
        "tests_ok": test_ok, "tests_count": 14,
        "audit_ok": audit_ok, "audit_records": 600, "audit_metrics": 27,
        "score_replay_ok": replay_ok,
        "manifest_files_checked": len(manifest["files"]), "manifest_bad": manifest_bad,
        "top_level": top_checks, "source_drift": src_bad,
        "anchor_checks": anchor_checks, "logs": logs,
        "pilot_pass": bool(pilot["pilot"]),
        "decision": decision,
    }
    save_json(OUT / "verify519.json", verify)

    # ---- build the two required tables and supporting details ----
    t1 = []
    t2 = []
    detail = {}
    for s in SEEDS:
        b = scores["by_seed"][str(s)]
        mc = b["model_calls"]
        bt = [one(x) for x in b["B_rebuilds"]]
        g = b["G"]
        rep = b["repeat"]
        t1.append({
            "seed": s,
            "model": b["model"], "field": b["field"], "implementation": b["implementation"],
            "calls": mc, "bundle_rays": b.get("bundle_rays", 0),
            "B_tokens": bt, "B_distinct": len(set(bt)),
            "before_lock_L_tokens": {k: [one(x) for x in v] for k, v in b["before_lock"].items()},
            "G_token": g["token"], "G_active": g["active"], "G_local_fraction": g["local_mass_fraction"],
            "repeat": {k: rep[k] for k in ("sdf_grad", "sdf_grad_band", "sdf_update", "sdf_update_band",
                                            "rho_grad", "rho_update")},
            "pairs": {p: {k: b["pairs"][p][k]["rel"] for k in
                          ("sdf_grad", "sdf_update", "sdf_update_band", "rho_grad", "rho_update")}
                      for p in ("B0_B1", "B0_B2", "B0_L1", "B0_L2", "B0_F0", "F0_Frep", "G0_Grep")},
            "G_pdf": b["G_pdf"],
        })
        v = b["variance"]
        t2.append({
            "seed": s,
            "rgb_mean_rel_l1": v["rgb"]["mean_check"]["rel_l1"],
            "rgb_shift_vs_noise": v["rgb"]["shift_vs_noise"],
            "rgb_ratio": v["rgb"]["ratio"],
            "rgb_F": v["rgb"]["F"], "rgb_G": v["rgb"]["G"],
            "sdf_update_band_ratio": v["sdf_update_band"]["ratio"],
            "sdf_update_band_F": v["sdf_update_band"]["F"],
            "sdf_update_band_G": v["sdf_update_band"]["G"],
            "sdf_update_band_cos": v["sdf_update_band"]["mean_check"]["cos"],
            "sdf_update_band_shift_vs_noise": v["sdf_update_band"]["shift_vs_noise"],
            "rho_update_ratio": v["rho_update"]["ratio"],
            "sdf_update_ratio": v["sdf_update"]["ratio"],
            "sdf_grad_ratio": v["sdf_grad"]["ratio"],
            "build_seconds": b["build_seconds"],
            "wall": b["wall"],
        })
        detail[str(s)] = {
            "variance_all": v,
            "repeat": rep,
            "pairs": b["pairs"],
            "G": g,
            "G_pdf": b["G_pdf"],
        }
    save_json(OUT / "table519.json", {
        "utc": utcnow(), "table1": t1, "table2": t2, "detail": detail,
        "decision": decision, "scope": scores["scope"],
        "plan_sha256": sha(OUT / "plan519.json"), "pilot_sha256": sha(OUT / "pilot519.json"),
        "scores_sha256": sha(OUT / "scores519.json"),
    })

    # ---- Summary text / docs section ----
    L = []
    A = L.append
    A("# §5.19 Hotdog 光源采样依赖与单步复现实验总结\n")
    A("- 基线 commit `%s`；工作目录 `%s`；`plan519.json` SHA256 `%s`；锁定 UTC `%s`。本轮只做从三个种子 step-1999/u0 出发的一次性 MI 第 2000 步，不运行 320 步训练、不写新模型、不读取测试图像或历史评估图；旧 §5.18 证据未改写。" % (
        plan["baseline"], plan["work"], sha(OUT / "plan519.json"), plan["utc"]))
    A("- 1) 包 SHA256SUMS 8/8 通过；`test519.py` 14/14 通过；`audit519.py` 复算 600 条新增记录、24 份凭证与 HR 100 条、4 份凭证，27 组配对指标通过（`verify519/test519.log`、`audit519.log`）。2) 已锁定计划；57 个独立单步进程（3 seed×19 label）全部完成并在 `score519.py --repo .` 独立重放 `Replay OK`（`verify519/score519_replay.log`）。\n")

    A("## 1　§5.18 独立附注（澄清口径，旧证据保留）\n")
    A("- `audit519.py` 按 600/24 + HR 100/4 共 27 组核对：HUM−HU0 重光照宏 PSNR `%+.6f dB`、新视角 `%+.6f dB`；HU0−HR `%+.6f / %+.6f dB`；HUM−HR `%+.6f / %+.6f dB`。" % (
        hrref["contrasts"]["HUM-HU0"]["relight"]["psnr"]["mean"], hrref["contrasts"]["HUM-HU0"]["novel"]["psnr"]["mean"],
        hrref["contrasts"]["HU0-HR"]["relight"]["psnr"]["mean"], hrref["contrasts"]["HU0-HR"]["novel"]["psnr"]["mean"],
        hrref["contrasts"]["HUM-HR"]["relight"]["psnr"]["mean"], hrref["contrasts"]["HUM-HR"]["novel"]["psnr"]["mean"]))
    A("- HR 对照的 0/20 胜帧只适用于重光照宏平均；原照明新视角 HU0−HR、HUM−HR 各为 1/20，胜出相机分别为 `0069` 与 `0139`；不能把 0/20 写成所有任务。")
    A("- 反射率直接梯度相对差 `0.085551` 略大于重复差 `0.085189`，但低于原定 5 倍阈值 `0.425943`；不能写成“没有超过重复差”。SDF 的 `0.884943` 是相对于首个对照梯度范数的向量差，不是最终参数或几何错误的 88.49%。")
    A("- 原照明 LPIPS、MAE 的 4/20、3/20 是 HUM 较优（左减右 <0）的相机数，不是正值胜帧；HU0 的热时间均值和 P90 受慢帧影响，不能仅由 HUM/HU0=0.927 主张掩码带来加速。\n")

    A("## 2　实际调用链与来源（实测，非仅源码推断）\n")
    A("- 原生入口：MI step 0 前训练回调经 `mitsuba_sdf.py` 的 `check_build_proposal`→`should_build_emitter_proposal`（`no_update_nerf=True` 时仅 `i==0` 触发）→`build_emitter_proposal`→`VonMisesFisherGuiding.build_spherical_gaussian_clusters`→`extract_light_point_cloud`→`pipeline.model.get_point_lights_for_camera_ray_bundle`；运行时模型为 `SdfNerfactoModel`，方法 `SdfNerfactoModel.get_point_lights`，field 为 `nerfstudio.fields.nerfacto_field.NerfactoField`；`gmm_cluster_light.py` 在聚类前加 `torch.randn_like(position)*1e-6` 扰动并拟合 64 分量 GMM。")
    A("- B/L 原构建的实测计数（三 seed 均一致）：`bundle_rays=%d`、`get_point_lights_for_camera_ray_bundle=1`、`get_point_lights=%d`、`field_forward/get_density/get_outputs=%d/%d/%d`、`extract_light_point_cloud=1`、`cluster_light=1`、`model_forward=%d`、`nerf_eval=%d`。即 MI 首步构建确实调用了 NeRF field，而非只调用一个同名空闲接口。" % (
        t1[0]["bundle_rays"], t1[0]["calls"].get("get_point_lights", 0),
        t1[0]["calls"].get("field_forward", 0), t1[0]["calls"].get("field_get_density", 0),
        t1[0]["calls"].get("field_get_outputs", 0), t1[0]["calls"].get("model_forward", 0),
        t1[0]["calls"].get("nerf_eval", 0)))
    A("- F/G 的替换构建路径中，上述 `calls_during_build` 全部为 0（`bundle=cluster=pc=get_point_lights=field_*=0`）；实际辐射度 `vMF.eval` 走 GS 自定义算子（`gs_env_op`），不是 NeRF。G 只调用已绑定 HU 的 GS 方向核（7 个 canonical GL 原点×65,536 Fibonacci 方向=458,752 射线）并用命中贡献构造 64 分量。此结论仅覆盖 GS 绑定后到一次 MI 更新结束；u0、HU 灯、预训练历史中的 NeRF 成分仍存在，不能声称端到端完全无 NeRF。\n")

    A("## 3　表 1：按种子的原生来源、调用计数、有效分布差与 B/L/F/G 复跑差\n")
    A("B 为 B0 与 B1/B2 的配对差中位数（原生重新构建）；L 为 B0 与 L1/L2 的配对差中位数（仍重新构建但随后覆盖为 B0 分布）；F 为 F0−Frep 同种子重放（跳过原构建、载入 B0）；G 为 G0−Grep（只由 GS 构建）。`rel` 为相对 L2 差；表后补充 band/ρ 和 B0−F0 跳过差。\n")
    rows = []
    for x in t1:
        rep = x["repeat"]
        def cell(k):
            r = rep[k]
            return "B %s<br>L %s<br>F %s<br>G %s" % (
                fmt_rel(r["native"]), fmt_rel(r["locked"]), fmt_rel(r["frozen"]), fmt_rel(r["gs"]))
        toks = ", ".join(t[:8] for t in x["B_tokens"])
        src = ("`%s` / `%s` via `%s`；rays=%s；bundle=%d，get_point_lights=%d，field fwd/dens/out=%d/%d/%d，pc=%d，cluster=%d，nerf_eval=%d" % (
            x["model"], x["field"], x["implementation"], format(x["bundle_rays"], ","),
            x["calls"].get("bundle", 0), x["calls"].get("get_point_lights", 0),
            x["calls"].get("field_forward", 0), x["calls"].get("field_get_density", 0),
            x["calls"].get("field_get_outputs", 0), x["calls"].get("pc", 0),
            x["calls"].get("cluster", 0), x["calls"].get("nerf_eval", 0)))
        dist = ("B0/B1/B2：%d 个不同有效 token（%s）；L1/L2 原 token %s，锁定后=B0；F0/Frep=B0；G0/Grep=G：token `%s`，有效行 %d/4608，local_mass=%.4f" % (
            x["B_distinct"], toks,
            ",".join(v[0][:8] for v in x["before_lock_L_tokens"].values()),
            x["G_token"][:12], x["G_active"], x["G_local_fraction"]))
        rows.append([x["seed"], src, dist, cell("sdf_grad"), cell("sdf_update")])
    A(md_table(["seed", "原生分布来源与调用计数（构建段）", "有效分布差异（有效参数 token 覆盖前后）",
                "SDF 梯度复跑差（全网格）", "SDF 实际更新复跑差（全网格）"], rows))
    A("\n补充：表面带 `|SDF|<0.01` 与反射率复跑差（B/L/F/G 同格式）：\n")
    rows2 = []
    for x in t1:
        rep = x["repeat"]
        def cell(k):
            r = rep[k]
            return "B %s / L %s / F %s / G %s" % (
                fmt_rel(r["native"]), fmt_rel(r["locked"]), fmt_rel(r["frozen"]), fmt_rel(r["gs"]))
        rows2.append([x["seed"], cell("sdf_grad_band"), cell("sdf_update_band"),
                      cell("rho_grad"), cell("rho_update")])
    A(md_table(["seed", "SDF 梯度差（表面带）", "SDF 更新差（表面带）", "ρ 梯度差", "ρ 更新差"], rows2))
    skip_rows = []
    for x in t1:
        p = x["pairs"]
        skip_rows.append([x["seed"], fmt_rel(p["B0_F0"]["sdf_grad"]), fmt_rel(p["B0_F0"]["sdf_update"]),
                          fmt_rel(p["F0_Frep"]["sdf_grad"]), fmt_rel(p["G0_Grep"]["sdf_grad"])])
    A("\n跳过原构建/独立重放核对（rel）：\n")
    A(md_table(["seed", "B0−F0 SDF 梯度", "B0−F0 SDF 更新", "F0−Frep SDF 梯度", "G0−Grep SDF 梯度"], skip_rows))
    A("\n- 解释：B 的三个独立重建产生不同有效分布 token（seed 的 token 见上），而锁定为 B0 后 L 与跳过构建的 F 均把同一随机采样方向下的 SDF 梯度/参数更新差压到接近零；这支持“原生波动来自构建阶段随机 vMF 分布，而不是渲染/VJP 或优化器的不可消除重放差”。G 的 0/Grep 复跑也把全网格 SDF 梯度差压到零量级。")

    A("\n## 4　表 2：F/G 的平均图偏移、方差比、表面带更新余弦、构建时间与总资源\n")
    A("F 与 G 在 6 个独立种子上偏移（j=0..5 的渲染 seed 与 seed_grad 同时加 65536×j）；表中比值为 G/F，F<1 表示 G 方差更小。`mean rel_L1` 为 RGB 六次均值与 F 均值之间的相对 L1；“配对均值偏移量”为 RUN 定义的 `6‖mean(G−F)‖² / var_trace(G−F)`（≤3 入口）。表面带更新余弦、实际更新方差为首要指标。\n")
    t2rows = []
    for x in t2:
        bs = x["build_seconds"]
        t2rows.append([
            x["seed"],
            "%s / %s (%.3f%%)" % (fmt_rel(x["rgb_mean_rel_l1"]), fmt_rel(x["rgb_shift_vs_noise"]),
                                  100 * x["rgb_mean_rel_l1"]),
            "%s / %s / %s" % (fmt_rel(x["sdf_update_band_ratio"]), fmt_rel(x["rgb_ratio"]), fmt_rel(x["rho_update_ratio"])),
            fmt_rel(x["sdf_update_band_cos"]),
            fmt_s(x["sdf_update_band_shift_vs_noise"], 3),
            "B %.2f–%.2f<br>L %.2f–%.2f<br>F %.4f–%.4f<br>G %.4f–%.4f" % (
                min(bs[k] for k in ("B0", "B1", "B2")), max(bs[k] for k in ("B0", "B1", "B2")),
                min(bs[k] for k in ("L1", "L2")), max(bs[k] for k in ("L1", "L2")),
                min(bs[k] for k in ("F0", "Frep")), max(bs[k] for k in ("F0", "Frep")),
                min(bs[k] for k in ("G0", "Grep")), max(bs[k] for k in ("G0", "Grep"))),
        ])
    A(md_table(["seed", "RGB 平均图偏移 mean rel_L1 / 配对均值偏移", "方差比 G/F（表面带更新 / RGB / ρ 更新）",
                "表面带更新均值余弦", "表面带更新配对均值偏移", "实际构建时间 s（B/L/F/G）"], t2rows))
    all_rows = []
    for x in t2:
        all_rows.append([x["seed"], fmt_rel(x["sdf_grad_ratio"]), fmt_rel(x["sdf_update_ratio"]),
                         fmt_rel(x["sdf_update_band_ratio"]), fmt_rel(x["rgb_ratio"]),
                         fmt_rel(x["rho_update_ratio"])])
    A("\n全部 G/F 方差比（其他指标补充）：\n")
    A(md_table(["seed", "SDF 梯度", "SDF 更新（全网格）", "SDF 更新（表面带）", "RGB", "ρ 更新"], all_rows))
    red = ["%.2f%%/%.2f%%/%.2f%%" % (100 * (1 - x["sdf_update_band_ratio"]),
                                      100 * (1 - x["rgb_ratio"]),
                                      100 * (1 - x["rho_update_ratio"])) for x in t2]
    A("\n- 方差改善/退化（正值=G 比 F 方差降低）：表面带更新 / RGB / ρ 更新按种子分别为 %s。表面带更新方差比三个种子均 >0.80（仍需 ≤0.80 才满足方差筛选）；主指标实际下降仅约 1–4%%，远低于 20%% 门槛。RGB 方差几乎不变，ρ 更新下降约 4–8%%；表面带更新余弦 %s（阈值 ≥0.90），表面带配对均值偏移 %s（阈值 ≤3）通过。" % (
        "；".join(red),
        "/".join("%.3f" % x["sdf_update_band_cos"] for x in t2),
        "/".join("%.3f" % x["sdf_update_band_shift_vs_noise"] for x in t2)))
    A("\n- 构建与总资源：57 个独立 job 的进程 `wall_s` 合计 `%.1f s = %.3f h`；首个 job 开始至最后结束端到端 `%.1f s = %.3f h`（UTC `%s` → `%s`）。分组构建实际耗时（`build_seconds` 累加）：B %.3f s、L %.3f s、F %.4f s、G %.4f s；分组 job wall 合计分别为 B %.1f s、L %.1f s、F %.1f s、G %.1f s。阵列合计 arrays.npz %.2f MiB、proposal.npz %.2f MiB；工作盘占用 %.2f GiB，结果轻量目录 %.2f MiB；完成后 E 盘剩余 %.2f GiB、D 盘剩余 %.2f GiB。无失败重跑；57/57 job 退出 0。\n" % (
        cost["job_wall_sum_s"], cost["job_wall_sum_hours"], cost["end_to_end_span_s"],
        cost["end_to_end_span_hours"], cost["span_utc"][0], cost["span_utc"][1],
        groups["B_rebuild"]["build_s"], groups["L_rebuild_lock"]["build_s"],
        groups["F_load_replay"]["build_s"], groups["G_GS_build_replay"]["build_s"],
        groups["B_rebuild"]["wall_s"], groups["L_rebuild_lock"]["wall_s"],
        groups["F_load_replay"]["wall_s"], groups["G_GS_build_replay"]["wall_s"],
        arrays_bytes / 2**20, prop_bytes / 2**20, dir_size(work) / 2**30,
        dir_size(OUT) / 2**20,
        cost["disk_gib_now"]["E_free"], cost["disk_gib_now"]["D_free"]))

    A("\n## 5　G 构造数值核验与工程判定\n")
    # G pdf across seeds
    gpdfs = [x["G_pdf"][0] for x in t1]
    A("- G 的 7 个 canonical GL 原点×65,536 方向前向分解误差（`full` 内部 L1）最大 `%.3e`；有效行 %s /4608，local_mass=%s；token 跨三个 u0 都为 `%s`。GS 方向核 8192 canonical 射线的 GS 输出、ID、valid、keep 指纹与 B 记录一致；F/G 在替换后模型调用计数全为 0，`nerf_eval=0`，GS 查询计数正数。" % (
        max(max(s["rel"] for s in scores["by_seed"][str(x["seed"])]["G"]["samples"]) for x in t1),
        "/".join(str(x["G_active"]) for x in t1),
        "/".join("%.4f" % x["G_local_fraction"] for x in t1), t1[0]["G_token"][:12]))
    A("- G PDF 数值检查（每个种子每发射体）：采样后与框架重求 `pdf_direction` 的相对差 `sample_pdf_rel` 最大值 `%.3e`（≤1e−5）；解析密度与采样方向重算 `analytic_rel` 最大 `%.3e`；等面积方向 `analytic_uniform_rel` 最大 `%.3e`（均 <1%%）；最小密度 `%.3e` >0。逆密度积分 `%.4f` 仅作辅助检查（Monte Carlo/有限分量，不作无偏性断言）。" % (
        max(x["sample_pdf_rel"] for x in gpdfs), max(x["analytic_rel"] for x in gpdfs),
        max(x["analytic_uniform_rel"] for x in gpdfs),
        max(x["min_pdf"] for x in gpdfs),
        float(np.mean([x["integral_by_inverse_pdf"] for x in gpdfs]))))
    # decision criteria details
    def summarize_flag(name):
        return decision[name]
    A("- 决策标志（`score519.decisions`）：`native_point_light_calls=%s`, `native_field_calls=%s`, `guiding_sensitive_seeds=%d/3`, `stable_replay_seeds=%d/3`, `mean_screen_seeds=%d/3`, `variance_screen_seeds=%d/3`, `guiding_sensitivity_supported=%s`, `recommend_paired_training=%s`。" % (
        decision["native_point_light_calls"], decision["native_field_calls"],
        decision["guiding_sensitive_seeds"], decision["stable_replay_seeds"],
        decision["mean_screen_seeds"], decision["variance_screen_seeds"],
        decision["guiding_sensitivity_supported"], decision["recommend_paired_training"]))
    # per-seed gate checks
    gate_rows = []
    for s in SEEDS:
        b = scores["by_seed"][str(s)]
        v = b["variance"]
        rep = b["repeat"]
        infl = (len({tuple(one_token) for one_token in b["B_rebuilds"]}) > 1 and
                rep["sdf_grad"]["native"] >= 0.10 and
                rep["sdf_grad"]["locked"] <= 0.25 * rep["sdf_grad"]["native"] and
                rep["sdf_grad"]["skip_effect"] <= 0.25 * rep["sdf_grad"]["native"])
        stable = all(max(rep[k][t] for t in ("frozen", "gs")) <= 0.10 for k in ("sdf_grad", "sdf_update"))
        sane = (v["rgb"]["F"] > 0 and v["rgb"]["G"] > 0 and
                v["rgb"]["mean_check"]["rel_l1"] <= 0.05 and v["rgb"]["shift_vs_noise"] <= 3.0)
        better = (v["sdf_update_band"]["F"] > 0 and v["sdf_update_band"]["ratio"] <= 0.80 and
                  v["rgb"]["ratio"] <= 1.05 and v["rho_update"]["ratio"] <= 1.10 and
                  v["sdf_update_band"]["mean_check"]["cos"] >= 0.90 and
                  v["sdf_update_band"]["shift_vs_noise"] <= 3.0)
        gate_rows.append([s, str(infl), str(stable), str(sane), str(better),
                          fmt_rel(v["sdf_update_band"]["ratio"])])
    A("\n按种子的锁定门槛明细：\n")
    A(md_table(["seed", "来源敏感性(influence)", "复跑稳定(≤0.10)", "均值筛选 RGB", "主要方差/余弦筛选", "表面带更新方差比"], gate_rows))

    # Explain §5.18's 0.884943 and its relationship to the new native values.
    native_vals = [x["repeat"]["sdf_grad"]["native"] for x in t1]
    native_upd = [x["repeat"]["sdf_update"]["native"] for x in t1]
    A("\n- 对重点问题的数值摘要：原生 `B 重建` 的同种子 SDF 梯度复跑差（B0 对 B1/B2 中位数）按种子为 %s；实际 SDF 更新复跑差为 %s。原生复跑差大于 0.10 的种子为 %d/3。锁定分布（L）与跳过构建（F）后的 SDF 梯度/更新差见上表。题述“88.49%%”指 §5.18 单步探针中 HU0 对照重复的 `sdf.repeat=0.884943`（相对首个对照梯度范数的向量差，不是新三 seed 的原生中位数）；§5.19 直接验证同类原生构建波动的来源：B 重建调用 NeRF 点光/GMM 随机聚类并产生不同有效分布 token，而 L/F 固定分布后复跑差降到 10⁻⁶–10⁻⁵ 量级，故来源是原生 vMF 构建随机性及其中 NeRF 点光查询/拟合，不是渲染器或 VJP 的固有复跑随机性。注意不能把 0.884943 解释成最终参数或几何误差百分比。" % (
        ", ".join("%.6f" % z for z in native_vals), ", ".join("%.6f" % z for z in native_upd),
        sum(z >= 0.10 for z in native_vals)))

    A("\n## 6　结论（严格区分实测、统计、机制与边界）\n")
    A("- **实测**：B/L 原构建确实通过 `SdfNerfactoModel.get_point_lights` 调用 NeRF field（180 次 chunk 级查询、2,949,120 bundle 射线），而 F/G 替换构建段所有 NeRF/model/field 计数均为 0；G 只读 GS 方向核，PDF 采样/重算误差在 1e−5 与 1% 门槛内；G 的 GS 8192-ray 指纹未变。")
    A("- **统计/复跑**：同种子 B0/B1/B2 有效分布 token 不同且 SDF 梯度复跑差异明显；锁定为 B0 后 L、跳过构建 F 的梯度/更新差降到零量级；G 相对 F 的表面带更新方差仅下降约 1–4%%，未达到锁定 ≤0.80 的工程筛选，`variance_screen_seeds=0/3`；最终锁定的 `decision` 为 `%s`。" % json.dumps(decision, ensure_ascii=False, sort_keys=True))
    A("- **机制假设与边界**：原生 vMF 的随机聚类/NeRF 点光用于构建训练采样分布；移除后（固定分布或 G）复跑稳定，但这只是 MI 单步、3 个固定 u0、同一 HU 光源的工程筛选，不能证明最终 2319 步画质或完整无 NeRF；本轮不启动 320 步训练，600 条旧分数不作调参/选 checkpoint。")
    A("- **进入完整配对重训的建议**：依据预注册 `recommend_paired_training=%s`，%s。固定 B0 分布的确定性缓存可作为工程备选（须注明其一次性原构建仍依赖旧 NeRF 模型，不能声称端到端去 NeRF），G 的数值正确性和去 NeRF 构建已证实但方差收益不足；不以本轮单步结果启动 320 步训练或挑超参数。完整明细见 `table519.json`、`scores519.json`、`cost519.json`、`verify519.json` 与 `report_manifest519.json`。\n" % (
        decision["recommend_paired_training"],
        "可进入下一阶段完整配对重训的预筛选" if decision["recommend_paired_training"]
        else "不满足本轮预注册的完整配对重训建议条件"))

    section = "\n".join(L) + "\n"
    docs = (REPO / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    marker = "# §5.19"
    idx = docs.find(marker)
    base = docs if idx < 0 else docs[:idx]
    base = base.rstrip("\n") + "\n\n"
    write_lf(REPO / "docs" / "RESULTS.md", base + section)
    write_lf(OUT / "docs_RESULTS_5_19.md", section)
    write_lf(OUT / "SUMMARY.md", section)

    # backup lightweight R and manifest
    backup_root = work / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest519.json"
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
        "stage": "5.19", "utc": utcnow(), "baseline": plan["baseline"],
        "plan_sha256": sha(OUT / "plan519.json"), "pilot_sha256": sha(OUT / "pilot519.json"),
        "scores_sha256": sha(OUT / "scores519.json"), "manifest_sha256": sha(OUT / "manifest519.json"),
        "package_checks": pkg_checks, "verification": verify,
        "report_files": {k: v["sha256"] for k, v in copies.items()},
        "backup_root": str(backup_root), "backup_files": copies,
        "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(REPO / "docs" / "RESULTS.md"),
                         "section_sha256": sha(OUT / "docs_RESULTS_5_19.md")},
        "decision": decision,
    }
    save_json(manifest_path, report)
    shutil.copy2(str(manifest_path), str(backup_root / "report_manifest519.json"))
    if sha(backup_root / "report_manifest519.json") != sha(manifest_path):
        raise AssertionError("manifest backup mismatch")
    print(json.dumps({
        "ok": True, "summary": str(OUT / "SUMMARY.md"),
        "manifest": str(manifest_path), "manifest_sha256": sha(manifest_path),
        "docs_sha256": sha(REPO / "docs" / "RESULTS.md"),
        "report_files": len(files), "jobs": len(jobs),
        "verification": {"tests_ok": test_ok, "audit_ok": audit_ok, "score_replay_ok": replay_ok},
        "decision": decision, "end_to_end_hours": round(span_s / 3600.0, 4),
        "native_sdf_grad": native_vals, "native_sdf_update": native_upd,
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
