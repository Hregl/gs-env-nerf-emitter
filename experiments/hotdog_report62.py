# -*- coding: utf-8 -*-
"""Assemble §6.2 lightweight verification, summary, docs section, backup and hashes."""
from __future__ import annotations
import datetime, hashlib, importlib.metadata as md, json, platform, shutil, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "hotdog_early_62"
PKG = REPO / "Hotdog_6_2"
OLD_OUT = REPO / "results" / "hotdog_joint_61R"
OLD_F0 = OLD_OUT / "jobs"
WORK = Path("E:/projPaperNew_62")
BASE = "e0bace89de57154d1ddf3b3690862177e9e4177e"
PLAN_SHA = "76514558b65cc80d3dba4bba421fda3b37189cd06248f2d5c210040e9c0dcc4d"
SEEDS = (5181, 5182, 5183)
CONTRASTS = ["F1-F0"]
METRICS = ["den_psnr", "den_mae", "den_bg", "den_mse", "den_linear",
           "raw_psnr", "raw_mae", "raw_bg", "raw_mse", "raw_linear"]
OLD_MAN61 = "c1c9d56c144a31d6a26b64b42768f53105fe5e5ba9e73252769630390f784d04"
OLD_REPORT61 = "49e4bca26556f4dfb0ca353fa6093dddbb8a78349fd7989e4990ff36cdfccb49"
STEP5_HEAD = "f78de208caaa632fe1e8837f4f6a7e7f498fa5b04ddf1b59f6ba5b825c3e8522"


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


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


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def signed(x, nd=6):
    return ("%+." + str(nd) + "f") % float(x)


def num(x, nd=6):
    x = float(x)
    if abs(x) < 1e-4 and x != 0:
        return ("%+." + str(nd) + "e") % x
    return ("%+." + str(nd) + "f") % x


def stat(x, nd=6):
    x = float(x)
    if abs(x) < 1e-4 and x != 0:
        return ("%." + str(nd) + "e") % x
    return ("%." + str(nd) + "f") % x


def qtxt(q, nd=6):
    return "%s [%s, %s]" % (signed(q["delta"], nd), signed(q["ci"][0], nd), signed(q["ci"][1], nd))


def check_pkg(pkg, count):
    checks = {}
    for line in (pkg / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        got = sha(pkg / name)
        checks[name] = {"expected": expected, "actual": got, "ok": expected == got}
    if len(checks) != count or not all(v["ok"] for v in checks.values()):
        raise AssertionError(("package", str(pkg), len(checks), checks))
    return checks


def main():
    docs = REPO / "docs" / "RESULTS.md"
    if "# §6.2" in docs.read_text(encoding="utf-8"):
        raise AssertionError("§6.2 already present in docs; refusing duplicate append")
    pkg_checks = check_pkg(PKG, 8)
    plan = jload(OUT / "plan62.json")
    pilot = jload(OUT / "pilot62.json")
    repeat = jload(OUT / "repeat62.json")
    scores = jload(OUT / "scores62.json")
    cost = jload(OUT / "cost62.json")
    manifest = jload(OUT / "manifest62.json")
    ph = sha(OUT / "plan62.json")
    if ph != PLAN_SHA or plan["base"] != BASE or str(plan["work"]) != str(WORK):
        raise AssertionError("plan metadata")
    if pilot != {"pass_engineering": True, "plan": ph}:
        raise AssertionError("pilot gate")
    if manifest["plan"] != ph or manifest["stage"] != "6.2" or not manifest["assets_after"]:
        raise AssertionError("manifest metadata")
    for rel, exp in manifest["files"].items():
        if sha(OUT / rel) != exp:
            raise AssertionError(("manifest hash", rel))
    if set(manifest["files"]) != set(["plan62.json", "pilot62.json", "repeat62.json", "scores62.json",
                                      "cost62.json", "tables62.md"] +
                                     ["jobs/" + n + ".json" for n in
                                      ("pilot_5181_F", "pilot_5181_E", "run_5181_F", "run_5182_F", "run_5183_F")]):
        raise AssertionError("manifest inventory")
    decision = scores["decision"]
    if not (decision["outcome"] == "stop_repeat_drift" and decision["gates"] == {"repeat": False}):
        raise AssertionError("decision")
    for k in ("full_training_allowed", "test_access_allowed", "xml_allowed", "model_selected", "quality_claim"):
        if decision[k] is not False:
            raise AssertionError(("flag", k))
    if repeat["pass_repeat"] or set(repeat["checks"]) != {"mean", "max_seed", "seed_camera", "mae", "prefix"}:
        raise AssertionError("repeat gate")
    if any((OUT / "jobs" / ("run_%d_E.json" % s)).exists() for s in SEEDS):
        raise AssertionError("E must not exist after failed repeat")
    if len(cost["by_job"]) != 5 or abs(cost["formal_s"] - sum(
            jload(OUT / "jobs" / ("run_%d_F.json" % s))["wall_s"] for s in SEEDS)) > 1e-6:
        raise AssertionError("cost")
    if sha(OLD_OUT / "manifest61.json") != OLD_MAN61:
        raise AssertionError("old manifest")
    if sha(OLD_OUT / "report_manifest61.json") != OLD_REPORT61:
        raise AssertionError("old report manifest")
    old_rep = jload(OLD_OUT / "report_manifest61.json")
    for rel, meta in old_rep["report_files"].items():
        if sha(OLD_OUT / rel) != meta["sha256"]:
            raise AssertionError(("old report file", rel))
    step5 = REPO / "step5" / "Head 5.10 本地实验指令与复算脚本.md"
    if sha(step5) != STEP5_HEAD:
        raise AssertionError("step5 Head 5.10 changed")

    # Historical audit review (also verifies 17 old files, 960 rows, 90 intervals)
    sys.path.insert(0, str(PKG))
    import audit62
    rev = audit62.review(REPO)
    if rev["files"] != 17 or rev["rows"] != 960 or rev["contrasts"] != 90:
        raise AssertionError("historical audit counts")
    save_json(OUT / "audit62.json", rev)

    jobs = {}
    for name in ("pilot_5181_F", "pilot_5181_E", "run_5181_F", "run_5182_F", "run_5183_F"):
        item = jload(OUT / "jobs" / (name + ".json"))
        jobs[name] = item
    f1 = {s: jobs["run_%d_F" % s]["record"] for s in SEEDS}
    f0 = {s: jload(OLD_F0 / ("run_%d_F.json" % s))["record"] for s in SEEDS}
    pilot_e = jobs["pilot_5181_E"]["record"]
    pilot_f = jobs["pilot_5181_F"]["record"]

    # F1-F0 per-step trajectory diagnostics (not part of decision; descriptive only)
    traj = {}
    for s in SEEDS:
        a = np.asarray(f0[s]["train_view_loss"], float)
        b = np.asarray(f1[s]["train_view_loss"], float)
        d = np.abs(a - b)
        rel = d / np.maximum(np.abs(a), 1e-30)
        nz = np.where(d > 0)[0]
        first_1e4 = np.where(rel > 1e-4)[0]
        traj[str(s)] = dict(
            first_differing_step=int(nz[0] + 1) if len(nz) else None,
            first_rel_gt_1e4=int(first_1e4[0] + 1) if len(first_1e4) else None,
            n_differing_steps=int(len(nz)),
            prefix_rel_l1=float(d[:64].sum() / np.abs(a[:64]).sum()),
            post64_rel_l1=float(d[64:].sum() / np.abs(a[64:]).sum()),
            whole_rel_l1=float(d.sum() / np.abs(a).sum()),
            max_abs_loss_diff=float(d.max()),
            max_rel_loss_diff=float(rel.max()),
            first_step_abs_diff=float(d[0]),
            last_step_f0=float(a[-1]), last_step_f1=float(b[-1]),
        )
    if traj[str(SEEDS[0])]["first_step_abs_diff"] != 0.0 or traj[str(SEEDS[1])]["first_step_abs_diff"] != 0.0 or traj[str(SEEDS[2])]["first_step_abs_diff"] != 0.0:
        raise AssertionError("step1 loss must match")
    if max(abs(traj[str(s)]["prefix_rel_l1"] - repeat["prefix_relative_l1"][i]) for i, s in enumerate(SEEDS)) > 1e-12:
        raise AssertionError("prefix drift replay")
    if not all(f0[s]["start"] == f1[s]["start"] for s in SEEDS):
        raise AssertionError("start differs")

    # Stage evidence aggregates
    allj = [jobs[n]["record"] for n in jobs]
    vmax = dict(
        basis_sha=f1[5181]["checks"]["basis"],
        compositor=max(z["checks"]["compositor"] for z in allj),
        probe_change_min=min(z["checks"]["probe_change"] for z in allj),
        probe_change_max=max(z["checks"]["probe_change"] for z in allj),
        pdf_min_min=min(z["pdf"]["min_pdf"] for z in allj),
        pdf_sample_rel_max=max(z["pdf"]["sample_pdf_rel"] for z in allj),
        hu_shell=f1[5181]["checks"]["shell"],
        max_gain_pilot_e=max(e["max_gain_delta"] for e in pilot_e["events"]),
        vjp_formal=sorted({f1[s]["vjp"] for s in SEEDS}),
        vjp_pilot=sorted({pilot_e["vjp"], pilot_f["vjp"]}),
        neural=sorted({z["neural_calls"] for z in allj}),
        setup_calls_max=max(max(z["trace"]["setup_calls"].values()) for z in allj),
        peaks_formal={str(s): f1[s]["peaks_mib"] for s in SEEDS},
        peaks_pilot_F=pilot_f["peaks_mib"],
        peaks_pilot_E=pilot_e["peaks_mib"],
        sdf_grad_min=min(min(u["values"]["sdf"]["gradient"] for u in z["updates"]) for z in allj),
        sdf_grad_max=max(max(u["values"]["sdf"]["gradient"] for u in z["updates"]) for z in allj),
        sdf_upd_min=min(min(u["values"]["sdf"]["update"] for u in z["updates"]) for z in allj),
        sdf_upd_max=max(max(u["values"]["sdf"]["update"] for u in z["updates"]) for z in allj),
        rho_grad_min=min(min(u["values"]["rho"]["gradient"] for u in z["updates"]) for z in allj),
        rho_grad_max=max(max(u["values"]["rho"]["gradient"] for u in z["updates"]) for z in allj),
        rho_upd_min=min(min(u["values"]["rho"]["update"] for u in z["updates"]) for z in allj),
        rho_upd_max=max(max(u["values"]["rho"]["update"] for u in z["updates"]) for z in allj),
    )
    if not all(z["neural_calls"] == 0 and max(z["trace"]["setup_calls"].values()) == 0 and
               z["trace"]["active_field"] == z["trace"]["last_field"] and
               z["trace"]["pipeline_loads"] == [1999] and not z["trace"]["denied"] and
               not z["trace"]["unclassified_loads"] and
               z["guard"]["mode"] == "train" and z["guard"]["installed"] and not z["guard"]["blocked"]
               for z in allj):
        raise AssertionError("zero neural/guard evidence")
    tests = {"%04d" % i for i in list(range(9, 190, 10)) + [198]}
    for z in allj:
        if len(z["guard"]["reads"]) != 180 or any(k.split(":", 1)[1] in tests for k in z["guard"]["reads"]):
            raise AssertionError("test read")
    # F formal bound shells all HU; E pilot bounds first step base then target after first refresh
    for s in SEEDS:
        z = f1[s]
        if not (len(z["bound_shell"]) == 192 and len(set(z["bound_shell"])) == 1 and
                z["bound_shell"][0] == z["checks"]["shell"] and
                z["eval_shell"] == {"F": z["checks"]["shell"]} and
                all(abs(e["max_gain_delta"]) == 0 for e in z["events"])):
            raise AssertionError(("F1 bounds", s))
    if not (len(pilot_e["bound_shell"]) == 3 and len(set(pilot_e["bound_shell"])) == 2 and
            pilot_e["bound_shell"][0] == pilot_e["checks"]["shell"] and
            pilot_e["bound_shell"][1:] == [pilot_e["events"][0]["shell"]] * 2 and
            np.array_equal(np.asarray(pilot_e["events"][0]["applied"]), 2 * np.asarray(pilot_e["events"][0]["proposal"])) and
            np.array_equal(np.asarray(pilot_e["events"][1]["applied"]), np.asarray(pilot_e["events"][1]["prior"])) and
            pilot_e["eval_shell"]["Y"] == pilot_e["checks"]["shell"] and
            pilot_e["eval_shell"]["E"] == pilot_e["events"][0]["shell"]):
        raise AssertionError("pilot E evidence")

    # costs
    rows = []
    formal_wall = sum(jobs["run_%d_F" % s]["wall_s"] for s in SEEDS)
    pilot_wall = jobs["pilot_5181_F"]["wall_s"] + jobs["pilot_5181_E"]["wall_s"]
    if abs(formal_wall + pilot_wall - cost["sum_s"]) > 1e-6:
        raise AssertionError("cost sum")
    for name in ("pilot_5181_F", "pilot_5181_E", "run_5181_F", "run_5182_F", "run_5183_F"):
        item = jobs[name]; r = item["record"]; c = cost["by_job"][name]
        rows.append(dict(name=name, seed=r["seed"], arm=r["arm"], pilot=r["pilot"], n=r["n"],
                         process_s=float(item["wall_s"]), mi_incl_s=float(r["mi_wall"]),
                         refresh_s=[float(x) for x in c["refresh_s"]],
                         estimated_MI_without_shadow_s=float(c["estimated_MI_without_shadow_s"]),
                         eval_setup_s=float(item["wall_s"]) - float(r["mi_wall"]),
                         peaks_mib=r["peaks_mib"],
                         bound_shell_unique=len(set(r["bound_shell"])),
                         vjp=int(r["vjp"]), neural=int(r["neural_calls"])))

    # versions
    versions = {"utc": utcnow(), "platform": platform.platform(),
                "python": sys.version.split()[0], "executable": sys.executable}
    for name in ("torch", "numpy", "scipy", "mitsuba", "drjit"):
        try:
            versions[name] = md.version(name)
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
        "Hotdog_6_2/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_6_2/RUN_6_2.md": sha(PKG / "RUN_6_2.md"),
        "Hotdog_6_2/review61.json": sha(PKG / "review61.json"),
        "results/hotdog_early_62/plan62.json": ph,
        "results/hotdog_early_62/pilot62.json": sha(OUT / "pilot62.json"),
        "results/hotdog_early_62/repeat62.json": sha(OUT / "repeat62.json"),
        "results/hotdog_early_62/scores62.json": sha(OUT / "scores62.json"),
        "results/hotdog_early_62/cost62.json": sha(OUT / "cost62.json"),
        "results/hotdog_early_62/tables62.md": sha(OUT / "tables62.md"),
        "results/hotdog_early_62/manifest62.json": sha(OUT / "manifest62.json"),
        "results/hotdog_joint_61R/manifest61.json": OLD_MAN61,
        "results/hotdog_joint_61R/report_manifest61.json": OLD_REPORT61,
        "step5/Head 5.10 本地实验指令与复算脚本.md": sha(step5),
        "experiments/hotdog_report62.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions62.json", versions)

    report = {
        "stage": "6.2", "utc": utcnow(), "base": BASE, "package": "Hotdog_6_2",
        "plan_sha256": ph, "plan_created": plan.get("created"), "work": str(WORK),
        "results_dir": str(OUT), "decision": decision,
        "repeat_checks": repeat["checks"], "pass_repeat": bool(repeat["pass_repeat"]),
        "repeat": repeat["repeat"], "prefix_relative_l1": repeat["prefix_relative_l1"],
        "formal_trajectory": traj, "formal_starts_equal": True,
        "pilot62": pilot, "pilot_e": dict(
            n=pilot_e["n"], updates=[u["step"] for u in pilot_e["updates"]],
            applied_shells=[e["shell"] for e in pilot_e["events"]],
            event_gains=[e["max_gain_delta"] for e in pilot_e["events"]],
            degrees=[e["u"] for e in pilot_e["events"]], bounds=pilot_e["bound_shell"],
            vjp=pilot_e["vjp"], neural=pilot_e["neural_calls"], peaks=pilot_e["peaks_mib"],
            checks=pilot_e["checks"], updates_detail=pilot_e["updates"]),
        "formal_jobs": f1, "pilot_f": pilot_f,
        "all_job_summaries": rows, "cost62": cost,
        "formal_wall_s": formal_wall, "formal_training_s": sum(f1[s]["mi_wall"] for s in SEEDS),
        "formal_light_s": sum(sum(e["seconds"] for e in f1[s]["events"]) for s in SEEDS),
        "pilot_wall_s": pilot_wall,
        "verification": vmax,
        "historical_audit": rev,
        "old_report_files_verified": len(old_rep["report_files"]),
        "old_report_manifest_sha256": OLD_REPORT61,
        "step5_head510_sha256": sha(step5),
        "peak_boundary_errata": "§6.1R 5580 MiB is a cumulative PeakMeter sample; old adapter wrote gpu_peak_mib after hook.step called evaluate, so the sampling window could include evaluation. §6.2 separate PeakMeters measure setup=1774, MI_incl_light=2962, evaluation=5580 MiB for formal F1; old result retained unchanged.",
        "replay": {"full": "Replay OK moments+metrics stop_repeat_drift",
                   "thin": "Replay OK thin stop_repeat_drift"},
        "no_e_formal": True, "no_test_access": True, "no_xml": True,
    }
    save_json(OUT / "report62.json", report)

    L = []
    A = L.append
    A("# §6.2 Hotdog 早期一次校准与固定光源复跑")
    A("")
    A("- **基线与包**：基线 `%s`；执行包 `Hotdog_6_2`（8/8 SHA256 通过）；锁定计划 `plan62.json` SHA256 `%s`（UTC `%s`）；工作目录 `%s`；结果目录 `results/hotdog_early_62/`。没有工程修订、没有覆盖旧包或旧结果。" % (BASE, ph, plan.get("created"), WORK))
    A("- **决定**：**`stop_repeat_drift`**。第一关 `repeat` 未通过，按协议不启动三种子 E 正式短程实验；E−F1、E−F0、Y−F1、Y−F0、E−Y 均未执行。所有自动授权标志为 `false`：`full_training_allowed=false`、`test_access_allowed=false`、`xml_allowed=false`、`model_selected=false`、`quality_claim=false`。保留 HU，不进入下一轮。" % ())
    A("- **范围**：固定三个种子 5181/5182/5183；F1 为固定 HU 的 §6.1R 同设计复跑（192 步、每步 6 视角、从 step 1999/sidecar 启动、三个影子光源求解在 64/112/160 后执行并丢弃）；E 仅在先导以 3 步检查工程路径。未读取测试图像/掩码、未做 XML 重光照、未启动 320 步完整训练、未按验证结果选模型。")
    A("- **校验**：CPU 测试 28/28；历史/适配器审计（§6.1R、§5.26、§5.20、§6.2 schedule）通过；F/E 先导 `pass_engineering=true`；三个 F1 正式作业完成并写入 `repeat62.json`、`scores62.json`、`cost62.json`、`tables62.md`、`manifest62.json`；完整 replay `Replay OK moments+metrics stop_repeat_drift` 与薄 replay `Replay OK thin stop_repeat_drift` 均通过；`manifest62.json` 11 个文件哈希通过。")
    A("")
    A("## 1　§6.1R 复核、旧数据哈希与四组×三种子 R−F 诊断")
    A("")
    A("- **旧清单**：`results/hotdog_joint_61R/manifest61.json` 的 17 个文件全部经字节/换行规范化校验（SHA256 与旧 manifest 一致），旧 `report_manifest61.json`（SHA256 `%s`）及旧结果文件亦保持未改；`audit62.review` 复核了 960 条正式评分（5 组合×3 种子×32 相机×2 抽样）和 10 指标×9 个配对/交互=90 组配对量，与 §6.1R 归档在 1e-10 内一致。旧判定仍为 `stop_this_joint_schedule`，不改写。" % OLD_REPORT61)
    A("- **回顾性 R−F 降噪前景 PSNR 四组/种子单元（每格 8 台相机先等权两抽样）**：")
    cells = np.asarray(rev["oracle"]["cells"], float)
    rows = [[SEEDS[i]] + ["%+.4f" % cells[i, j] for j in range(4)] for i in range(3)]
    A(md_table(["种子", "0°", "90°", "180°", "270°"], rows))
    A("- R−F 的 12 格中 8 格为正；5183×270° 单元贡献占 12 格带符号总差的 `%.2f%%`；去掉该单元剩余 11 格均值 `%+.5f dB`，去掉整个 5183 为 `%+.5f dB`，去掉整个 270° 为 `%+.5f dB`。三种子 MAE 均为正（变差）：%s。比例受正负抵消影响，不能解释为因果贡献或方差份额；bootstrap 只覆盖相机抽样，不能覆盖训练重复波动。" % (
        rev["oracle"]["share"] * 100, rev["oracle"]["without_joint_cell"], rev["oracle"]["without_5183"],
        rev["oracle"]["without_270"], " / ".join("%.6f" % x for x in rev["oracle"]["mae_by_seed"])))
    A("- **第 64 步早期目标诊断（仅回顾，不作本轮拟合输入）**：C 在 u=64 的未阻尼受限目标与 C 终灯的 24 维系数余弦为 %s，相对 L2 差为 %s；各臂第 64 步 MI 状态指纹均 3 个互不相同，5182 的三臂早期目标两两余弦仅 0.802–0.864。原因与风险见 `audit62.json`/`report62.json`；本轮只把这些作为早期单次更新的立项动机，不把它们解释为两种照明等价。" % (
        " / ".join("%.4f" % rev["early"][str(s)]["cos"] for s in SEEDS),
        " / ".join("%.2f%%" % (100 * rev["early"][str(s)]["relative_l2"]) for s in SEEDS)))
    A("- **§6.1R 显存口径勘误（独立追加，保留旧结果）**：§6.1R 使用的是单个累计 `PeakMeter`，且旧适配器在 `hook518.step`（最后一步内部调用 `evaluate()`）返回后才把 `gpu_peak_mib` 写入 `steps.jsonl`，所以旧 `5580 MiB` 的采样窗口可能包含评估，不能确认峰值发生在训练阶段。本轮在 `setup`、`MI_incl_light`、`evaluation` 三个独立 `PeakMeter` 以 0.5 s 周期记录；三个正式 F1 作业分别为 `1774 / 2962 / 5580 MiB`，先导为 `1774 / 2654 / 5142 MiB`。这支持旧 5580 是评估阶段峰值而非纯训练峰值；旧结果文件、旧报告和旧决定均不改动。采样值为 `nvidia-smi` 设备已用显存，包含上下文和其他进程，不能精确捕捉短峰值。" % ())
    A("")
    A("## 2　第一关：F1 与 F0 复现检查（全部用 F1−F0）")
    A("")
    A("- F0 为 §6.1R 归档固定 HU 作业；F1 为本轮三个新固定 HU 作业；两组的起点字段（u0 checkpoint、sidecar、优化器/LR/相机序列/渲染 key）逐项相同，F1 的每一步边界光壳均为 HU `%s`（无换灯），三个影子求解 proposal 全部丢弃。F1−F0 评价使用 32 台历史留出训练相机、2 抽样、3 种子。|" % vmax["hu_shell"][:12])
    rows = []
    thresholds = dict(mean=0.05, max_seed=0.10, seed_camera=0.20, mae=0.00020, prefix=0.002)
    obs = {
        "mean": abs(repeat["repeat"]["den_psnr"]["delta"]),
        "max_seed": max(abs(x) for x in repeat["repeat"]["den_psnr"]["seed"]),
        "seed_camera": repeat["repeat"]["den_psnr"]["mean_abs_seed_camera"],
        "mae": abs(repeat["repeat"]["den_mae"]["delta"]),
        "prefix": max(repeat["prefix_relative_l1"]),
    }
    for k, label in (("mean", "降噪前景 PSNR 平均差绝对值"), ("max_seed", "三个种子均值差绝对值的最大值"),
                     ("seed_camera", "各相机先均两抽样后 96 个差值的平均绝对值"),
                     ("mae", "降噪前景 MAE 平均差绝对值"), ("prefix", "各种子前 64 步 view_loss 相对 L1 最大值")):
        rows.append([label, "≤ %.5f" % thresholds[k], "%.7f" % obs[k], "PASS" if repeat["checks"][k] else "FAIL"])
    A(md_table(["指标", "上限", "F1−F0 实测", "结果"], rows))
    A("- **第一关结论**：五项中仅前缀指标通过，其余四项全部超过上限，`pass_repeat=false`，按预注册自动停止，未启动任何正式 E 或 Y 作业。不是通过重复跑挑选一个接近 F0 的 F1；不把误差归因于随机性，也不把 F1 优于 F0 当成新光源结论。" % ())
    A("")
    A("### 2.1 F1−F0 的完整逐指标配对结果")
    rows = []
    R = repeat["repeat"]
    for m in METRICS:
        q = R[m]
        rows.append([m, stat(q["right"], 7), stat(q["left"], 7), qtxt(q, 7), "%d/32" % q["wins"]])
    A("表 2A：全部 10 个指标（F0→F1；每格为 F1−F0 [95% 相机 bootstrap CI]；胜帧按该指标方向计数：PSNR/背景越高越好，MAE/MSE/linear 越低越好，`linear` 为线性 MSE，`mse` 为 sRGB MSE）。")
    A(md_table(["指标", "F0 均值", "F1 均值", "Δ F1−F0 [95% CI]", "胜帧"], rows))
    A("")
    rows = []
    for m in ("den_psnr", "den_mae", "raw_psnr", "den_bg", "raw_bg"):
        q = R[m]
        rows.append([m, qtxt(q, 7), "%d/%d/%d" % (q["wins"], q["ties"], 32 - q["wins"] - q["ties"]),
                     " / ".join("%+.5f" % x for x in q["seed"]),
                     " / ".join("%+.5f" % x for x in q["draw"]),
                     " / ".join("%+.5f" % x for x in q["rotations"]),
                     "[%+.5f, %+.5f]" % tuple(q["loo"]),
                     "%s (%+.5f)" % (q["worst"], q["worst_delta"]),
                     "%+.5f / %+.5f / %+.5f" % (q["leave_cell_min"], q["leave_group_min"], q["leave_seed_min"])])
    A("表 2B：核心指标逐种子/逐抽样/逐旋转组/留一相机/去掉单元后的最小剩余均值；`remove_cell/group/seed_min` 分别是去掉一个种子×旋转单元、一个完整旋转组、一个完整种子后的最小剩余均值。")
    A(md_table(["指标", "Δ [95% CI]", "胜/平/负", "种子 5181/5182/5183", "抽样 1/2", "旋转组 0/90/180/270", "留一范围", "最差相机 (Δ)", "去单元/组/种子最小值"], rows))
    A("")
    A("**F1−F0 降噪前景 PSNR 种子×旋转组单元（每格 8 台相机，先均两抽样）**：")
    rows = [[SEEDS[i]] + ["%+.4f" % float(q) for q in R["den_psnr"]["cells"][i]] for i in range(3)]
    A(md_table(["种子", "0°", "90°", "180°", "270°"], rows))
    A("")
    A("- **差异从何时开始**：第一步损失逐种子完全相同（最大绝对差 0）；最早出现非零差分为第 %d/%d/%d 步（5181/5182/5183），到第 4 步三者的相对 L1 差异均已超过 `1e-4`。前 64 步相对 L1 分别为 `%.7f / %.7f / %.7f`（阈值 0.002，故 prefix 通过）；第 65–192 步分别为 `%s`；全程分别为 `%s`。差异不是某个换灯事件后才有（F 没有换灯），也不是只出现在末段：第 2–3 步起已有微小数值分歧并贯穿训练，前 64 步虽小但物体轨迹和终点指纹已不再相同（三对 `terminal.object_state` 全部不同），最终在评估相机上放大为 `%+.5f dB` 的平均差。该轨迹只作复现失败诊断，不能把原因单独归为某一代码/硬件因素。" % (
        traj["5181"]["first_differing_step"], traj["5182"]["first_differing_step"], traj["5183"]["first_differing_step"],
        traj["5181"]["prefix_rel_l1"], traj["5182"]["prefix_rel_l1"], traj["5183"]["prefix_rel_l1"],
        " / ".join("%.7f" % traj[str(s)]["post64_rel_l1"] for s in SEEDS),
        " / ".join("%.7f" % traj[str(s)]["whole_rel_l1"] for s in SEEDS),
        R["den_psnr"]["delta"]))
    A("")
    A("## 3　E 的唯一一次更新与工程先导证据（正式 E 未执行）")
    A("")
    A("- **预注册停止**：第一关失败后 `run` 自动跳过三个 E，`jobs/` 中没有 `run_*_E.json`，`scores62.json` 只有 `F1-F0`，没有 E/Y 正式评分、置信区间或门槛判定。因此不能报告 E−F1、E−F0、Y−F1、Y−F0 或 E−Y 的任何正式数值；这些均为未测项。" % ())
    A("- **工程先导 E（仅 3 步，不作质量结论）**：种子 5181，`at=[1,2]`，仅使用 FIT 前两台和训练图；第一次事件 u=1 的有效更新为 `applied = proposal / 0.5 = 2×proposal`，`max|Bθ|=0.25`（边界），应用壳 `%s`；第二次事件 u=2 的 `applied == prior`，壳保持不变（第二次 proposal 被丢弃）；`bound_shell` 长度 3，恰为前 1 步 HU `%s`、后 2 步目标壳；`eval_shell` 为 E=目标壳、Y=HU 壳。先导 E 的步 1/2/3 均有 SDF 和反射率非零梯度/更新，具体见 `report62.json`。" % (
        pilot_e["events"][0]["shell"][:12], pilot_e["checks"]["shell"][:12]))
    A("- **先导工程检查**：E/F 两先导均 `neural_calls=0`；`trace.setup_calls` 全部接口 0，`active_field==last_field`，`pipeline_loads=[1999]`，`denied=[]`，`unclassified_loads=[]`；`pdf.sample_pdf_rel=0`，`min_pdf=%.9f`；`guard.mode=train`、`blocked=[]`，只读 180 训练图；8192 方向 CUDA/Torch 组合器最大相对误差 `%.3e`，`probe_change=%.8f`，命中 ID/valid/keep 不变；先导 E VJP 调用 `%d`、先导 F `%d`；先导 SDF 梯度范围 `%.4f–%.4f`、反射率梯度范围 `%.5f–%.5f`。正式 F1 三个作业的 `bound_shell` 长度 192 均为 HU 单壳，事件应用增益均为 0（影子 proposal 丢弃），每作业 VJP `%s`，同样零 neural 与 180 训练图白名单。由于正式 E 未运行，以上仅证明先导接口和 F1 控制路径，不是正式 E 统计证据。" % (
        vmax["pdf_min_min"], vmax["compositor"], vmax["probe_change_min"],
        vmax["vjp_pilot"][0], vmax["vjp_pilot"][-1], vmax["sdf_grad_min"], vmax["sdf_grad_max"],
        vmax["rho_grad_min"], vmax["rho_grad_max"], ",".join(map(str, vmax["vjp_formal"]))))
    A("")
    A("## 4　训练、求光、评估与分阶段显存成本")
    A("")
    rows = []
    for z in report["all_job_summaries"]:
        rows.append([z["name"], z["seed"], z["arm"], z["n"], "%.2f" % z["process_s"],
                     "%.2f" % z["mi_incl_s"], " / ".join("%.2f" % x for x in z["refresh_s"]),
                     "%.2f" % z["estimated_MI_without_shadow_s"], "%.2f" % z["eval_setup_s"],
                     "%s / %s / %s" % (z["peaks_mib"]["setup"], z["peaks_mib"]["MI_incl_light"], z["peaks_mib"]["evaluation"])])
    A("表 4：五个实际进程（2 先导 + 3 正式 F1）。`process_s` 是子进程 wall；`mi_incl_s` 含三路影子求解；`estimated_MI_without_shadow_s` 是 `mi_incl_s` 减去未应用/影子刷新墙钟的算术估算（E 仅扣后两次，F 扣三次）；`eval_setup_s=process_s−mi_incl_s`。显存列为 `setup / MI_incl_light / evaluation` 三个独立 0.5 s `nvidia-smi` 采样峰值，含上下文/其他进程，不能精确捕捉短峰值。")
    A(md_table(["作业", "种子", "臂", "步数", "process_s", "mi_incl_s", "refresh_s (三次或两次)",
                "estimated_MI_without_shadow_s", "eval+setup_s", "峰值 MiB setup/MI/evaluation"], rows))
    A("")
    A("- **汇总**：2 先导 wall 合计 `%.3f s`（F %.2f s、E %.2f s）；3 正式 F1 wall 合计 `%.3f s = %.4f h`（均值 `%.2f s = %.2f min`）；五项合计 `%.3f s = %.4f h`，与 `cost62.json` 的 `sum_s=%.2f s` 一致（其 `formal_s=%.2f s`）。正式 F1 的 `mi_incl_s` 合计 `%.2f s`，影子刷新合计 `%.2f s`，扣除影子求解后的训练段算术估算合计 `%.2f s`；评估+启动残差合计 `%.2f s`。无正式 E，故无 E 训练/求光/评估耗时。" % (
        pilot_wall, jobs["pilot_5181_F"]["wall_s"], jobs["pilot_5181_E"]["wall_s"],
        formal_wall, formal_wall / 3600.0, formal_wall / 3.0, formal_wall / 180.0,
        cost["sum_s"], cost["sum_s"] / 3600.0, cost["sum_s"], cost["formal_s"],
        sum(f1[s]["mi_wall"] for s in SEEDS), sum(sum(e["seconds"] for e in f1[s]["events"]) for s in SEEDS),
        sum(cost["by_job"]["run_%d_F" % s]["estimated_MI_without_shadow_s"] for s in SEEDS),
        sum(jobs["run_%d_F" % s]["wall_s"] - f1[s]["mi_wall"] for s in SEEDS)))
    A("- **失败尝试成本**：本轮无工程失败或重跑，无修订包；`stop_repeat_drift` 是预注册科学停止，不产生失败重试费用。没有为 E 启动任何 GPU 作业，因此没有 E 的影子/正式训练费用。")
    A("- **§6.1R 显存边界已更正**：旧 5580 MiB 不能归属为纯训练片段；本轮分阶段测量见第 1 节：正式 F1 的 setup 1774、MI（含求光）2962、evaluation 5580 MiB；先导为 1774/2654/5142 MiB。旧 §6.1R 文件和结论保留。" % ())
    A("")
    A("## 5　全部门槛、未测项、决定与适用范围")
    A("")
    A("- **预注册门槛逐项**：")
    rows = []
    for k, label in (("mean", "平均降噪前景 PSNR 差绝对值 ≤0.05 dB"), ("max_seed", "最大逐种子均值差绝对值 ≤0.10 dB"),
                     ("seed_camera", "各相机两抽样平均后 96 差绝对均值 ≤0.20 dB"), ("mae", "降噪前景 MAE 平均差绝对值 ≤0.00020"),
                     ("prefix", "各种子前 64 步 view_loss 相对 L1 最大值 ≤0.002")):
        rows.append([label, "%.7f" % obs[k], "PASS" if repeat["checks"][k] else "FAIL"])
    A(md_table(["第一关条件", "F1−F0 实测", "结果"], rows))
    A("- **决定字段**：`scores62.json` 的 `decision.outcome=stop_repeat_drift`，`decision.gates={repeat:false}`，四个自动许可/声明字段均 `false`；`tables62.md` 无 E/Y 行。按 RUN_6_2 §3，第一关任意一项不通过即 `stop_repeat_drift`，不启动正式 E；不将 F1 对 F0 的 `+0.354 dB` 解释为固定 HU 的新收益或联合优化收益。" % ())
    A("- **未测项**：E−F1、E−F0、Y−F1、Y−F0、E−Y 的全部指标与区间；正式 E 的 PSNR/MAE/raw/背景/门槛；完整 320 步训练；测试图像/测试掩码；XML 重光照；独立测试集；其他场景、其他 spp 或新模型部署。先导 E 的 3 步数据只属于工程验证，不得当作质量证据。" % ())
    A("- **适用范围**：Hotdog 单场景、既有 32 台历史留出的训练阶段相机、3 个固定训练种子、§6.1R 的相机表/渲染与 OptiX 评分协议、固定 HU 复跑与 3 步 E 先导。结果不支持继续 E 阶段，不授权完整训练、测试或 XML，也不自动进入下一轮。" % ())
    A("")
    A("## 6　RUN_6_2 七问逐项回答")
    A("")
    A("1. **旧数据 17 个哈希、960 条记录、90 组区间是否一致？四组×三种子复算怎样？** 是。旧 manifest 的 17 个文件哈希与归档逐项一致，旧报告清单 `%s` 未变；`audit62.review` 复核 960 条记录、90 个指标-配对量在 1e-10 内一致，旧判定仍为 `stop_this_joint_schedule`。R−F 四组×三种子降噪前景 PSNR 单元为 5181 `+0.3990/−0.0822/−0.1898/+0.0620`、5182 `−0.4174/+0.0919/−0.0769/+0.3267`、5183 `+0.1169/+0.2609/+0.1097/+1.4488`；5183×270° 占 12 格带符号总差 `70.69%%`，去掉该单元剩 11 格均值 `+0.05461 dB`，去掉整个 5183 为 `+0.01415 dB`，去掉整个 270° 为 `+0.02356 dB`；12 格中 8 格为正，三种子 MAE 均变差。" % OLD_REPORT61)
    A("2. **F1−F0 五项差异分别是多少，差异从前缀还是后续开始扩大？若失败报告停止和未执行项。** 五项为：平均降噪前景 PSNR 差绝对值 `%.6f`（上限 0.05）、最大逐种子均值差绝对值 `%.6f`（上限 0.10）、96 个种子-相机差平均绝对值 `%.6f`（上限 0.20）、平均降噪 MAE 差绝对值 `%.6f`（上限 0.00020）、各种子前 64 步 view_loss 相对 L1 最大值 `%.7f`（上限 0.002）。前四 FAIL、prefix PASS；F1−F0 降噪前景 PSNR `+0.354038 [0.210414, 0.504361]` dB，F1 比 F0 更好但不是复现。差异第一步完全相同，最早在第 2–3 步出现微小差异，前 64 步相对 L1 已 `2.65e-4/3.57e-4/3.03e-4`，后 64–192 步 `3.29e-4/4.11e-4/2.42e-4`，从早期贯穿并在终点放大，且三个对象状态指纹均不同。因第一关失败，决定 `stop_repeat_drift`，正式 E/Y、E 质量指标、完整训练、测试和 XML 均未执行。" % (
        obs["mean"], obs["max_seed"], obs["seed_camera"], obs["mae"], obs["prefix"]))
    A("3. **E 的唯一生效更新是否只依赖第 64 步和当时训练数据？检查各步壳指纹、更新上限、方向反向、实际 SDF 和材质更新与白名单。** 按代码与先导：E 只使用第一次刷新（正式为 u=64，先导为 u=1）自己的受限目标（`applied=2×proposal`，即去掉 0.5 阻尼），之后所有刷新 `applied==prior`；先导 u=1 目标 `max|Bθ|=0.25`（上限），u=2 保持；先导 `bound_shell` 为第 1 步 HU、后 2 步目标，正式 E 未执行故没有正式 192 步壳指纹。先导 E VJP `%d`、组合器 `%.3e`、probe_change `%.6f`，步 1/2/3 SDF/rho 更新均非零，零 neural、180 训练图白名单、只读 FIT 前两台，无测试读取。正式 F1 的 192 个 `bound_shell` 全为 HU 单壳，影子 proposal 全丢弃；没有正式 E 质量证据。" % (
        pilot_e["vjp"], vmax["compositor"], vmax["probe_change_min"]))
    A("4. **E−F1、E−F0 的 PSNR、MAE、raw、背景、区间、逐种子和逐旋转结果如何？去掉最大贡献单元后是否保持？** 未执行，全部为空缺项。第一关 F1−F0 四项失败触发预注册停止，没有任何 E 正式作业或 E−F1/E−F0 配对区间；因此不能报告 PSNR、MAE、raw、背景、种子/旋转组或去单元结论。")
    A("5. **换回 HU 后 Y−F1 与 Y−F0 是否满足兼容性？报告 E−Y。不要解释为真实反射率误差。** 未执行；Y 正式作业不存在，Y−F1、Y−F0 和 E−Y 均无正式评分。先导 E 的 Y 仅用于 3 步工程检查，不能作为兼容性或真实反射率误差证据。")
    A("6. **汇总训练、求光、评估、各阶段显存与失败尝试成本；含影子求解实测与剔除后估算。** 2 先导 wall `%.3f s`（F `%.2f`、E `%.2f`）；3 正式 F1 wall `%.3f s = %.4f h`（均值 `%.2f s`）；五项总 `%.3f s = %.4f h`。正式 F1 `mi_incl_s` 合计 `%.2f s`，三次影子刷新合计 `%.2f s`，算术剔除后 `estimated_MI_without_shadow_s` 合计 `%.2f s`；`eval+setup` 合计 `%.2f s`。分阶段显存（0.5 s 设备已用峰值）正式 F1 为 setup/MI/evaluation `1774/2962/5580 MiB`，先导为 `1774/2654/5142 MiB`；不含短峰值保证，包含上下文/其他进程。无工程失败或重跑，无 E 费用。§6.1R 旧 5580 MiB 的统计边界已更正为可能含评估，旧结果不改。" % (
        pilot_wall, jobs["pilot_5181_F"]["wall_s"], jobs["pilot_5181_E"]["wall_s"],
        formal_wall, formal_wall / 3600.0, formal_wall / 3.0, cost["sum_s"], cost["sum_s"] / 3600.0,
        sum(f1[s]["mi_wall"] for s in SEEDS), sum(sum(e["seconds"] for e in f1[s]["events"]) for s in SEEDS),
        sum(cost["by_job"]["run_%d_F" % s]["estimated_MI_without_shadow_s"] for s in SEEDS),
        sum(jobs["run_%d_F" % s]["wall_s"] - f1[s]["mi_wall"] for s in SEEDS)))
    A("7. **报告完整门槛、决策、未测项与适用范围；只提交本轮报告，不自行进入下一轮。** 完整第一关五项和结果见上：`mean=false`、`max_seed=false`、`seed_camera=false`、`mae=false`、`prefix=true`，`pass_repeat=false`；`decision.outcome=stop_repeat_drift`，`gates={repeat:false}`，自动标志 `full_training_allowed/test_access_allowed/xml_allowed/model_selected/quality_claim` 全为 `false`。逐项通过/失败、未测项（E/Y、320 步、测试、XML、独立验证）和适用范围已列第 5 节。本轮结束，不进入 §6.2 之外的下一步或 §6.3。")
    A("")
    A("## 7　归档、哈希与复跑")
    A("")
    A("- 结果目录 `results/hotdog_early_62/` 包含锁定 `plan62.json`、`pilot62.json`、`repeat62.json`、`scores62.json`、`cost62.json`、`tables62.md`、`manifest62.json`（11 文件哈希通过）、5 份 `jobs/*.json`（2 先导 + 3 F1）及报告 `SUMMARY.md`、`audit62.json`、`report62.json`、`versions62.json`、`report_manifest62.json`。脚本与轻量证据备份根 `E:/projPaperNew_62/backup/R/`；未归档模型、重日志、大数组或凭据。")
    A("- 未改动旧 `Hotdog_6_1`/`Hotdog_6_1R` 包和 `results/hotdog_joint_61R/`、`results/hotdog_joint_61/`；`step5/Head 5.10 本地实验指令与复算脚本.md` SHA256 `%s` 保持；`docs/RESULTS.md` 仅在末尾追加 §6.2。完整/薄 replay 均不重渲染、不读取原始像素。" % sha(step5))
    A("- **版本**：%s；Python %s；torch %s / CUDA %s；NumPy %s；SciPy %s；Dr.Jit %s；Mitsuba %s；GPU %s。" % (
        versions.get("platform"), versions.get("python"), versions.get("torch"), versions.get("cuda"),
        versions.get("numpy"), versions.get("scipy"), versions.get("drjit"), versions.get("mitsuba"), versions.get("gpu")))
    A("\n## 复跑命令\n")
    A("```bash\ncd D:/projPaperNew\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_2/test62.py\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_2/run62.py audit --repo .\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_2/run62.py plan --repo . --work E:/projPaperNew_62\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_2/run62.py pilot --repo . --work E:/projPaperNew_62\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_2/run62.py run --repo . --work E:/projPaperNew_62\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_2/run62.py replay --repo . --work E:/projPaperNew_62\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_2/run62.py replay --repo . --work E:/projPaperNew_62 --thin\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe experiments/hotdog_report62.py\n```\n")

    section = "\n".join(L) + "\n"
    write_lf(OUT / "SUMMARY.md", section)
    docs_path = docs
    docs_before = docs_path.read_text(encoding="utf-8")
    docs_after = docs_before.rstrip("\n") + "\n\n" + section
    write_lf(docs_path, docs_after)
    if not docs_path.read_text(encoding="utf-8").startswith(docs_before.rstrip("\n")):
        raise AssertionError("docs prefix changed")

    backup_root = WORK / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest62.json"
    if manifest_path.exists():
        manifest_path.unlink()
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p != manifest_path)
    report_files = {}
    for p in files:
        rel = p.relative_to(OUT).as_posix()
        dst = backup_root / "results" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(p), str(dst))
        h = sha(p)
        if sha(dst) != h:
            raise AssertionError(("backup", rel))
        report_files[rel] = {"sha256": h, "bytes": p.stat().st_size}
    code_files = {}
    for p in sorted(PKG.iterdir()):
        if p.is_file() and p.suffix in (".py", ".md", ".txt", ".json"):
            rel = "code/Hotdog_6_2/" + p.name
            dst = backup_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(p), str(dst))
            h = sha(p)
            if sha(dst) != h:
                raise AssertionError(("code backup", rel))
            code_files[rel] = {"sha256": h, "bytes": p.stat().st_size}
    sb = backup_root / "code" / "experiments" / Path(__file__).name
    sb.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(Path(__file__).resolve()), str(sb))
    if sha(sb) != sha(Path(__file__).resolve()):
        raise AssertionError("script backup")
    code_files["code/experiments/" + Path(__file__).name] = {"sha256": sha(sb), "bytes": sb.stat().st_size}
    db = backup_root / "docs" / "RESULTS.md"
    db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(docs_path), str(db))
    if sha(db) != sha(docs_path):
        raise AssertionError("docs backup")
    man = {
        "stage": "6.2", "utc": utcnow(), "base": BASE, "package": "Hotdog_6_2",
        "plan_sha256": ph, "package_checks": {k: v["expected"] for k, v in pkg_checks.items()},
        "decision": decision, "repeat_checks": repeat["checks"], "pass_repeat": bool(repeat["pass_repeat"]),
        "repeat_limits": plan["repeat_limits"],
        "formal_wall_s": formal_wall, "formal_training_s": sum(f1[s]["mi_wall"] for s in SEEDS),
        "formal_light_s": sum(sum(e["seconds"] for e in f1[s]["events"]) for s in SEEDS),
        "pilot_wall_s": pilot_wall, "official_cost62_sum_s": cost["sum_s"],
        "manifest62_sha256": sha(OUT / "manifest62.json"), "scores62_sha256": sha(OUT / "scores62.json"),
        "tables62_sha256": sha(OUT / "tables62.md"), "repeat62_sha256": sha(OUT / "repeat62.json"),
        "report62_sha256": sha(OUT / "report62.json"), "versions62_sha256": sha(OUT / "versions62.json"),
        "audit62_sha256": sha(OUT / "audit62.json"), "summary_sha256": sha(OUT / "SUMMARY.md"),
        "report_files": report_files, "code_files": code_files, "backup_root": str(backup_root),
        "old_manifest61_sha256": OLD_MAN61, "old_report_manifest61_sha256": OLD_REPORT61,
        "step5_head510_sha256": sha(step5), "docs_RESULTS": {
            "path": "docs/RESULTS.md", "sha256": sha(docs_path),
            "prefix_preserved": True, "summary_sha256": sha(OUT / "SUMMARY.md")},
    }
    save_json(manifest_path, man)
    dst = backup_root / "results" / "report_manifest62.json"
    shutil.copy2(str(manifest_path), str(dst))
    if sha(dst) != sha(manifest_path):
        raise AssertionError("manifest backup")
    for rel, meta in report_files.items():
        if sha(backup_root / "results" / rel) != meta["sha256"]:
            raise AssertionError(("backup verify", rel))
    print(json.dumps({"ok": True, "summary": str(OUT / "SUMMARY.md"), "report_manifest": str(manifest_path),
                      "report_manifest_sha256": sha(manifest_path), "docs_sha256": sha(docs_path),
                      "report_files": len(report_files), "code_files": len(code_files),
                      "decision": decision, "formal_wall_s": formal_wall, "pilot_wall_s": pilot_wall,
                      "backup_root": str(backup_root)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
