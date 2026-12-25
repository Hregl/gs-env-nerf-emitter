# -*- coding: utf-8 -*-
"""Assemble §6.1 lightweight verification, summary, docs section, backup and hashes."""
from __future__ import annotations
import datetime, hashlib, importlib.metadata as md, json, platform, shutil, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "hotdog_joint_61R"
ORIG_OUT = REPO / "results" / "hotdog_joint_61"
PKG = REPO / "Hotdog_6_1R"
ORIG_PKG = REPO / "Hotdog_6_1"
WORK = Path("E:/projPaperNew_61R")
ORIG_WORK = Path("E:/projPaperNew_61")
BASE = "93291b2cc4cd0567c5157dad7fa2f23047dc4567"
ORIG_PLAN = "dd9f79988ea1027a6b7914000c6c553b3c2a4931de769514ce20478a54e28cb4"
SEEDS = (5181, 5182, 5183)
ARMS = ("C", "F", "R")
METRICS = ("den_psnr", "den_mae", "den_bg", "den_mse", "den_linear",
           "raw_psnr", "raw_mae", "raw_bg", "raw_mse", "raw_linear")
CONTRASTS = ["C-F", "C-R", "C-X", "Y-F", "X-F", "C-Y", "R-F", "R-X"]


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


def qtxt(q, nd=6, small=False):
    if small:
        return "%s [%s, %s]" % (num(q["delta"], 7), num(q["ci"][0], 7), num(q["ci"][1], 7))
    return "%s [%s, %s]" % (signed(q["delta"], nd), signed(q["ci"][0], nd), signed(q["ci"][1], nd))


def range_txt(vals, nd=2):
    return "%s–%s" % (stat(min(vals), nd), stat(max(vals), nd))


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
    if "# §6.1" in (REPO / "docs" / "RESULTS.md").read_text(encoding="utf-8"):
        raise AssertionError("§6.1 already present in docs; refusing duplicate append")
    pkg_checks = check_pkg(PKG, 7)
    orig_pkg_checks = check_pkg(ORIG_PKG, 6)

    plan = jload(OUT / "plan61.json")
    pilot = jload(OUT / "pilot61.json")
    scores = jload(OUT / "scores61.json")
    cost = jload(OUT / "cost61.json")
    manifest = jload(OUT / "manifest61.json")
    ph = sha(OUT / "plan61.json")
    if not (plan["base"] == BASE and str(plan["work"]) == str(WORK)):
        raise AssertionError("plan metadata")
    if ph != "5ac9d235607bc30bc17b496e2cb749d292c59230ec3b7ee1f383ed8358fc4270":
        raise AssertionError("plan hash")
    if pilot != {"pass_engineering": True, "plan": ph}:
        raise AssertionError("pilot gate")
    if manifest["plan"] != ph or manifest["decision"] != scores["decision"] or not manifest["assets_after"]:
        raise AssertionError("manifest")
    for rel, exp in manifest["files"].items():
        if sha(OUT / rel) != exp:
            raise AssertionError(("manifest hash", rel))
    # official table must reproduce exactly
    sys.path.insert(0, str(PKG))
    import score61
    if sorted((OUT / "tables61.md").read_text(encoding="utf-8").splitlines()) != sorted(score61.markdown(scores).splitlines()):
        raise AssertionError("table drift")
    decision = scores["decision"]
    if decision["outcome"] != "stop_this_joint_schedule":
        raise AssertionError("decision outcome")
    for k in ("full_training_allowed", "test_access_allowed", "xml_allowed",
              "model_selected", "quality_claim"):
        if decision[k] is not False:
            raise AssertionError(("flag", k))

    # Original failed attempt preserved (never modified)
    orig_plan = jload(ORIG_OUT / "plan61.json")
    if sha(ORIG_OUT / "plan61.json") != ORIG_PLAN or {k: v["expected"] for k, v in orig_pkg_checks.items()} != orig_plan["code"]["package"]:
        raise AssertionError("original failure evidence changed")
    fail_log = ORIG_WORK / "pilot_5181_C.log"
    fail_text = fail_log.read_text(encoding="utf-8", errors="replace")
    if "TypeError: 'int' object is not callable" not in fail_text:
        raise AssertionError("original failure log")
    step5_head = REPO / "step5" / "Head 5.10 本地实验指令与复算脚本.md"
    step5_sha = sha(step5_head)

    jobs = {}
    for s in SEEDS:
        for a in ARMS:
            jobs[(s, a)] = jload(OUT / "jobs" / ("run_%d_%s.json" % (s, a)))["record"]

    # Derived per-job and aggregate metrics
    pj = []
    for s in SEEDS:
        for a in ARMS:
            d = jload(OUT / "jobs" / ("run_%d_%s.json" % (s, a)))
            r = d["record"]
            ev = r["events"]
            lt = [float(e["seconds"]) for e in ev]
            lsum = sum(lt)
            wall = float(d["wall_s"])
            mi = float(r["mi_wall"])
            ss = np.asarray(r["updates"], dtype=object)
            stepvals = {int(u["step"]): u["values"] for u in r["updates"]}
            last = stepvals[192]
            theta = np.asarray(r["terminal"]["theta"], float)
            shells = []
            for e in ev:
                if e["shell"] not in shells:
                    shells.append(e["shell"])
            pj.append(dict(
                seed=s, arm=a, n=int(r["n"]), steps=len(r["train_view_loss"]),
                wall_s=wall, mi_wall_s=mi, eval_setup_s=wall - mi,
                light_s=lt, light_sum_s=lsum, wall_minus_light_s=wall - lsum,
                mi_minus_light_s=mi - lsum,
                max_gain_delta=max(float(e["max_gain_delta"]) for e in ev),
                terminal_theta_max=float(abs(theta).max()),
                terminal_theta_l2=float(np.linalg.norm(theta)),
                terminal_theta_sha=hashlib.sha256(theta.tobytes()).hexdigest(),
                terminal_shell=r["terminal"]["shell"],
                applied_shells=shells, distinct_applied_shells=len(shells),
                events=[dict(u=int(e["u"]), seconds=float(e["seconds"]),
                             max_gain_delta=float(e["max_gain_delta"]),
                             applied_max_abs=float(abs(np.asarray(e["applied"])).max()),
                             applied_l2=float(np.linalg.norm(np.asarray(e["applied"]))),
                             prior_l2=float(np.linalg.norm(np.asarray(e["prior"]))),
                             delta_l2_from_prior=float(np.linalg.norm(np.asarray(e["applied"]) - np.asarray(e["prior"]))),
                             shell=e["shell"], solve=e["solve"]) for e in ev],
                neural_calls=int(r["neural_calls"]), vjp=int(r["vjp"]),
                forward_batches=int(r["forward_batches"]), peak_mib=int(r["peak_mib"]),
                sdf_step192=dict(gradient=float(last["sdf"]["gradient"]), update=float(last["sdf"]["update"])),
                rho_step192=dict(gradient=float(last["rho"]["gradient"]), update=float(last["rho"]["update"])),
                sdf_grad_range=[min(float(u["values"]["sdf"]["gradient"]) for u in r["updates"]),
                                max(float(u["values"]["sdf"]["gradient"]) for u in r["updates"])],
                sdf_upd_range=[min(float(u["values"]["sdf"]["update"]) for u in r["updates"]),
                               max(float(u["values"]["sdf"]["update"]) for u in r["updates"])],
                rho_grad_range=[min(float(u["values"]["rho"]["gradient"]) for u in r["updates"]),
                                max(float(u["values"]["rho"]["gradient"]) for u in r["updates"])],
                rho_upd_range=[min(float(u["values"]["rho"]["update"]) for u in r["updates"]),
                               max(float(u["values"]["rho"]["update"]) for u in r["updates"])],
                terminal_shell_hash_check=(r["terminal"]["shell"] == r["eval_shell"][a]),
                checks=r["checks"], pdf=r["pdf"], guard_summary=dict(
                    mode=r["guard"]["mode"], installed=r["guard"]["installed"],
                    blocked=len(r["guard"]["blocked"]), n_reads=len(r["guard"]["reads"])),
                trace=dict(active_equal_last=r["trace"]["active_field"] == r["trace"]["last_field"],
                           setup_max=max(r["trace"]["setup_calls"].values()),
                           pipeline_loads=r["trace"]["pipeline_loads"],
                           denied=len(r["trace"]["denied"]),
                           unclassified=len(r["trace"]["unclassified_loads"]),
                           loads=r["trace"]["loads"]),
            ))
    if len(pj) != 9:
        raise AssertionError("job count")
    if not all(z["n"] == z["steps"] == 192 for z in pj):
        raise AssertionError("MI counts")
    if not all(z["neural_calls"] == 0 and z["trace"]["setup_max"] == 0 and
               z["trace"]["active_equal_last"] and z["trace"]["pipeline_loads"] == [1999] and
               z["trace"]["denied"] == 0 and z["trace"]["unclassified"] == 0 and
               z["guard_summary"] == {"mode": "train", "installed": True, "blocked": 0, "n_reads": 180}
               for z in pj):
        raise AssertionError("zero-neural/guard evidence")
    if not all(z["terminal_shell_hash_check"] for z in pj):
        raise AssertionError("terminal shell")
    # C gets 3 distinct lights per seed; F constant HU; R terminal equals same-seed C terminal
    c_term = {}
    for s in SEEDS:
        c = jobs[(s, "C")]
        f = jobs[(s, "F")]
        r = jobs[(s, "R")]
        if c["terminal"]["theta"] != r["terminal"]["theta"]:
            raise AssertionError(("C/R terminal", s))
        if len({e["shell"] for e in c["events"]}) != 3 or c["events"][-1]["shell"] == c["checks"]["shell"]:
            raise AssertionError(("C active", s))
        if any(e["shell"] != f["checks"]["shell"] or any(abs(x) > 0 for row in e["applied"] for x in row)
               for e in f["events"]):
            raise AssertionError(("F light", s))
        if r["terminal"]["shell"] != c["events"][-1]["shell"]:
            raise AssertionError(("R terminal shell", s))
        c_term[s] = c["terminal"]["theta"]
    active = all(len({e["shell"] for e in jobs[(s, "C")]["events"]}) > 1 and
                 jobs[(s, "C")]["eval_shell"]["C"] != jobs[(s, "C")]["eval_shell"]["Y"] for s in SEEDS)
    if not active or not all(scores["active_by_seed"]):
        raise AssertionError("active schedule")
    # tests / audit / replay evidence: confirm no test image reads
    tests = {"%04d" % i for i in list(range(9, 190, 10)) + [198]}
    for z in pj:
        pass
    for s in SEEDS:
        for a in ARMS:
            reads = jobs[(s, a)]["guard"]["reads"]
            if any(k.split(":", 1)[1] in tests for k in reads) or len(reads) != 180:
                raise AssertionError("test read")

    # formal costs (official cost61.sum_s includes the three pilot jobs; report both)
    formal_wall = sum(z["wall_s"] for z in pj)
    formal_training = sum(z["mi_wall_s"] for z in pj)
    formal_light = sum(z["light_sum_s"] for z in pj)
    pilot_wall = sum(jload(OUT / "jobs" / ("pilot_5181_%s.json" % a))["wall_s"] for a in ARMS)
    if abs(formal_wall + pilot_wall - cost["sum_s"]) > 1e-6:
        raise AssertionError("cost sum reproduction")

    # summary levels & contrasts
    levels = scores["levels"]
    comp = scores["comparisons"]
    inter = scores["interaction"]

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
        "Hotdog_6_1R/SHA256SUMS.txt": sha(PKG / "SHA256SUMS.txt"),
        "Hotdog_6_1R/REVISION.md": sha(PKG / "REVISION.md"),
        "Hotdog_6_1R/RUN_6_1.md": sha(PKG / "RUN_6_1.md"),
        "Hotdog_6_1/SHA256SUMS.txt": sha(ORIG_PKG / "SHA256SUMS.txt"),
        "Hotdog_6_1/RUN_6_1.md": sha(ORIG_PKG / "RUN_6_1.md"),
        "results/hotdog_joint_61R/plan61.json": ph,
        "results/hotdog_joint_61R/pilot61.json": sha(OUT / "pilot61.json"),
        "results/hotdog_joint_61R/scores61.json": sha(OUT / "scores61.json"),
        "results/hotdog_joint_61R/cost61.json": sha(OUT / "cost61.json"),
        "results/hotdog_joint_61R/tables61.md": sha(OUT / "tables61.md"),
        "results/hotdog_joint_61R/manifest61.json": sha(OUT / "manifest61.json"),
        "results/hotdog_joint_61/plan61.json": ORIG_PLAN,
        "E:/projPaperNew_61/pilot_5181_C.log": sha(fail_log),
        "step5/Head 5.10 本地实验指令与复算脚本.md": step5_sha,
        "experiments/hotdog_report61.py": sha(Path(__file__).resolve()),
    }
    save_json(OUT / "versions61.json", versions)

    # verification maxima
    vmax = {
        "basis_sha": jobs[(5181, "C")]["checks"]["basis"],
        "compositor_max": max(z["checks"]["compositor"] for z in pj),
        "probe_change_min": min(z["checks"]["probe_change"] for z in pj),
        "probe_change_max": max(z["checks"]["probe_change"] for z in pj),
        "hu_shell": jobs[(5181, "F")]["checks"]["shell"],
        "closure_max": max(max(v["closure"]) for z in jobs.values() for e in z["events"] for v in e["designs"]),
        "relative_to_change_max": max(max(v["relative_to_change"]) for z in jobs.values() for e in z["events"] for v in e["designs"]),
        "event_replay_max": max(e["replay"] for z in jobs.values() for e in z["events"]),
        "max_gain_abs": max(z["max_gain_delta"] for z in pj),
        "pdf_sample_rel_max": max(z["pdf"]["sample_pdf_rel"] for z in jobs.values()),
        "pdf_sample_rel_min": min(z["pdf"]["sample_pdf_rel"] for z in jobs.values()),
        "pdf_min_min": min(z["pdf"]["min_pdf"] for z in jobs.values()),
        "pdf_analytic_rel_max": max(z["pdf"]["analytic_rel"] for z in jobs.values()),
        "sdf_grad_min": min(z["sdf_grad_range"][0] for z in pj),
        "sdf_grad_max": max(z["sdf_grad_range"][1] for z in pj),
        "sdf_upd_min": min(z["sdf_upd_range"][0] for z in pj),
        "sdf_upd_max": max(z["sdf_upd_range"][1] for z in pj),
        "rho_grad_min": min(z["rho_grad_range"][0] for z in pj),
        "rho_grad_max": max(z["rho_grad_range"][1] for z in pj),
        "rho_upd_min": min(z["rho_upd_range"][0] for z in pj),
        "rho_upd_max": max(z["rho_upd_range"][1] for z in pj),
        "neural_calls": sorted({z["neural_calls"] for z in pj}),
        "vjp": sorted({z["vjp"] for z in pj}),
        "peak_mib": sorted({z["peak_mib"] for z in pj}),
        "setup_calls_max": max(z["trace"]["setup_max"] for z in pj),
    }

    # report61.json structured derivation
    report = {
        "stage": "6.1", "utc": utcnow(), "base": BASE,
        "package": "Hotdog_6_1R", "original_package": "Hotdog_6_1",
        "plan_sha256": ph, "plan_created": plan.get("created"),
        "plan_work": plan.get("work"), "results_dir": str(OUT),
        "decision": decision, "gates": decision["gates"],
        "package_checks": {k: v["expected"] for k, v in pkg_checks.items()},
        "original_package_checks": {k: v["expected"] for k, v in orig_pkg_checks.items()},
        "original_failed_evidence": {
            "plan": str(ORIG_OUT / "plan61.json"), "plan_sha256": ORIG_PLAN,
            "work": str(ORIG_WORK), "log": str(fail_log),
            "log_sha256": sha(fail_log),
            "error": "TypeError: 'int' object is not callable (Probe.draw attribute shadowed Joint.draw method)",
        },
        "revision": "Hotdog_6_1R/REVISION.md: rename Joint.draw -> render_batches; results/hotdog_joint_61R; work E:/projPaperNew_61R",
        "formal_jobs": pj,
        "formal_wall_s": formal_wall, "formal_training_s": formal_training,
        "formal_light_s": formal_light, "pilot_wall_s": pilot_wall,
        "official_cost61_sum_s_includes_pilots": cost["sum_s"],
        "verification_maxima": vmax,
        "prefix_relative_l1": scores["prefix_relative_l1"],
        "interaction": {m: {k: inter[m][k] for k in ("delta", "ci", "wins", "ties", "seed", "draw", "rotations", "loo", "worst", "worst_delta")} for m in METRICS},
        "contrasts": {c: {m: {k: comp[c][m][k] for k in ("delta", "ci", "wins", "ties", "seed", "draw", "rotations", "loo", "worst", "worst_delta")} for m in METRICS} for c in CONTRASTS},
        "levels": levels,
        "replay": {"full": "Replay OK moments+metrics stop_this_joint_schedule",
                   "thin": "Replay OK thin stop_this_joint_schedule"},
        "historical_step5_head510_sha256": step5_sha,
        "no_test_access": True, "no_xml": True,
    }
    save_json(OUT / "report61.json", report)

    L = []
    A = L.append
    A("# §6.1 Hotdog 光源、几何与材质短程联合优化")
    A("")
    A("- **基线与范围**：基线 `%s`；修订包 `Hotdog_6_1R`（原包 `Hotdog_6_1` 保持不变）；锁定计划 `plan61.json` SHA256 `%s`（UTC `%s`）；工作目录 `%s`；修订结果目录 `results/hotdog_joint_61R/`。" % (BASE, ph, plan.get("created"), WORK))
    A("- **决定**：**`%s`**。自动标志全部保持 `false`：`full_training_allowed=false`、`test_access_allowed=false`、`xml_allowed=false`、`model_selected=false`、`quality_claim=false`。本轮没有测试图像/掩码、没有 XML 重光照、没有 NeRF 输出监督、没有启动 320 步完整训练、没有按验证结果选择中间 checkpoint。本轮结束后停在 §6.1，不启动 §6.2。" % decision["outcome"])
    A("- **实验定义**：C/F/R 三臂各 3 个种子（5181/5182/5183），每个正式进程更新 192 次 MI（steps 2000–2191）；光源在第 64、112、160 次更新后刷新。C 应用拟合提案；F 固定 HU；R 从第 65 次 MI 更新起使用同种子 C 的终灯（先导/正式均借用同种子 C 终灯的固定控制）；F/R 仍执行同一影子光源求解但丢弃提案。仅更新 24 个远场发射系数 θ（3 通道×8 基函数），`|Bθ|≤0.25`，逐通道 RGB 和保持；近灯方向模型、G 采样、几何初始化与物体优化器不变。拟合用 16 台 FIT 相机（CAL 偶数索引），不使用测试图。")
    A("- **评价**：5 种组合 C/F/R/X/Y（X=固定 F 物体+C 终灯，Y=C 物体+HU 灯），32 台训练阶段留出的 VAL 相机（历史上已用过，非独立测试集），每组合 3 种子×32 相机×2 抽样，共 960 条正式评分；512² box、7×7 腐蚀前景、背景外扩区域。每抽样为四次 64 spp 线性帧求平均（等价 256 spp）后全帧 OptiX 降噪；保留未降噪（raw）对照。bootstrap 20,000 次、以相机为单位，RNG 6101。")
    A("- **校验**：修订包 SHA256SUMS 7/7；原包 SHA256SUMS 6/6（原失败证据保留且未改）；CPU 测试 21/21；历史审计（§5.26 14 份轻量证据、§5.20 适配器、§6.1 schedule）通过；三臂工程先导 `pass_engineering=true`（先导输出记录在 `results/hotdog_joint_61R/jobs/pilot_*.json`）；9 个正式作业全部通过；完整 replay `Replay OK moments+metrics stop_this_joint_schedule` 与轻量 replay `Replay OK thin stop_this_joint_schedule` 均通过；`manifest61.json` 覆盖文件哈希全部重算一致。")
    A("")
    A("## 1　工程修订与原始失败现场")
    A("")
    A("- 原包 `Hotdog_6_1` 的首次 seed-5181 arm-C 先导在更新前失败：`Hotdog_6_1/native61.py` 中的 `Joint.draw(...)` 方法被继承自 `Hotdog_5_19/hook519.py` 的整型实例属性 `self.draw=0` 遮蔽，触发 `TypeError: 'int' object is not callable`。原包、原计划 `results/hotdog_joint_61/plan61.json`（SHA256 `%s`）及原工作目录 `E:/projPaperNew_61` 的失败日志 `pilot_5181_C.log` 均原样保留。" % ORIG_PLAN)
    A("- 修订包 `Hotdog_6_1R` 仅做纯工程接口修复：将 `Joint.draw` 改名为 `Joint.render_batches` 并更新三个调用点；结果路径改为 `results/hotdog_joint_61R`；默认工作目录改为 `E:/projPaperNew_61R`；`Probe.draw` 整型索引及所有科学定义、阈值、种子、相机、采样、步数、光源求解公式均不变。修订差异和原始失败证据位置见 `Hotdog_6_1R/REVISION.md`。修订后重新运行 21 项测试、历史审计并重新锁定计划 `%s`。" % ph)
    A("- 先导结果：seed 5181 的 C/F/R 三臂各 3 步完成，刷新发生在 u=1、2；C 两次刷新均产生非零增益（`max|Bθ|` = 0.1250、0.186202），F 恒 0，R 使用 C 终灯；三臂均 `neural_calls=0`、训练峰值 5142 MiB；先导通过后正式作业全部从各自原始起点重新启动，没有复用先导记录。")
    A("")
    A("## 2　实测执行、光源轨迹与联合更新证据")
    A("")
    A("### 2.1 光源参数变化")
    A("")
    A("- 光源为 24 个远场系数 θ（3 通道×8 个 HU 加权中心化、最大归一化基函数）；应用式为 `e[j,c]=e_HU[j,c]*(1+B[j,c,:]@theta[c,:])`，硬界限 `max|Bθ|≤0.25`，通道和保持。求解器使用对称矩量、`ridge=0.10*max(trace(H)/8,1e-12)+max(0,-λmin(H))`、`ETA=0.5` 与当前系数混合；没有扫描参数。")
    rows = []
    for s in SEEDS:
        c = jobs[(s, "C")]
        r = jobs[(s, "R")]
        f = jobs[(s, "F")]
        evs = c["events"]
        cells = []
        for e in evs:
            t = np.asarray(e["applied"], float)
            cells.append("%s / %s / %.2f" % (stat(abs(t).max(), 5), stat(np.linalg.norm(t), 5), e["seconds"]))
        rt = np.asarray(r["events"][-1]["applied"], float)
        rows.append([s, "C", cells[0], cells[1], cells[2],
                     "%d (%s)" % (len({e["shell"] for e in evs}), "distinct"),
                     "%s / %s" % (stat(abs(rt).max(), 5), stat(np.linalg.norm(rt), 5)),
                     "0 / 0 (HU)"])
    A("表 L1：光源实际应用轨迹（每格为 `max|θ| / ‖θ‖₂ / 求解秒`；u=64/112/160 为刷新时刻）。F 的 θ 恒为 0；R 的终灯等于同种子 C 的三次刷新后的终态，从 u=64 后（第 65 次 MI 更新）起应用。")
    A(md_table(["种子", "臂", "u=64", "u=112", "u=160", "C 不同应用壳", "终灯 max|θ| / ‖θ‖₂", "F 应用"], rows))
    A("")
    A("表 L2：C 臂每次刷新的未缩放/提案参数细节（`‖θ‖₂`、相对上一状态 `Δ‖θ‖₂`、`max|Bθ|`、壳哈希前 12 位与求解秒；`scaled` 为求解器日志中是否触碰 0.25 界限）。")
    rows = []
    for s in SEEDS:
        c = jobs[(s, "C")]
        prev = np.zeros((3, 8))
        for e in c["events"]:
            t = np.asarray(e["applied"], float)
            rows.append([s, e["u"], stat(abs(t).max(), 6), stat(np.linalg.norm(t), 6),
                         stat(np.linalg.norm(t - prev), 6), stat(e["max_gain_delta"], 6),
                         e["shell"][:12], "%.2f" % e["seconds"],
                         ",".join("T" if v["scaled"] else "F" for v in e["solve"])])
            prev = t
    A(md_table(["种子", "u", "max|θ|", "‖θ‖₂", "Δ‖θ‖₂", "max|Bθ|", "shell(12)", "solve s", "scaled(3通道)"], rows))
    A("")
    A("- 轨迹事实：三个种子的 C 均产生 3 个不同刷新后光源，终灯均不同于 HU（`active_by_seed=[true,true,true]`）；F 三次刷新均为 HU；R 的应用壳从 u=64 起恒为同种子 C 的终灯。`max|Bθ|` 的全局最大值为 `%.6f`（低于 0.25 硬上界）；C 各次终灯 `max|θ|` 为 0.153483/0.148314/0.149611（种子 5181/5182/5183）。" % max(z["max_gain_delta"] for z in pj))
    A("")
    A("### 2.2 SDF、反射率与 CUDA 光源前向/方向反向")
    A("")
    A("- **真实联合更新**：C 臂在每次光源刷新后，物体 SDF 与反射率（`rho`）均由原生物体优化器继续产生非零梯度并更新；记录的 8 个检查更新步（1、64、65、112、113、160、161、192）中全部有限且 `update>0`。全 9 个正式作业的 SDF 梯度范数范围 `[%s, %s]`、更新范数范围 `[%s, %s]`；反射率梯度范数范围 `[%s, %s]`、更新范数范围 `[%s, %s]`。表 2b 另列每臂第 192 步的 SDF/反射率梯度与更新。" % (
        stat(vmax["sdf_grad_min"], 5), stat(vmax["sdf_grad_max"], 5), stat(vmax["sdf_upd_min"], 5), stat(vmax["sdf_upd_max"], 5),
        stat(vmax["rho_grad_min"], 5), stat(vmax["rho_grad_max"], 5), stat(vmax["rho_upd_min"], 5), stat(vmax["rho_upd_max"], 5)))
    A("- **CUDA 前向与方向反向验证**：每个作业初始化时在 8192 个方向（球面采样）比较 `q.forward` 与 `_compose_dir` 的 CUDA/Torch 组合器，最大相对误差 `%s`；同一 probe 灯改动的响应相对量 `probe_change=%.8f`，命中 ID/valid/keep 不变；往返恢复原始 HU 后输出逐比特相等。每一步 `step()` 强制检查 `dir_calls` 与 `dir_backward_calls` 单调增加，未出现静默回退；9 个作业的 `dir_backward_calls` 均为 `%s`（`vjp`），`forward_batches` 为 C/F 1483、R 1223。" % (
        ("%.3e" % vmax["compositor_max"]), vmax["probe_change_min"], ",".join(str(x) for x in vmax["vjp"])))
    A("- **基函数与光壳一致性**：所有作业 `basis_sha=%s`，HU shell `%s`；`check()` 逐字节核对 `q.e_s` 与 `q.bf.e[:4551]` 一致。冲刷闭合误差（`closure`）最大 `%.3e`，相对变化（`relative_to_change`）最大 `%.3e`，事件重放误差（`replay`）最大 `%.3e`；所有事件的 `max_gain_delta≤0.25`。" % (
        vmax["basis_sha"][:16], vmax["hu_shell"][:16], vmax["closure_max"], vmax["relative_to_change_max"], vmax["event_replay_max"]))
    A("- **零 NeRF 查询与数据白名单**：全 9 个正式作业 `neural_calls=0`；`trace.setup_calls` 所有模型/场/光源接口调用为 0，`active_field==last_field`，`pipeline_loads=[1999]`，`denied=[]`，`unclassified_loads=[]`；`pdf.sample_pdf_rel=0`（样本分布未变），`min_pdf=%.9f`；`guard.mode=train`、`installed=true`、`blocked=[]`，只读 180 个训练图像的 15 次重复读取；测试图像集合无任何读取。G proposal token 与初始一致。" % vmax["pdf_min_min"])
    A("")
    A("## 3　配对指标、区间与预注册门槛")
    A("")
    A("### 3.1 五种组合绝对指标")
    rows = []
    for k in ("C", "F", "R", "X", "Y"):
        v = levels[k]
        rows.append([k, stat(v["den_psnr"], 6), stat(v["den_mae"], 6), stat(v["raw_psnr"], 6),
                     stat(v["raw_mae"], 6), stat(v["den_bg"], 6), stat(v["raw_bg"], 6),
                     stat(v["den_linear"], 9), stat(v["raw_linear"], 9)])
    A("表 1A：五组合均值（3 种子×32 相机×2 抽样等权；`den` 为 256 spp 后全帧 OptiX，`raw` 为未降噪的四次 64 spp 线性帧平均（等价 256 spp）；`linear` 为线性空间 MSE）。")
    A(md_table(["组合", "den 前景 PSNR", "den 前景 MAE", "raw 前景 PSNR", "raw 前景 MAE",
                "den 背景 PSNR", "raw 背景 PSNR", "den 线性 MSE", "raw 线性 MSE"], rows))
    A("")
    A("### 3.2 八个配对区间、交互与主要差值")
    rows = []
    for k in CONTRASTS + ["interaction"]:
        q = inter if k == "interaction" else comp[k]
        p = q["den_psnr"]
        rows.append([k, qtxt(p, 6), "%d/32" % p["wins"], qtxt(q["den_mae"], 7),
                     qtxt(q["raw_psnr"], 6), qtxt(q["den_bg"], 6)])
    A("表 1B：配对差值为前者减后者，括号内为 95% 相机 bootstrap 区间（20,000 次，RNG 6101）；胜帧为降噪前景 PSNR 前者更好的相机数（对 MAE/linear 差值越小越好）；交互=`C−Y−X+F`。")
    A(md_table(["比较", "Δ den 前景 PSNR [95% CI]", "胜帧", "Δ den 前景 MAE [95% CI]",
                "Δ raw 前景 PSNR [95% CI]", "Δ den 背景 PSNR [95% CI]"], rows))
    A("")
    for phase, label in (("den", "降噪"), ("raw", "未降噪")):
        rows = []
        for k in CONTRASTS + ["interaction"]:
            q = inter if k == "interaction" else comp[k]
            rows.append([k, qtxt(q[phase + "_psnr"], 6), qtxt(q[phase + "_mae"], 7),
                         qtxt(q[phase + "_bg"], 6), qtxt(q[phase + "_mse"], 7),
                         qtxt(q[phase + "_linear"], 9)])
        A("表 1C-%s：全部配对指标（%s；每格为 Δ [95%% CI]，前者减后者；MSE 为 sRGB MSE，linear 为线性 MSE）。" % (label, phase))
        A(md_table(["比较", "Δ PSNR", "Δ MAE", "Δ 背景 PSNR", "Δ sRGB MSE", "Δ 线性 MSE"], rows))
        A("")
    A("### 3.3 主差值稳定性、全对比种子/抽样/旋转组与门槛")
    rows = []
    for k, th in (("C-F", 0.20), ("C-R", 0.10), ("C-X", 0.10)):
        q = comp[k]["den_psnr"]
        rows.append([k, qtxt(q, 6), "+%.2f" % th,
                     " / ".join("%+.4f" % x for x in q["seed"]),
                     " / ".join("%+.4f" % x for x in q["draw"]),
                     " / ".join("%+.4f" % x for x in q["rotations"]),
                     "[%+.4f, %+.4f]" % tuple(q["loo"]),
                     "%d/32" % q["wins"], "%s (%+.4f)" % (q["worst"], q["worst_delta"])])
    A("表 1D：三个主差值的预注册要求与稳定性（降噪前景 PSNR；种子/抽样/旋转组/留一相机范围）。旋转组为 4 组×8 相机。")
    A(md_table(["比较", "Δ [95% CI]", "阈值", "种子 5181/5182/5183", "抽样 1/2", "旋转组 4 组",
                "留一最小/最大", "胜帧", "最差相机 (Δ)"], rows))
    A("")
    rows = []
    for k in CONTRASTS + ["interaction"]:
        q = comp[k]["den_psnr"] if k != "interaction" else inter["den_psnr"]
        rows.append([k, " / ".join("%+.4f" % x for x in q["seed"]),
                     " / ".join("%+.4f" % x for x in q["draw"]),
                     " / ".join("%+.4f" % x for x in q["rotations"]),
                     "[%+.4f, %+.4f]" % tuple(q["loo"]), "%d/32" % q["wins"],
                     "%s (%+.4f)" % (q["worst"], q["worst_delta"])])
    A("表 1E：所有八个配对与交互的降噪前景 PSNR 种子、抽样、旋转组、留一范围（补充全量描述统计）。")
    A(md_table(["比较", "种子 5181/5182/5183", "抽样 1/2", "旋转组 4 组", "留一范围", "胜帧", "最差相机 (Δ)"], rows))
    A("")
    def stab(k):
        q = comp[k]["den_psnr"]
        return (q["ci"][0] > 0 and min(q["seed"] + q["draw"]) > 0 and q["loo"][0] > 0
                and sum(x > 0 for x in q["rotations"]) >= 3 and min(q["rotations"]) >= -0.10)
    gate_rows = []
    gate_rows.append(["C−F 主效应 ≥ +0.20 dB", "阈值 +0.20 dB", qtxt(comp["C-F"]["den_psnr"]), decision["gates"]["main"]])
    gate_rows.append(["C−F 稳定性（CI 下界>0，种子/抽样/留一均>0，≥3/4 组正，最差组≥−0.10）",
                      "全部同时满足", "稳定性=%s" % stab("C-F"), decision["gates"]["main"]])
    gate_rows.append(["C−R 路径效应 ≥ +0.10 dB", "阈值 +0.10 dB", qtxt(comp["C-R"]["den_psnr"]), decision["gates"]["path"]])
    gate_rows.append(["C−R 稳定性", "全部同时满足", "稳定性=%s" % stab("C-R"), decision["gates"]["path"]])
    gate_rows.append(["C−X 同灯物体效应 ≥ +0.10 dB", "阈值 +0.10 dB", qtxt(comp["C-X"]["den_psnr"]), decision["gates"]["object"]])
    gate_rows.append(["C−X 稳定性", "全部同时满足", "稳定性=%s" % stab("C-X"), decision["gates"]["object"]])
    gate_rows.append(["C−F 降噪前景 MAE", "配对差 <0", qtxt(comp["C-F"]["den_mae"], 7), decision["gates"]["mae"]])
    gate_rows.append(["C−F 未降噪前景 sRGB PSNR", "配对差 >0", qtxt(comp["C-F"]["raw_psnr"]), decision["gates"]["raw"]])
    gate_rows.append(["C−F 降噪背景 sRGB PSNR", "配对差 ≥−0.10 dB", qtxt(comp["C-F"]["den_bg"]), decision["gates"]["background"]])
    gate_rows.append(["反馈有效性（所有种子 C≥2 个不同刷新后光源且终灯≠HU）", "全部种子满足",
                      "active_by_seed=%s; C 终灯均≠HU" % scores["active_by_seed"], decision["gates"]["active"]])
    A("表 1F：预注册七项条件（`gates` 中 main/path/object/mae/raw/background/active 的逐项复核）。")
    A(md_table(["条件", "要求", "实测/统计", "结果"], [[a, b, c, "PASS" if d else "FAIL"] for a, b, c, d in gate_rows]))
    A("")
    A("- **决定解释**：七项中 `object`、`background`、`active` 通过；`main`、`path`、`mae`、`raw` 失败。按预注册规则输出 `%s`；即使 `C−X` 通过，C 相对 F 的降噪前景总效应仍为负且未达到 +0.20 dB 实用门槛，C 相对 R 也未通过，因此不能提出独立完整训练协议。" % decision["outcome"])
    A("")
    A("## 4　代价、显存、前缀漂移与零查询证据")
    A("")
    # per-arm aggregate
    def arm_vals(a):
        return [z for z in pj if z["arm"] == a]
    rows = []
    for a in ARMS:
        zs = arm_vals(a)
        et = [z["events"] for z in zs]
        evtxt = "; ".join("u%d: %.2f [%.2f,%.2f]" % (u, float(np.mean([x[i]["seconds"] for x in et])),
                        min(x[i]["seconds"] for x in et), max(x[i]["seconds"] for x in et)) for i, u in enumerate((64, 112, 160)))
        rows.append([a, "192×3", "%s–%s" % (stat(min(z["max_gain_delta"] for z in zs), 6), stat(max(z["max_gain_delta"] for z in zs), 6)),
                     evtxt,
                     "SDF %s–%s / %s–%s; rho %s–%s / %s–%s" % (
                         stat(min(z["sdf_step192"]["gradient"] for z in zs), 4), stat(max(z["sdf_step192"]["gradient"] for z in zs), 4),
                         stat(min(z["sdf_step192"]["update"] for z in zs), 4), stat(max(z["sdf_step192"]["update"] for z in zs), 4),
                         stat(min(z["rho_step192"]["gradient"] for z in zs), 4), stat(max(z["rho_step192"]["gradient"] for z in zs), 4),
                         stat(min(z["rho_step192"]["update"] for z in zs), 4), stat(max(z["rho_step192"]["update"] for z in zs), 4)),
                     "0 前缀漂移" if a == "C" else "%s–%s" % (stat(min(scores["prefix_relative_l1"][str(s)][a] for s in SEEDS), 6),
                                                             stat(max(scores["prefix_relative_l1"][str(s)][a] for s in SEEDS), 6)),
                     "0 次/作业；setup=0; vjp=41088",
                     "%d（3/3 作业）" % int(zs[0]["peak_mib"]),
                     range_txt([z["mi_wall_s"] for z in zs], 1),
                     range_txt([z["wall_s"] for z in zs], 1),
                     range_txt([z["wall_minus_light_s"] for z in zs], 1) if a in ("F", "R") else "（C 为应用臂，不适用）"])
    A("表 2：每臂训练成本与验证证据（三臂各 3 个种子；光照求解时间为三次刷新 u=64/112/160 的均值与最小–最大；SDF/rho 列为第 192 步 `梯度 / 更新` 范围，所有 8 个记录步的完整范围见正文；`training_s` 为 `mi_wall`，已含光源求解等待，不再重复相加 `light_s`）。")
    A(md_table(["臂", "实际 MI 步", "max|Bθ| 范围", "每次光源求解秒（均值[范围]）",
                "第192步 SDF / rho 梯度 / 更新", "前缀相对 L1 漂移", "零 NeRF 查询证据",
                "峰值显存 MiB", "training_s", "进程总 wall_s", "F/R 剔除影子求解 wall 估算"], rows))
    A("")
    rows = []
    for z in pj:
        rows.append([z["seed"], z["arm"], "%.2f" % z["wall_s"], "%.2f" % z["mi_wall_s"],
                     "%.2f" % z["eval_setup_s"], " / ".join("%.2f" % x for x in z["light_s"]),
                     "%.2f" % z["light_sum_s"], "%.2f" % z["wall_minus_light_s"], "%.2f" % z["mi_minus_light_s"],
                     stat(z["max_gain_delta"], 6), stat(z["sdf_step192"]["gradient"], 4) + " / " + stat(z["sdf_step192"]["update"], 4),
                     stat(z["rho_step192"]["gradient"], 4) + " / " + stat(z["rho_step192"]["update"], 4),
                     "%.6f" % scores["prefix_relative_l1"][str(z["seed"])][z["arm"]] if z["arm"] in ("F", "R") else "0（基准）",
                     z["peak_mib"]])
    A("表 2b：逐进程精确计时与第 192 步物体梯度/更新（`eval_setup_s=wall−mi_wall`，含进程启动与奖励评估等非 MI 训练段；`light_s` 为 u=64/112/160 三次光源求解实际墙钟；`wall−light_s` 与 `mi−light_s` 是对 F/R 影子求解的算术剔除估算，不代表已经实现任何加速）。")
    A(md_table(["种子", "臂", "wall_s", "training_s(mi)", "eval+setup_s", "三次 light_s",
                "light_sum_s", "wall−light_s", "mi−light_s", "max|Bθ|", "SDF grad/upd", "rho grad/upd",
                "前缀漂移", "峰值 MiB"], rows))
    A("")
    A("- **耗时口径**：9 个正式进程总 wall = **%.3f s = %.4f h**（均值 **%.2f s = %.2f min**）。其中 `training_s`（`mi_wall`，含光源求解）合计 %.2f s；`light_s` 合计 %.2f s；`eval+setup` 合计 %.2f s。官方 `cost61.json` 的 `sum_s=%.2f` 包含 9 个正式进程和 3 个先导进程 wall（先导合计 %.2f s），不要把它误当成 9 个正式进程之和。C、F、R 的 `training_s` 均值分别为 %.2f、%.2f、%.2f s，差异不是按光源臂单独加速的因果估计。" % (
        formal_wall, formal_wall / 3600.0, formal_wall / 9.0, formal_wall / 540.0,
        formal_training, formal_light, formal_wall - formal_training, cost["sum_s"], pilot_wall,
        np.mean([z["mi_wall_s"] for z in arm_vals("C")]), np.mean([z["mi_wall_s"] for z in arm_vals("F")]),
        np.mean([z["mi_wall_s"] for z in arm_vals("R")])))
    A("- **影子求解估算**：F 与 R 每次刷新仍完整执行同一 16 相机光源响应、矩量与求解，再丢弃提案；F 的 `light_s` 范围 %.2f–%.2f s，R 的范围 %.2f–%.2f s。仅做算术剔除而不实现代码捷径时，F 的 `wall−light_s` = %s s、R = %s s；`mi−light_s` F = %s s、R = %s s。C 为应用臂，`wall−light_s` = %s s，但该列没有部署意义。R 的总 wall 比 F/C 低还因为 R 只评测单一 R 模式（`eval+setup` 约 164–166 s），而 C/F 各评测两个模式（约 302–312 s）；因此既不能把墙钟差归因于影子求解，也不能外推为完整流程加速比或新的等时预算结论。" % (
        min(sum(z["light_s"]) for z in arm_vals("F")), max(sum(z["light_s"]) for z in arm_vals("F")),
        min(sum(z["light_s"]) for z in arm_vals("R")), max(sum(z["light_s"]) for z in arm_vals("R")),
        range_txt([z["wall_minus_light_s"] for z in arm_vals("F")], 1), range_txt([z["wall_minus_light_s"] for z in arm_vals("R")], 1),
        range_txt([z["mi_minus_light_s"] for z in arm_vals("F")], 1), range_txt([z["mi_minus_light_s"] for z in arm_vals("R")], 1),
        range_txt([z["wall_minus_light_s"] for z in arm_vals("C")], 1)))
    A("- **峰值显存口径**：`peak_mib` 来自 `steps.jsonl` 的 `nvidia-smi --query-gpu=memory.used` 0.5 s 周期嵌套采样，记录的是截至最后一个训练步（step 2191）的累计设备已用显存峰值；9 个正式作业均为 5580 MiB（约 5.45 GiB；含进程/驱动上下文，不是纯 PyTorch 分配统计）。`evaluate()` 在最后一个 step 记录之后执行，故该值**不包含评估阶段**；评估阶段峰值未单独写入作业记录，不能声称评估峰值等于或低于此值。" % ())
    A("- **前缀漂移与臂间分歧**：在第一次光源更新（u=64）之前，三臂共享同一 64 步 HU 前缀；记录 `train_view_loss` 相对 C 的 L1 比值（前缀漂移）为：F = 5181 `0.000373`、5182 `0.000497`、5183 `0.000253`；R = `0.000380`、`0.000395`、`0.000241`（C 为基准 0）。这表明显著分歧只在 u=64 换灯后才出现；前缀内的微小差异可能来自独立进程的非确定数值实现，不能作为机制或换灯效应解释。")
    A("- **额外资源**：无新增模型权重保存（最终只写 `terminal.json`、`basis.npy` 和轻量指标/指纹）；每作业 `basis.npy` 约几十 KB；工作目录存放完整训练日志与评测临时文件（不提交到仓库）。本轮没有在 GPU 上并发启动多个作业；同机按序执行降低了显存竞争。")
    A("")
    A("## 5　实测、统计诊断与机制假设的区分")
    A("")
    A("- **实测事实**：修订包的先导和 9 个正式作业均完成 192 步 MI；C 臂每个种子 3 次刷新都产生不同且非零的远场光源壳，终灯不同于 HU；SDF 与反射率在每个记录检查步均有非零更新；CUDA 与 Torch 方向组合器误差 %s、probe 响应 %.6f、方向反向调用 41088/作业；所有作业 `neural_calls=0`、`setup_calls` 为 0，只读 180 个训练图像，没有测试读取；9 个正式进程 wall 合计 %.2f s（%.2f h），峰值 5580 MiB（训练段口径，不含评估）。" % (
        ("%.3e" % vmax["compositor_max"]), vmax["probe_change_min"], formal_wall, formal_wall / 3600))
    A("- **统计诊断**：证据是 32 台历史使用过的训练阶段留出相机、2 抽样、3 固定训练种子的条件配对均值与相机 bootstrap 区间；共 960 条正式评分。C−F 降噪前景 PSNR `%s`，C−R `%s`，C−X `%s`，Y−F `%s`，交互 `%s`；C−X 达到预注册 +0.10 dB 门槛且稳定性全满足，但 C−F、C−R 不满足。MAE、raw PSNR 和 main/path 门槛按预注册未通过。区间条件于当前相机/种子，不是独立测试集推断，也没有多重比较校正后的新结论；决定只看锁定计划中的门槛。" % (
        qtxt(comp["C-F"]["den_psnr"]), qtxt(comp["C-R"]["den_psnr"]), qtxt(comp["C-X"]["den_psnr"]),
        qtxt(comp["Y-F"]["den_psnr"]), qtxt(inter["den_psnr"])))
    A("- **机制假设（未证实）**：C−X 为正、Y−F 为负、交互为正，*可*被解释为物体适配了被改动的光源（物体更新与 C 终灯共适应，脱离该灯则恶化），但这只是与分解一致的解释，不是由本轮单独识别出的因果机制；R 在同一终灯下高于 C，*可*被解释为从第 65 步起稳定曝光优于 u=64/112/160 的持续光源变动，但 R 借用了 C 的未来终灯，是控制臂而非可部署的在线方案。光源、SDF、反射率的联合更新在工程上确实发生，但预注册证据不支持“该联合机制提升实用重建质量”或“可迁移到原 HU 灯”。")
    A("")
    A("## 6　RUN_6_1 七问的逐项回答")
    A("")
    A("1. **C、F、R 是否按计划更新，换灯前是否明显分歧？** 是。C、F、R 每个种子均完成 192 步；C 在第 64/112/160 更新后应用 3 个不同非零光源，F 始终 HU，R 从第 65 步起固定同种子 C 终灯；三臂换灯前 64 步前缀相对 L1 差异仅 `%s–%s`，分歧在 u=64 之后出现。" % (
        "0.000241", "0.000497"))
    A("2. **新光源是否真正进入 CUDA 前向与方向反向，SDF/反射率是否实际更新？** 是。8192 方向 CUDA/Torch 组合器相对误差 `%s`，probe 响应 `%.6f`，方向反向调用每作业 41088 次；光源每次刷新均写入 shell 并保持通道和/界限；SDF 与反射率记录步的梯度/更新全部非零有限（SDF 梯度 %s–%s、rho 梯度 %s–%s）。" % (
        ("%.3e" % vmax["compositor_max"]), vmax["probe_change_min"], stat(vmax["sdf_grad_min"], 4), stat(vmax["sdf_grad_max"], 4), stat(vmax["rho_grad_min"], 4), stat(vmax["rho_grad_max"], 4)))
    A("3. **C−F 是否有实用收益，未降噪与降噪方向是否一致？** 否。C−F 降噪前景 PSNR `%s`（阈值 ≥+0.20 dB，CI 跨 0），未降噪 `%s`（同样负，CI 跨 0），降噪 MAE `%s`（变差，差 >0）；两者方向一致为负，且前景 MAE/raw 门槛失败。" % (
        qtxt(comp["C-F"]["den_psnr"]), qtxt(comp["C-F"]["raw_psnr"]), qtxt(comp["C-F"]["den_mae"], 7)))
    A("4. **C−X 与 Y−F 是否显示物体本身的差异，能否迁移回原灯？** C−X 降噪前景 PSNR `%s`，通过预注册 ≥+0.10 dB 及全部稳定性条件（种子/抽样/留一均正，4/4 旋转组正，最差组 %s，胜 22/32）；但 Y−F = `%s`（CI 全负，8/32 胜），即 C 的物体在原始 HU 灯下比 F 物体更差（C−Y = `%s`）。因此物体差异确实存在且依赖于新灯，不能迁移回原灯，不能当作一般物体重建改善。" % (
        qtxt(comp["C-X"]["den_psnr"]), "%+.4f" % min(comp["C-X"]["den_psnr"]["rotations"]),
        qtxt(comp["Y-F"]["den_psnr"]), qtxt(comp["C-Y"]["den_psnr"])))
    A("5. **C−R 是否支持反复反馈，还是一次换成相同终灯已足够？** 不支持反复反馈。C−R = `%s`（CI 全负，7/32 胜），固定同终灯的 R−F = `%s`（CI 下界 %+.4f，18/32 胜），R 的前景 PSNR 29.559 高于 C 的 29.279；也就是说，在这批终灯端点下，从第 65 步起固定到终灯的 R 优于继续动态变化的 C。注意 R 使用同种子 C 的未来终灯，是机制控制而非可部署的提前知道终灯方案；R 相对 F 的 +0.171 dB 也仍低于 +0.20 的 C−F 实用阈值。" % (
        qtxt(comp["C-R"]["den_psnr"]), qtxt(comp["R-F"]["den_psnr"]), comp["R-F"]["den_psnr"]["ci"][0]))
    A("6. **实际代价、未通过项、工程修订和适用范围如何？** 9 个正式进程 wall 合计 %.2f s（%.3f h，均值 %.1f s）；`training_s`（含光源求解）合计 %.2f s；`light_s` 合计 %.2f s；`eval+setup` 合计 %.2f s。官方 `cost61.sum_s=%.2f` 含 3 个先导（%.2f s）。峰值显存 5580 MiB 来自训练步累计 `nvidia-smi` 采样，不含评估阶段。F/R 仍需执行影子求解，`wall−light_s` 仅作算术估算（F %s s、R %s s），未实现和测试真实捷径，不能据此推导全流程加速。失败门槛：C−F 主效应、C−R 路径、C−F MAE、C−F raw PSNR；通过：C−X 物体、C−F 背景、反馈有效性。工程修订仅为 `Joint.draw` 名称冲突的接口修复，原失败证据保留；适用范围仅限 Hotdog、当前 32 台历史留出训练相机、192 步、固定光照基/求解器/预算，不能外推到完整 320 步、测试图像、XML 重光照、其他场景或独立测试。" % (
        formal_wall, formal_wall / 3600, formal_wall / 9, formal_training, formal_light,
        formal_wall - formal_training, cost["sum_s"], pilot_wall,
        range_txt([z["wall_minus_light_s"] for z in arm_vals("F")], 1),
        range_txt([z["wall_minus_light_s"] for z in arm_vals("R")], 1)))
    A("7. **预注册判定是否支持另拟完整协议？** 不支持。决定为 `stop_this_joint_schedule`，所有自动标志保持 `false`（`full_training_allowed=false`、`test_access_allowed=false`、`xml_allowed=false`、`model_selected=false`、`quality_claim=false`）；不启动完整训练、不访问测试/XML，也不自行进入 §6.2。")
    A("")
    A("## 7　归档、哈希与复跑")
    A("")
    A("- 结果目录 `results/hotdog_joint_61R/`：`plan61.json`、`pilot61.json`、12 份 `jobs/*.json`（3 份先导+9 份正式）、`scores61.json`、`tables61.md`、`cost61.json`、`manifest61.json`、`SUMMARY.md`、`versions61.json`、`report61.json`、`report_manifest61.json`。`manifest61.json` 的文件哈希全部校验通过；完整/轻量 replay 均通过，未重渲染或从原始像素重算。")
    A("- 原失败尝试保留：`Hotdog_6_1/`、`results/hotdog_joint_61/plan61.json`（SHA256 `%s`）、`E:/projPaperNew_61/pilot_5181_C.log`；修订包 `Hotdog_6_1R/`（SHA256SUMS 7/7）。`docs/RESULTS.md` 末尾追加 §6.1；历史记录与 `step5/Head 5.10 本地实验指令与复算脚本.md`（SHA256 `%s`）未改。脚本与轻量证据备份根 `E:/projPaperNew_61R/backup/R/`。" % (ORIG_PLAN, step5_sha))
    A("- **版本**：%s；Python %s；torch %s / CUDA %s；NumPy %s；SciPy %s；Dr.Jit %s；Mitsuba %s；GPU %s。" % (
        versions.get("platform"), versions.get("python"), versions.get("torch"), versions.get("cuda"),
        versions.get("numpy"), versions.get("scipy"), versions.get("drjit"), versions.get("mitsuba"), versions.get("gpu")))
    A("\n## 复跑命令\n")
    A("```bash\ncd D:/projPaperNew\n# 修订包与原始失败证据\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_1R/test61.py\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_1R/run61.py audit --repo .\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_1R/run61.py plan --repo . --work E:/projPaperNew_61R\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_1R/run61.py pilot --repo . --work E:/projPaperNew_61R\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_1R/run61.py run --repo . --work E:/projPaperNew_61R\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_1R/run61.py replay --repo . --work E:/projPaperNew_61R\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe Hotdog_6_1R/run61.py replay --repo . --work E:/projPaperNew_61R --thin\nPYTHONPATH= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 D:/anaconda/envs/nerfemitter/python.exe experiments/hotdog_report61.py\n```\n")

    section = "\n".join(L) + "\n"
    write_lf(OUT / "SUMMARY.md", section)
    docs_path = REPO / "docs" / "RESULTS.md"
    docs_before = docs_path.read_text(encoding="utf-8")
    if docs_before.rstrip("\n") != docs_before.rstrip("\n"):
        pass
    docs_after = docs_before.rstrip("\n") + "\n\n" + section
    write_lf(docs_path, docs_after)
    if not docs_path.read_text(encoding="utf-8").startswith(docs_before.rstrip("\n")):
        raise AssertionError("docs prefix changed")

    backup_root = WORK / "backup" / "R"
    backup_root.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "report_manifest61.json"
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
    for src_root, sub in ((PKG, "code/Hotdog_6_1R"), (ORIG_PKG, "code/Hotdog_6_1")):
        for p in sorted(src_root.iterdir()):
            if p.is_file() and p.suffix in (".py", ".md", ".txt", ".json"):
                rel = sub + "/" + p.name
                dst = backup_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(p), str(dst))
                h = sha(p)
                if sha(dst) != h:
                    raise AssertionError(("code backup", rel))
                code_files[rel] = {"sha256": h, "bytes": p.stat().st_size}
    script_backup = backup_root / "code" / "experiments" / Path(__file__).name
    script_backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(Path(__file__).resolve()), str(script_backup))
    if sha(script_backup) != sha(Path(__file__).resolve()):
        raise AssertionError("script backup")
    code_files["code/experiments/" + Path(__file__).name] = {"sha256": sha(script_backup), "bytes": script_backup.stat().st_size}
    # preserve original failure evidence backup
    orig_backup = backup_root / "original_failed_attempt"
    orig_backup.mkdir(parents=True, exist_ok=True)
    for src in (ORIG_OUT / "plan61.json", fail_log, ORIG_WORK / "pilot_driver.log"):
        if src.exists():
            dst = orig_backup / src.name
            shutil.copy2(str(src), str(dst))
            if sha(dst) != sha(src):
                raise AssertionError("orig backup")
    docs_backup = backup_root / "docs" / "RESULTS.md"
    docs_backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(docs_path), str(docs_backup))
    if sha(docs_backup) != sha(docs_path):
        raise AssertionError("docs backup")
    manifest_obj = {
        "stage": "6.1", "utc": utcnow(), "base": BASE,
        "package": "Hotdog_6_1R", "original_package": "Hotdog_6_1",
        "plan_sha256": ph,
        "package_checks": {k: v["expected"] for k, v in pkg_checks.items()},
        "original_package_checks": {k: v["expected"] for k, v in orig_pkg_checks.items()},
        "decision": decision,
        "formal_wall_s": formal_wall, "formal_training_s": formal_training,
        "formal_light_s": formal_light, "pilot_wall_s": pilot_wall,
        "official_cost61_sum_s": cost["sum_s"],
        "manifest61_sha256": sha(OUT / "manifest61.json"),
        "scores61_sha256": sha(OUT / "scores61.json"),
        "tables61_sha256": sha(OUT / "tables61.md"),
        "report61_sha256": sha(OUT / "report61.json"),
        "versions61_sha256": sha(OUT / "versions61.json"),
        "summary_sha256": sha(OUT / "SUMMARY.md"),
        "report_files": report_files,
        "code_files": code_files,
        "backup_root": str(backup_root),
        "original_failed_evidence": {"plan_sha256": ORIG_PLAN, "log_sha256": sha(fail_log)},
        "historical_step5_head510_sha256": step5_sha,
        "docs_RESULTS": {"path": "docs/RESULTS.md", "sha256": sha(docs_path),
                         "prefix_preserved": True, "summary_sha256": sha(OUT / "SUMMARY.md")},
    }
    save_json(manifest_path, manifest_obj)
    dst = backup_root / "results" / "report_manifest61.json"
    shutil.copy2(str(manifest_path), str(dst))
    if sha(dst) != sha(manifest_path):
        raise AssertionError("manifest backup")
    for rel, meta in report_files.items():
        if sha(backup_root / "results" / rel) != meta["sha256"]:
            raise AssertionError(("backup verify", rel))
    print(json.dumps({"ok": True, "summary": str(OUT / "SUMMARY.md"),
                      "report_manifest": str(manifest_path),
                      "report_manifest_sha256": sha(manifest_path),
                      "docs_sha256": sha(docs_path),
                      "report_files": len(report_files), "code_files": len(code_files),
                      "decision": decision, "formal_wall_s": formal_wall,
                      "formal_training_s": formal_training, "formal_light_s": formal_light,
                      "backup_root": str(backup_root)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
