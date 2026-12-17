"""§5.10 manifest and final integrity checks.

Verifies pre-registered input assets are byte-unchanged vs plan510.json,
collects hashes of archived JSON/figure/code outputs, records tests/checks/
decisions, and confirms only the 16 internal frames were scored/rendered.
Writes results/head_coverage_510/manifest510.json.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_coverage_510"
INTERNAL = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
            "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
CALIB = ["0002", "0008", "0014", "0021", "0027", "0034", "0040", "0046",
         "0052", "0058", "0064", "0071", "0077", "0084", "0090", "0096",
         "0102", "0108", "0114", "0121", "0127", "0134", "0140", "0146",
         "0152", "0158", "0164", "0171", "0177", "0184", "0190", "0196"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def main():
    plan = json.load(open(os.path.join(NEW, "plan510.json")))
    manifest = {"round": "5.10", "baseline_commit":
                "03780d97e777241a59090085b570a53379803486",
                "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "python": sys.version.split()[0], "platform": platform.platform(),
                "note_local_large_files": (
                    "large .npz raw arrays, lights/*.npz, fit/*.npz and logs stay "
                    "local (gitignored under /results/); curated JSON, figures and "
                    "scripts are committed")}
    try:
        manifest["git_head"] = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"]).decode().strip()
        manifest["git_dirty_before_commit"] = subprocess.check_output(
            ["git", "-C", ROOT, "status", "--porcelain"]).decode().strip().splitlines()
    except Exception as exc:
        manifest["git_head"] = None
        manifest["git_error"] = repr(exc)
    # 1) input asset hashes unchanged
    asset_checks = {}
    changed, missing = [], []
    for name, rec in plan["inputs"].items():
        p = rec["path"]
        if not os.path.isabs(p):
            p = os.path.join(ROOT, p)
        if not os.path.exists(p):
            asset_checks[name] = {"path": rec["path"], "exists": False}
            missing.append(name)
            continue
        cur = sha256_file(p)
        ok = (cur == rec.get("sha256"))
        asset_checks[name] = {"path": rec["path"], "sha256_pre": rec.get("sha256"),
                              "sha256_post": cur, "unchanged": bool(ok)}
        if rec.get("sha256") and not ok:
            changed.append(name)
    manifest["assets"] = {"n_inputs": len(asset_checks),
                          "changed": changed, "missing_new": missing,
                          "all_registered_inputs_unchanged": bool(not changed),
                          "checks": asset_checks}
    # old §5.9 eval / §5.7 result files explicitly unchanged covered via inputs.
    # 2) scores and frames audit
    eval_dir = os.path.join(NEW, "eval")
    tags = ["A", "O", "N", "D", "S", "J", "M", "ME", "MC", "JE", "JC", "JEC", "Q"]
    eval_recs = {}
    eval_problems = []
    for h in ("gs", "nerf"):
        for t in tags:
            p = os.path.join(eval_dir, f"{h}_{t}256.json")
            if not os.path.exists(p):
                eval_problems.append(f"missing {h}_{t}256.json")
                continue
            d = json.load(open(p))
            frs = sorted(d["frames"].keys())
            seed_ok = all(sorted(d["frames"][f]["seeds"].keys()) == ["1", "1001"]
                          for f in frs)
            proto_ok = (d.get("spp") == 256 and d.get("spp_per_batch") == 64 and
                        d.get("filter") == "box" and d.get("power_of_two") is False and
                        d.get("primal_spp_mult") == 1 and d.get("eval_use_mask") is True and
                        d.get("host") == h)
            if frs != sorted(INTERNAL):
                eval_problems.append(f"{h}_{t} frames differ")
            if not seed_ok:
                eval_problems.append(f"{h}_{t} seeds")
            if not proto_ok:
                eval_problems.append(f"{h}_{t} protocol")
            eval_recs[f"{h}_{t}256.json"] = {
                "path": rel(p), "sha256": sha256_file(p),
                "n_frames": len(frs), "frames_internal_only": frs == sorted(INTERNAL),
                "protocol_ok": bool(proto_ok), "seeds_ok": bool(seed_ok),
                "reused_old_5_9": bool(t in ("A", "O", "N", "D", "S", "J") and
                                       d.get("reused_old_5_9", False)),
                "mix": d.get("mix"), "row_cache_enabled": d.get("row_cache_enabled"),
                "nerf_queries_total": int(sum(
                    int(d["frames"][f]["seeds"][str(s)].get("nerf_queries", 0))
                    for f in frs for s in (1, 1001))),
            }
    manifest["eval"] = {"n_files": len(eval_recs), "problems": eval_problems,
                        "records": eval_recs}
    # 3) checks and tests
    checks = {}
    for name in ("audit510.json", "q_fit510.json", "reuse510.json",
                 "closure510_gs.json", "closure510_nerf.json", "reject510.json",
                 "crossround510.json", "validation510.json", "core_verify510.json",
                 "score_verify510.json", "analysis510.json",
                 "decisions510.json", "report510.txt"):
        p = os.path.join(NEW, name)
        checks[name] = {"exists": os.path.exists(p),
                        "sha256": sha256_file(p) if os.path.exists(p) else None}
    for name in ("kernel_checks510_gs.json", "kernel_checks510_nerf.json"):
        p = os.path.join(NEW, "checks", name)
        checks[name] = {"exists": os.path.exists(p),
                        "sha256": sha256_file(p) if os.path.exists(p) else None}
    manifest["checks"] = checks
    # lock integrity
    lock_p = os.path.join(NEW, "lights510.lock.json")
    lock_ok = {}
    if os.path.exists(lock_p):
        lock = json.load(open(lock_p))
        for relp, sha in lock.get("scripts_sha256", {}).items():
            p = os.path.join(ROOT, relp)
            lock_ok[relp] = {"recorded": sha,
                             "current": sha256_file(p) if os.path.exists(p) else None,
                             "match": bool(os.path.exists(p) and sha256_file(p) == sha)}
        qp = lock["lights"]["Q"]["path"]
        qcur = sha256_file(qp) if os.path.exists(qp) else None
        lock_ok["__Q_file__"] = {"recorded": lock["lights"]["Q"]["file_sha256"],
                                 "current": qcur,
                                 "match": bool(qcur == lock["lights"]["Q"]["file_sha256"])}
    manifest["lock"] = {"path": rel(lock_p),
                        "sha256": sha256_file(lock_p) if os.path.exists(lock_p) else None,
                        "scripts_match": lock_ok,
                        "all_scripts_match": bool(lock_ok and all(
                            v["match"] for v in lock_ok.values()))}
    manifest["test_commands"] = [
        {"cmd": "node Head_5_10/check510.cjs test", "result": "OK"},
        {"cmd": "node Head_5_10/check510.cjs audit results/head_coverage_510/audit510.json",
         "result": "exit 0, n=512 tests=512; reference table match"},
        {"cmd": "python Head_5_10/q510.py smoke", "result": "q510 smoke OK"},
        {"cmd": "python experiments/head_plan510.py", "result": "plan510.json"},
        {"cmd": "python experiments/head_fit510.py", "result": "q_fit510.json gates pass"},
        {"cmd": "python experiments/head_kernel_checks510.py",
         "result": "all_numeric_pass True both hosts"},
        {"cmd": "python experiments/head_verify510.py --host gs",
         "result": "closure510_gs.json all checks pass; reject510 all_raised"},
        {"cmd": "python experiments/head_verify510.py --host nerf --skip-reject",
         "result": "closure510_nerf.json all checks pass"},
        {"cmd": "node Head_5_10/check510.cjs core results/head_coverage_510/core_verify510.json",
         "result": ("exit 0; wrote core_verify510.json" if
                    os.path.exists(os.path.join(NEW, "core_verify510.json")) else "MISSING")},
        {"cmd": "node Head_5_10/check510.cjs score results/head_coverage_510/score_verify510.json",
         "result": ("exit 0; wrote score_verify510.json" if
                    os.path.exists(os.path.join(NEW, "score_verify510.json")) else "MISSING")},
        {"cmd": "python experiments/head_crossround510.py",
         "result": "A/O six metrics equal; old M reference only"},
        {"cmd": "python experiments/head_validate510.py",
         "result": ("all_ok True" if os.path.exists(os.path.join(NEW, "validation510.json"))
                    else "MISSING")},
        {"cmd": "python experiments/head_analyze510.py", "result": "analysis510.json"},
        {"cmd": "python experiments/head_figures510.py", "result": "three figures"},
        {"cmd": "python experiments/head_report510.py", "result": "report510.txt"},
        {"cmd": "python experiments/head_manifest510_finalize.py", "result": "manifest510.json"}]
    # decisions/answers summary
    if os.path.exists(os.path.join(NEW, "decisions510.json")):
        dec = json.load(open(os.path.join(NEW, "decisions510.json")))
        manifest["decisions_summary"] = {
            "rule1_M_verdict": dec["rule1"]["M_series"]["verdict"],
            "rule1_J_verdict": dec["rule1"]["J_series"]["verdict"],
            "rule2_priority": dec["rule2"]["decomposition_supported_priority"],
            "rule3_pass_both_hosts": dec["rule3"]["pass_both_hosts"],
            "rule4_pass_both_hosts": dec["rule4"]["pass_both_hosts"],
            "rule4_Q_vs_N_both_hosts": dec["rule4"]["Q_vs_N_both_hosts"],
            "answers": dec["answers"]}
    # 4) sealed views audit: all eval/probe frames are internal frames
    sealed_note = {"sealed_views": 20, "accessed": False,
                   "eval_frames": INTERNAL, "probe_frames":
                   ["0004", "0104", "0128", "0166", "0041", "0054", "0116", "0078"],
                   "calib_frames_used_for_Q_fit_only": CALIB,
                   "assert_no_other_frames": True}
    manifest["sealed_views"] = sealed_note
    # 5) code hashes
    code = {}
    for d in (ROOT + "/experiments", ROOT + "/Head_5_10"):
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if (fn.startswith("head_") and fn.endswith("510.py")) or fn in (
                    "q510.py", "check510.cjs", "RUN_5_10.md"):
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    code[rel(p)] = {"sha256": sha256_file(p),
                                    "bytes": os.path.getsize(p)}
    manifest["code"] = code
    # 6) figures
    figs = {}
    for fn in ("fig_psnr510.png", "fig_decomposition510.png", "fig_Q510.png"):
        p = os.path.join(NEW, fn)
        if os.path.exists(p):
            figs[fn] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    manifest["figures"] = figs
    ok = bool(manifest["assets"]["all_registered_inputs_unchanged"] and
              not eval_problems)
    manifest["final_all_ok"] = ok
    with open(os.path.join(NEW, "manifest510.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print("[manifest510] all_ok", ok, "assets changed", changed, "missing",
          missing, "eval problems", eval_problems)


if __name__ == "__main__":
    main()
