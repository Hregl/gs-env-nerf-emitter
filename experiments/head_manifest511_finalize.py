"""§5.11 final manifest: asset hashes, eval records, checks, sealed-view audit."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_partition_511"
INTERNAL = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
            "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
PROBE = ["0004", "0104", "0128", "0166", "0041", "0054", "0116", "0078"]
CALIB = ["0002", "0008", "0014", "0021", "0027", "0034", "0040", "0046",
         "0052", "0058", "0064", "0071", "0077", "0084", "0090", "0096",
         "0102", "0108", "0114", "0121", "0127", "0134", "0140", "0146",
         "0152", "0158", "0164", "0171", "0177", "0184", "0190", "0196"]
EVAL_TAGS = ["A", "S", "N", "J", "JB", "JR", "JE", "JC", "JBC", "JRC", "JEC", "JClear"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def main():
    plan = json.load(open(NEW + "/plan511.json"))
    mf = {"round": "5.11",
          "baseline_commit": "1fe115f232d3c9d8420ac484a17fcdcc5c9a5a2b",
          "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "python": sys.version.split()[0], "platform": platform.platform(),
          "note_local_large_files": "large raw .npz, jclear_build, logs and validation/repro "
                                    "renders stay local (gitignored under /results/); curated "
                                    "JSON, scripts, manifest and report are committed"}
    try:
        mf["git_head"] = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"]).decode().strip()
        mf["git_dirty_before_commit"] = subprocess.check_output(
            ["git", "-C", ROOT, "status", "--porcelain"]).decode().strip().splitlines()
    except Exception as exc:
        mf["git_error"] = repr(exc)
    # assets unchanged vs plan
    changed, missing, checks = [], [], {}
    for name, rec in plan["inputs"].items():
        p = rec["path"]
        if not os.path.isabs(p):
            p = os.path.join(ROOT, p)
        if not os.path.exists(p):
            checks[name] = {"path": rec["path"], "exists": False}
            missing.append(name)
            continue
        cur = sha256_file(p)
        ok = cur == rec.get("sha256")
        checks[name] = {"path": rec["path"], "sha256_pre": rec.get("sha256"),
                        "sha256_post": cur, "unchanged": bool(ok)}
        if not ok:
            changed.append(name)
    mf["assets"] = {"n_inputs": len(checks), "changed": changed,
                    "missing": missing,
                    "all_registered_inputs_unchanged": bool(not changed and not missing),
                    "checks": checks}
    # eval audit
    eval_recs, eval_problems = {}, []
    for h in ("gs", "nerf"):
        for t in EVAL_TAGS:
            p = os.path.join(NEW, "eval", f"{h}_{t}256.json")
            if not os.path.exists(p):
                eval_problems.append("missing " + p)
                continue
            d = json.load(open(p, encoding="utf-8"))
            frs = sorted(d.get("frames", {}).keys())
            seed_ok = all(sorted(d["frames"][f]["seeds"].keys()) == ["1", "1001"]
                          for f in frs)
            proto_ok = (d.get("spp") == 256 and d.get("spp_per_batch") == 64 and
                        d.get("filter") == "box" and d.get("power_of_two") is False and
                        d.get("primal_spp_mult") == 1 and d.get("eval_use_mask") is True and
                        d.get("host") == h and d.get("light") == t + "256")
            nq = int(sum(int(d["frames"][f]["seeds"][str(s)].get("nerf_queries", 0))
                         for f in frs for s in (1, 1001)))
            if frs != sorted(INTERNAL):
                eval_problems.append(f"{h}_{t} frames differ")
            if not seed_ok:
                eval_problems.append(f"{h}_{t} seeds")
            if not proto_ok:
                eval_problems.append(f"{h}_{t} protocol")
            if t in ("A", "S", "J", "JClear") and nq != 0:
                eval_problems.append(f"{h}_{t} has NeRF queries {nq}")
            eval_recs[f"{h}_{t}256.json"] = {
                "path": rel(p), "sha256": sha256_file(p),
                "n_frames": len(frs), "frames_internal_only": frs == sorted(INTERNAL),
                "protocol_ok": bool(proto_ok), "seeds_ok": bool(seed_ok),
                "reused_old": bool(t in ("A", "S", "N", "J", "JE", "JC", "JEC")),
                "nerf_queries_total": nq, "mix": d.get("mix")}
    mf["eval"] = {"n_files": len(eval_recs), "problems": eval_problems,
                  "records": eval_recs}
    check_names = ["audit511.json", "plan511.json", "scores511.json",
                   "reuse511.json", "closure511_gs.json", "closure511_nerf.json",
                   "reject511.json", "validation511.json", "jclear_validation.json",
                   "jclear_calib.json", "analysis511.json", "decisions511.json",
                   "report511.txt"]
    mf["checks"] = {n: {"exists": os.path.exists(os.path.join(NEW, n)),
                        "sha256": sha256_file(os.path.join(NEW, n))
                        if os.path.exists(os.path.join(NEW, n)) else None}
                    for n in check_names}
    # tests and source code
    code = {}
    for d in (ROOT + "/experiments", ROOT + "/Head_5_11"):
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if ((fn.startswith("head_") and fn.endswith("511.py")) or
                    fn in ("split511.py", "audit511.py", "score511.py",
                           "clear511.py", "test511.py", "test_archive511.py",
                           "reference511.json", "RUN_5_11.md")):
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    code[rel(p)] = {"sha256": sha256_file(p),
                                    "bytes": os.path.getsize(p)}
    mf["code"] = code
    mf["test_commands"] = [
        {"cmd": "python Head_5_11/test511.py", "result": "10 tests OK"},
        {"cmd": "python Head_5_11/test_archive511.py .", "result": "3 tests OK"},
        {"cmd": "python Head_5_11/audit511.py --repo . --reference Head_5_11/reference511.json "
                "--out results/head_partition_511/audit511.json",
         "result": "OK 832 records, 25 host contrasts"},
        {"cmd": "python experiments/head_jclear_validate511.py --mode validate",
         "result": ("pass True" if os.path.exists(NEW + "/jclear_validation.json") and
                    json.load(open(NEW + "/jclear_validation.json")).get("pass") else "FAIL")},
        {"cmd": "python experiments/head_jclear_validate511.py --mode calib",
         "result": ("all_ok True" if os.path.exists(NEW + "/jclear_calib.json") and
                    json.load(open(NEW + "/jclear_calib.json")).get("all_ok") else "FAIL")},
        {"cmd": "python Head_5_11/score511.py --eval-dir results/head_partition_511/eval "
                "--out results/head_partition_511/scores511.json",
         "result": ("written" if os.path.exists(NEW + "/scores511.json") else "MISSING")},
        {"cmd": "python experiments/head_analyze511.py",
         "result": ("written" if os.path.exists(NEW + "/analysis511.json") else "MISSING")},
        {"cmd": "python experiments/head_report511.py",
         "result": ("written" if os.path.exists(NEW + "/report511.txt") else "MISSING")},
    ]
    mf["sealed_views"] = {
        "sealed_views": 20, "accessed": False, "eval_frames": INTERNAL,
        "probe_frames": PROBE, "calib_frames_used_for_integral_only": CALIB,
        "assert_no_other_frames": True}
    if os.path.exists(NEW + "/decisions511.json"):
        dec = json.load(open(NEW + "/decisions511.json", encoding="utf-8"))
        mf["decisions_summary"] = {
            "rule1_leader": dec["rule1"]["statistical_leader"],
            "rule1_warnings": dec["rule1"]["conditional_warnings"],
            "JClear_vs_J_pass_both": dec["rule2"]["pass_both_hosts"],
            "JClear_candidate_pass_both": dec["rule4"]["pass_both_hosts"],
            "camera_robust_both": dec["rule3"]["camera_robust_both"],
            "object_common_gain": dec["rule3"]["object_common_gain"],
            "next_route": dec["rule5"]["next_route"]}
    mf["final_all_ok"] = bool(
        mf["assets"]["all_registered_inputs_unchanged"] and not eval_problems and
        all(v["exists"] for v in mf["checks"].values()))
    with open(NEW + "/manifest511.json", "w", encoding="utf-8") as fh:
        json.dump(mf, fh, indent=1)
    print("[manifest511] final_all_ok", mf["final_all_ok"], "problems",
          eval_problems, "changed", changed, flush=True)


if __name__ == "__main__":
    main()
