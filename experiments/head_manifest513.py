"""§5.13 manifest and lightweight evidence archive."""
from __future__ import annotations
import hashlib, json, platform, subprocess, sys, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
RES = ROOT / "results/head_paired_513"
BASE = "214b3ce2a4f1e7dd6c355130e86895efaf3091a3"
ARMS = ["N", "A", "J", "SF", "SU", "Nold"]
ARMS_NEW = ["N", "A", "J", "SF", "SU"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(p):
    if not Path(p).exists():
        return None
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    plan = jload(RES / "plan513.json") or {}
    amend = jload(RES / "plan513_amendments.json") or {}
    evalrec = {}
    for arm in ARMS:
        p = RES / "eval" / f"{arm}256.json"
        if p.exists():
            ev = jload(p)
            evalrec[arm] = {
                "json_sha256": sha_file(p), "size": p.stat().st_size,
                "completed": ev.get("completed"),
                "nerf_queries_total": ev.get("nerf_queries_total"),
                "mean": ev.get("mean"),
                "run513": ev.get("run513"),
                "replay_json_sha256": (sha_file(RES / "eval" / f"replay_{arm}.json")
                                       if (RES / "eval" / f"replay_{arm}.json").exists() else None),
            }
    timingrec = {}
    for arm in ARMS:
        p = RES / "timing" / f"{arm}_timing.json"
        if p.exists():
            tm = jload(p)
            timingrec[arm] = {
                "json_sha256": sha_file(p),
                "hot_mean_s": tm.get("stats", {}).get("hot_total_s", {}).get("mean"),
                "peak_mib": tm.get("peak_mib"),
                "nerf_queries_total": tm.get("nerf_queries_total"),
            }
    trainrec = {}
    for arm in ARMS_NEW:
        p = RES / "training_summary513.json"
        ts = (jload(p) or {}).get("arms", {}).get(arm, {})
        trainrec[arm] = {k: ts.get(k) for k in (
            "n_mi_updates", "step_wall_sum_s", "step_wall_sum_h", "gpu_peak_mib",
            "process_elapsed_s", "proposal", "endpoint_sha256", "u0_sha256")}
    def rdf(name):
        return jload(RES / name)
    checks = {
        "plan_present": bool(plan),
        "plan_amendments_assets_match": amend.get("all_plan_assets_match"),
        "u0_verification_all_ok": (rdf("u0_verification.json") or {}).get("all_checks_ok"),
        "vjp_validation_all_pass": (rdf("validation_vjp513.json") or {}).get("all_pass"),
        "first_step_summary_present": bool(rdf("first_step_validation_summary.json")),
        "resume_validation_present": bool(rdf("resume_validation513.json")),
        "progress_schedule_consistency": (rdf("progress_summary513.json") or {}).get(
            "schedule_consistency", {}).get("ok"),
        "config_diffs_only_expected": (rdf("config_diffs513.json") or {}).get(
            "only_expected_differences"),
        "eval_audit_all_ok": (rdf("eval_audit513.json") or {}).get("all_ok"),
        "scores_present": bool(rdf("scores513.json")),
        "summary_present": bool(rdf("summary513.json")),
        "all_six_timing_present": all(a in timingrec for a in ARMS),
        "historical_nold_mean_matches": bool(
            (((rdf("eval_audit513.json") or {}).get("arms", {}).get("Nold", {})
              .get("checks", {})).get("nold_mean_expected")) is True),
    }
    git_head = None
    git_status = []
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
        git_status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(ROOT), text=True).splitlines()
    except Exception:
        pass
    man = {
        "round": "5.13",
        "baseline_commit": BASE,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_head_pre_commit": git_head,
        "git_status_pre_commit_count": len(git_status),
        "note_local_large_files": (
            "checkpoints, raw EXR/NPZ artifacts, per-arm stdout logs, pre-guard "
            "archive and validation copies stay local; curated JSON, plots and "
            "docs/RESULTS.md are committed"),
        "eval": evalrec,
        "timing": timingrec,
        "training": trainrec,
        "checks": checks,
        "sealed_views": {
            "read": 0,
            "stems": ["0009", "0019", "0029", "0039", "0049", "0059", "0069",
                      "0079", "0089", "0099", "0109", "0119", "0129", "0139",
                      "0149", "0159", "0169", "0179", "0189", "0198"],
            "note": "the 20 sealed views were never trained, rendered, scored, "
                    "tuned or exported in this round; eval_num_images_to_sample_from=0 "
                    "and the InputDataset guard were verified in every process",
        },
        "test_commands": [
            "python Head_5_13/test513.py",
            "python Head_5_13/check513.py --repo .",
            "python Head_5_13/score513.py --historical512 --eval-dir results/head_shared_512/eval --out results/head_paired_513/history513.json",
            "python experiments/head_plan513.py --write-amendments",
            "python experiments/head_u0513.py",
            "python experiments/head_vjp513.py",
            "python experiments/head_first_step513.py",
            "python experiments/head_train513.py --mode pretrain ...",
            "python experiments/head_queue513.py --arms N SF SU J A",
            "python experiments/head_progress513.py",
            "python experiments/head_configdiff513.py",
            "python experiments/head_eval513.py --mode all_eval",
            "python experiments/head_eval513.py --mode all_timing",
            "python Head_5_13/score513.py --eval-dir results/head_paired_513/eval --out results/head_paired_513/scores513.json",
            "python experiments/head_summary513.py --append-results-doc",
            "python experiments/head_manifest513.py",
        ],
    }
    out = RES / "manifest513.json"
    out.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[manifest513] wrote", out)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
