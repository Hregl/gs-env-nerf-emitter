"""Build §5.14 manifest: lightweight evidence hashes/sizes, counts, checks."""
from __future__ import annotations
import hashlib, json, os, platform, time
from pathlib import Path
ROOT = Path("D:/projPaperNew")
RES = ROOT / "results" / "head_generalization_514"
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]
ARMS = ["Nold", "N", "A", "J", "SF", "SU"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rec(p):
    p = Path(p)
    return {"path": str(p), "sha256": sha_file(p), "bytes": p.stat().st_size}


def main():
    man = {"round": "5.14", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "baseline_commit": "74c6a6c88c76aed5599ed20048ee6757cb7c2f18",
           "host": {"platform": platform.platform(), "python": platform.python_version(),
                    "node": platform.node(), "cpu_count": os.cpu_count()},
           "artifacts": {}, "counts": {}, "checks": {}, "notes": []}
    # top-level curated JSONs
    files = []
    for name in ["audit513.json", "audit514_full.json", "plan514.json", "lock514.json",
                 "plan514_amendments.json", "lock514_sources.json", "novel_archive514.json",
                 "novel514.json", "scores514.json", "nold_historical_check.json",
                 "summary514.json", "tables514.md", "config_diffs514.json",
                 "run_commands514.md", "cold_start514.json"]:
        p = RES / name
        if p.exists(): files.append(p)
    files += sorted((RES / "replay513").glob("*.json"))
    files += sorted((RES / "export").glob("*/*.json"))
    files += sorted((RES / "verify").glob("*.json"))
    files += sorted((RES / "timing").glob("*.json"))
    files += sorted((RES / "novel" / "credentials").glob("credentials_*.json"))
    files += sorted((RES / "novel" / "credentials").glob("witness_*.json"))
    files += sorted((RES / "relight" / "credentials").glob("credentials_*.json"))
    files += sorted((RES / "relight").glob("*/rows_*.json"))
    files += sorted((RES / "relight" / "official").glob("*/*.json"))
    files += sorted((RES / "figures").glob("*.png"))
    man["artifacts"] = {str(p.relative_to(RES)).replace("\\", "/"): rec(p) for p in files}
    # raw inventories (local only, not committed)
    novel_exr = list((RES / "novel").glob("*/exr/*/*.exr"))
    relight_npy = list((RES / "relight" / "raw").glob("*/*/*.npy"))
    gt_files = list((RES / "novel" / "gt").glob("*"))
    man["counts"] = {
        "novel_exr_files": len(novel_exr),
        "novel_export_files": len(list((RES / "export" / "novel").glob("*.json"))),
        "relight_raw_npy_files": len(relight_npy),
        "relight_export_files": len([p for e in ENVS for p in (RES / "export" / e).glob("*.json")]),
        "relight_official_files": len(list((RES / "relight" / "official").glob("*/*.json"))),
        "gt_copy_files": len(gt_files),
        "novel_credentials": len(list((RES / "novel" / "credentials").glob("credentials_*.json"))),
        "novel_witnesses": len(list((RES / "novel" / "credentials").glob("witness_*.json"))),
        "relight_credentials": len(list((RES / "relight" / "credentials").glob("credentials_*.json"))),
        "verify_files": len(list((RES / "verify").glob("novel_*.json"))),
        "figures": len(list((RES / "figures").glob("*.png"))),
    }
    # checks
    try:
        dv = [json.loads(p.read_text(encoding="utf8")) for p in (RES / "verify").glob("novel_*.json")]
        man["checks"]["novel_verify_all_within_tol"] = bool(dv) and all(x.get("all_within_tolerance") for x in dv)
        man["checks"]["novel_verify_max_abs_diff"] = {
            k: max(float(x.get("max_abs_diff", {}).get(k, -1)) for x in dv)
            for k in ["psnr", "ssim", "lpips", "fg_srgb_mae", "raw_psnr", "raw_ssim", "raw_lpips", "raw_fg_srgb_mae"]
        } if dv else {}
    except Exception as exc:
        man["checks"]["novel_verify_error"] = repr(exc)
    try:
        a = json.loads((RES / "audit514_full.json").read_text(encoding="utf8"))
        man["checks"]["audit_replay_within_limit"] = bool(a.get("all_replay_within_limit"))
        man["checks"]["audit_source_locks"] = all(v.get("config_matches_reference") and v.get("checkpoint_matches_reference")
                                                  for v in a.get("asset_locks", {}).values())
    except Exception as exc:
        man["checks"]["audit_error"] = repr(exc)
    try:
        n = json.loads((RES / "novel514.json").read_text(encoding="utf8"))
        s = json.loads((RES / "scores514.json").read_text(encoding="utf8"))
        man["checks"]["novel_primary"] = "SF-Nold"
        man["checks"]["novel_comparability_review"] = bool(n.get("comparability_review"))
        man["checks"]["full_comparability_review"] = bool(s.get("comparability_review"))
        man["checks"]["hot_speedup"] = n.get("hot_speedup")
        man["checks"]["relight_Nold_minus_legacy_psnr"] = s.get("relight", {}).get("Nold_minus_legacy_psnr")
    except Exception as exc:
        man["checks"]["scores_error"] = repr(exc)
    try:
        creds = [json.loads(p.read_text(encoding="utf8")) for d in ["novel", "relight"]
                 for p in (RES / d / "credentials").glob("credentials_*.json")]
        man["checks"]["credentials_blocked_reads_zero"] = all(
            not c.get("guard", {}).get("blocked") for c in creds)
        man["checks"]["credentials_train_cache_disabled"] = all(
            c.get("guard", {}).get("train_cache_disabled") for c in creds)
        man["checks"]["credentials_param_digest_unchanged"] = all(
            (c.get("torch_param_digest_before_eval") == c.get("torch_param_digest_after_eval"))
            for c in creds if c.get("torch_param_digest_after_eval") is not None)
        man["checks"]["n_credentials"] = len(creds)
    except Exception as exc:
        man["checks"]["credentials_error"] = repr(exc)
    out = RES / "manifest514.json"
    out.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf8")
    print("MANIFEST514_DONE", out, "artifacts", len(man["artifacts"]), "checks", json.dumps(man["checks"], ensure_ascii=False)[:500])


if __name__ == "__main__":
    main()
