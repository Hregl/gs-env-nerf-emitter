"""SS5.12 manifest and rerun-command archive (lightweight JSON)."""
import argparse, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path

ROOT = Path(r"D:/projPaperNew")
OUT = ROOT / "results/head_shared_512"
BASE = "d0b613b10cc915acc1083b746b9c93cb4ff49f4a"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    plan = json.load(open(OUT / "plan512.json", encoding="utf-8"))
    # asset integrity vs plan
    assets = {}
    changed = []; missing = []
    for k, v in plan["inputs"].items():
        p = ROOT / v["path"]
        if not p.exists():
            missing.append(k)
            assets[k] = {"path": v["path"], "exists": False}
            continue
        got = sha_file(p)
        ok = (v.get("sha256") is None) or (got == v.get("sha256"))
        if not ok:
            changed.append(k)
        assets[k] = {"path": v["path"], "exists": True,
                     "sha256_pre": v.get("sha256"), "sha256_post": got,
                     "unchanged": bool(ok)}
    # eval records
    evalrec = {}
    evaldir = OUT / "eval"
    for jp in sorted(evaldir.glob("*_lin.npz")):
        jname = str(jp).replace("_lin.npz", ".json")
        if os.path.exists(jname):
            j = json.load(open(jname, encoding="utf-8"))
            evalrec[Path(jname).name] = {
                "json_sha256": sha_file(jname), "npz_sha256": sha_file(jp),
                "completed": j.get("completed"),
                "mean": j.get("mean")}
    # checks summary
    def rdf(p):
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    checks = {
        "audit512": rdf(OUT / "audit512.json") is not None,
        "closure512_records": (rdf(OUT / "closure512.json") or {}).get("checks"),
        "lights_lock_all_ok": (rdf(OUT / "lights512.lock.json") or {}).get("all_ok"),
        "reuse_eval": (rdf(OUT / "reuse512.json") or {}).get("all_ok"),
        "pairclosure": (rdf(OUT / "pairclosure512.json") or {}).get("all_ok"),
        "verify_gs": (rdf(OUT / "validation/verify512_gs.json") or {}).get("all_ok"),
        "verify_nerf": (rdf(OUT / "validation/verify512_nerf.json") or {}).get("all_ok"),
        "fastcheck_gs": (rdf(OUT / "validation/fastcheck512_gs.json") or {}).get("all_ok"),
        "fastcheck_nerf": (rdf(OUT / "validation/fastcheck512_nerf.json") or {}).get("all_ok"),
        "maskcheck": (rdf(OUT / "validation/maskcheck512.json") or {}).get("all_ok"),
        "reject": (rdf(OUT / "reject512.json") or {}).get("all_ok"),
        "near": (rdf(OUT / "near512.json") or {}).get("all_ok"),
        "timing": (rdf(OUT / "timing512.json") or {}).get("gates"),
        "scores": rdf(OUT / "scores512.json") is not None,
        "analysis": rdf(OUT / "analysis512.json") is not None,
        "decisions": rdf(OUT / "decisions512.json") is not None,
    }
    git_head = None; git_status = []
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
        git_status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(ROOT), text=True).splitlines()
    except Exception:
        pass
    man = {
        "round": "5.12",
        "baseline_commit": BASE,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_head_pre_commit": git_head,
        "git_status_pre_commit_count": len(git_status),
        "note_local_large_files": (
            "large raw .npz, response blocks, light checkpoints, logs and validation "
            "renders stay local (results/ is gitignored except curated JSON/figures); "
            "curated scripts, JSON, figures and docs/RESULTS.md are committed"),
        "assets": {"n_inputs": len(plan["inputs"]), "changed": changed,
                   "missing": missing,
                   "all_registered_inputs_unchanged": bool(not changed and not missing),
                   "records": assets},
        "eval": evalrec,
        "checks": checks,
        "sealed_views": {
            "read": 0,
            "note": "the 20 sealed/test views were never read, rendered, scored or exported"},
        "test_commands": [
            "python Head_5_12/test512.py",
            "python Head_5_12/audit512.py --repo . --reference Head_5_12/reference512.json --out results/head_shared_512/audit512.json",
            "python Head_5_12/fit512.py --blocks results/head_shared_512/blocks --out results/head_shared_512/fit",
            "python experiments/head_closure512.py",
            "python experiments/head_lock512.py",
            "python experiments/head_render512.py ... (formal / clean / replay)",
            "python experiments/head_reject512.py",
            "python experiments/head_verify512.py --host gs --compare-uncached",
            "python experiments/head_verify512.py --host nerf --compare-uncached",
            "python experiments/head_fastcheck512.py --host gs --frames 0004",
            "python experiments/head_fastcheck512.py --host nerf --frames 0004",
            "python experiments/head_maskcheck512.py",
            "python experiments/head_calib512.py",
            "python Head_5_12/score512.py --eval-dir results/head_shared_512/eval --out results/head_shared_512/scores512.json",
            "python experiments/head_timing512.py",
            "python experiments/head_analyze512.py",
            "python experiments/head_decision512.py",
            "python experiments/head_plot512.py"],
    }
    with open(OUT / "manifest512.json", "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    print("[manifest512] written", OUT / "manifest512.json",
          "assets unchanged", man["assets"]["all_registered_inputs_unchanged"],
          "checks", checks)


if __name__ == "__main__":
    main()
