"""Lock the §5.16R export/evaluation code and frozen metadata before scoring.

Writes results/hotdog_transfer_516r/export_lock516r.json (refuses overwrite
with different content).  Run after endpoints/HR freeze and before any formal
evaluation process opens novel/XML test data.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import hotdog_common516r as C


def main():
    C.setup_runtime()
    import revision516 as rv
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.R / "export_lock516r.json"))
    args = ap.parse_args()
    files = [
        "experiments/hotdog_eval516r.py",
        "experiments/hotdog_relight516r.py",
        "experiments/hotdog_guard516r.py",
        "experiments/hotdog_common516r.py",
        "experiments/hotdog_verify516r.py",
        "experiments/hotdog_freeze516r.py",
        "experiments/hotdog_train516r.py",
        "experiments/hotdog_light516r.py",
        "experiments/hotdog_geom516r.py",
        "experiments/hotdog_cpu_test516r.py",
        "gs_env/fast_query.py",
        "gs_env/shell_cuda.py",
        "Hotdog_5_16R/revision516.py",
        "Hotdog_5_16R/native516r.py",
        "Hotdog_5_16R/RUN_5_16R.md",
        "Hotdog_5_16/bedroom516.py",
    ]
    hashes = {}
    for f in files:
        p = C.ROOT / f
        if not p.exists():
            raise SystemExit(f"missing lock file {f}")
        hashes[f] = C.sha256_file(p)
    meta_files = ["plan516r.json", "lights516.json", "endpoints516.json"]
    meta = {}
    for f in meta_files:
        p = C.R / f
        if not p.exists():
            raise SystemExit(f"missing frozen metadata {f}")
        meta[f] = C.sha256_file(p)
    hr = C.R / "hr516r.json"
    doc = {
        "protocol": "Hotdog §5.16R export code lock before scoring",
        "plan_sha256": meta["plan516r.json"],
        "lights_sha256": meta["lights516.json"],
        "endpoints_sha256": meta["endpoints516.json"],
        "hr_sha256": C.sha256_file(hr) if hr.exists() else None,
        "code_sha256": hashes,
        "metadata_sha256": meta,
        "score515_sha256": C.sha256_file(C.ROOT / "Head_5_15/score515.py"),
        "score514_sha256": C.sha256_file(C.ROOT / "Head_5_14/score514.py"),
        "locked_utc": C.now_utc(),
    }
    out = Path(args.out)
    if out.exists():
        old = C.read(out)
        if old.get("code_sha256") != hashes or old.get("plan_sha256") != doc["plan_sha256"]:
            raise SystemExit("export_lock516r.json exists with different hashes; refusing overwrite")
        print("export lock already present and matches")
        return
    C.dump(C.jsonify(doc), out)
    print(f"wrote {out} sha {C.sha256_file(out)}")


if __name__ == "__main__":
    main()
