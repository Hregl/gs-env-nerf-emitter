"""Build §5.16R manifest516r.json and verify local backups.

Scans lightweight evidence in R (JSON/MD/JSONL), checkpoints/configs produced
under vendor outputs/synthetic/hotdog_transfer_516r, and the authorized E:
backup root.  Does not modify locked raw JSON artifacts.
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import hotdog_common516r as C


def model_records():
    recs = []
    def add(kind, path, extra=None):
        p = Path(path)
        if not p.exists():
            return
        r = {"kind": kind, "path": str(p), "bytes": p.stat().st_size,
             "sha256": C.sha256_file(p)}
        if extra:
            r.update(extra)
        recs.append(r)
    root = C.TRAIN_ROOT
    add("cal_u0_checkpoint", C.CALIB_ROOT / "u0/sdf-nerfacto/v1/nerfstudio_models/step-000001999.ckpt")
    add("cal_u0_sidecar", C.CALIB_ROOT / "u0/sdf-nerfacto/v1/nerfstudio_models/sidecar-000001999.pt")
    add("cal_object_checkpoint", C.CALIB_ROOT / "CAL/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt")
    add("cal_object_sidecar", C.CALIB_ROOT / "CAL/sdf-nerfacto/v1/nerfstudio_models/sidecar-000002319.pt")
    add("cal_object_config", C.CALIB_ROOT / "CAL/sdf-nerfacto/v1/config.yml")
    for s in C.SEEDS:
        ub = C.GS_ROOT / f"s{s}" / "u0/sdf-nerfacto/v1"
        add(f"s{s}_u0_checkpoint", ub / "nerfstudio_models/step-000001999.ckpt")
        add(f"s{s}_u0_sidecar", ub / "nerfstudio_models/sidecar-000001999.pt")
        add(f"s{s}_u0_config", ub / "config.yml")
        for a in ("J", "SU"):
            ab = C.GS_ROOT / f"s{s}" / a / "sdf-nerfacto/v1"
            add(f"s{s}_{a}_checkpoint", ab / "nerfstudio_models/step-000002319.ckpt")
            add(f"s{s}_{a}_sidecar", ab / "nerfstudio_models/sidecar-000002319.pt")
            add(f"s{s}_{a}_config", ab / "config.yml")
    hb = C.HR_DIR
    add("HR_checkpoint", hb / "nerfstudio_models/step-000002319.ckpt")
    add("HR_config", hb / "config.yml")
    for name, p in (("A0", C.LIGHT_DIR / "A0.pt"), ("HU", C.LIGHT_DIR / "HU.pt"),
                    ("J_direction", C.LIGHT_DIR / "J.npz"),
                    ("geometry", C.GEOM_DIR / "geometry.pt")):
        add("light_asset_" + name, p)
    return recs


def main():
    C.setup_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup-root", default=str(C.WORK / "backup"))
    ap.add_argument("--write-backup", action="store_true")
    args = ap.parse_args()
    R = C.R
    backup_root = Path(args.backup_root)
    # copy important R lightweight files to backup before manifest
    important_R = []
    for p in sorted(R.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".json", ".jsonl", ".md", ".log", ".txt"):
            if "__pycache__" in p.parts:
                continue
            # skip huge partial/progress repeated step logs
            if p.name == "steps.jsonl":
                continue
            if p.name == "manifest516r.json":
                continue
            important_R.append(p)
    for f in ("plan516r.json", "lights516.json", "endpoints516.json", "hr516r.json",
              "scores516r_gs.json", "scores516r_full.json", "export_lock516r.json"):
        p = R / f
        if p.exists() and p not in important_R:
            important_R.append(p)
    for top in ("Hotdog_5_16R/revision516.py", "Hotdog_5_16R/native516r.py",
                "Hotdog_5_16R/RUN_5_16R.md", "experiments"):
        src = C.ROOT / top
        if src.is_file():
            pass
    backup_copies = []
    if args.write_backup:
        for p in important_R:
            rel = p.relative_to(R)
            dst = backup_root / "R" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or C.sha256_file(dst) != C.sha256_file(p):
                shutil.copy2(str(p), str(dst))
            h1 = C.sha256_file(p); h2 = C.sha256_file(dst)
            if h1 != h2:
                raise SystemExit(("backup hash mismatch", str(p), h1, h2))
            backup_copies.append({"source": str(p), "backup": str(dst),
                                  "bytes": p.stat().st_size, "sha256": h1,
                                  "backup_sha256": h2, "match": True})
        # backup all checkpoints, sidecars, configs and frozen light assets
        for mr in model_records():
            src = Path(mr["path"])
            dst = backup_root / "models" / mr["kind"] / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or C.sha256_file(dst) != mr["sha256"]:
                shutil.copy2(str(src), str(dst))
            h2 = C.sha256_file(dst)
            if h2 != mr["sha256"]:
                raise SystemExit(("model backup hash mismatch", str(src)))
            backup_copies.append({"source": str(src), "backup": str(dst),
                                  "bytes": src.stat().st_size, "sha256": mr["sha256"],
                                  "backup_sha256": h2, "match": True})
    # scan evidence hashes (locked raw JSON not modified)
    evidence = []
    for p in sorted(R.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".json", ".jsonl", ".md", ".txt", ".log"):
            if "__pycache__" in p.parts or p.name in ("steps.jsonl", "manifest516r.json"):
                continue
            evidence.append({"path": p.relative_to(C.ROOT).as_posix(),
                             "bytes": p.stat().st_size,
                             "sha256": C.sha256_file(p)})
    docs = {}
    for f in ("plan516r.json", "lights516.json", "endpoints516.json", "hr516r.json",
              "scores516r_gs.json", "scores516r_full.json", "export_lock516r.json",
              "implementation516r.json", "fault_fix_records.json", "cost516r.json",
              "SUMMARY.md", "docs_RESULTS_5_16R.md"):
        p = R / f
        if p.exists():
            docs[f] = {"path": str(p), "bytes": p.stat().st_size,
                       "sha256": C.sha256_file(p)}
    art = {
        "protocol": "5.16R",
        "plan_sha256": C.sha256_file(R / "plan516r.json"),
        "lights_sha256": C.sha256_file(R / "lights516.json") if (R / "lights516.json").exists() else None,
        "endpoints_sha256": C.sha256_file(R / "endpoints516.json") if (R / "endpoints516.json").exists() else None,
        "hr_sha256": C.sha256_file(R / "hr516r.json") if (R / "hr516r.json").exists() else None,
        "documents": docs,
        "models": model_records(),
        "evidence": evidence,
        "backup_root": str(backup_root),
        "backup_copies": backup_copies,
        "raw_commands": str(R / "commands.jsonl"),
        "raw_commands_sha256": C.sha256_file(R / "commands.jsonl") if (R / "commands.jsonl").exists() else None,
        "fault_fix_records": str(R / "fault_fix_records.json"),
        "fault_fix_records_sha256": C.sha256_file(R / "fault_fix_records.json"),
        "written_utc": C.now_utc(),
    }
    dest = R / "manifest516r.json"
    C.dump(C.jsonify(art), dest)
    print(f"wrote {dest} models={len(art['models'])} evidence={len(evidence)} "
          f"backup_copies={len(backup_copies)}")


if __name__ == "__main__":
    main()
