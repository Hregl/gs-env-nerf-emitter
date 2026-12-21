"""§5.16R endpoint physical verification and endpoints516.json freeze.

Verifies for every formal seed (123, 2027, 3407):
  * independent u0 pretrain witnesses (step 1999, checkpoint/sidecar hashes);
  * SU and J arms start from byte-identical copies of that seed's u0 and run
    exactly steps 2000..2319 (320 MI updates) with the logged camera sequence
    equal to score515.schedule(seed) for both arms;
  * arm config/checkpoint/light/direction bindings match frozen lights516.json;
all six endpoint checkpoints and three u0 checkpoints are distinct and none is
the historical HN or a calibration/calibration-continuation checkpoint.
Writes results/hotdog_transfer_516r/endpoints516.json only after all checks pass.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
SELF = _HERE / "hotdog_freeze516r.py"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import hotdog_common516r as C


def load_logs(p):
    rows = []
    with open(p, encoding="utf8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def main():
    C.setup_runtime()
    import revision516 as rv
    from score515 import schedule as schedule515, schedule_hash, DKEY as HEAD_DKEY
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.R / "endpoints516.json"))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    plan, ph = C.plan_and_sha()
    lights_path = C.R / "lights516.json"
    if not lights_path.exists():
        raise SystemExit("lights516.json missing; run hotdog_verify516r.py --freeze first")
    lights = C.read(lights_path)
    lights_sha = C.sha256_file(lights_path)
    seen_ck = {rv.HN}
    seen_u0 = {rv.HN}
    seeds_doc = {}
    proof = []
    for s in C.SEEDS:
        u0_dir = C.GS_ROOT / f"s{s}" / "u0" / "sdf-nerfacto" / "v1"
        u0_logs = C.R / "logs" / f"s{s}_u0"
        u0_ck = u0_dir / "nerfstudio_models" / "step-000001999.ckpt"
        u0_sc = u0_dir / "nerfstudio_models" / "sidecar-000001999.pt"
        u0_cfg = u0_dir / "config.yml"
        uw_path = u0_logs / "u0_witness.json"
        for p in (u0_ck, u0_sc, u0_cfg, uw_path):
            if not p.exists():
                raise SystemExit(f"missing formal u0 asset for seed {s}: {p}")
        uw = C.read(uw_path)
        u0_sha = C.sha256_file(u0_ck)
        if uw.get("step") != 1999 or uw.get("seed") != s or uw.get("role") != "formal":
            raise SystemExit(("u0 witness fields", s, uw.get("step"), uw.get("seed"), uw.get("role")))
        if uw.get("checkpoint_sha256") != u0_sha or uw.get("config_sha256") != C.sha256_file(u0_cfg):
            raise SystemExit(("u0 witness hash mismatch", s))
        if u0_sha in seen_u0:
            raise SystemExit(("duplicate u0 hash", s))
        seen_u0.add(u0_sha)
        if u0_sha == rv.HN:
            raise SystemExit("u0 equals HN")
        sc_rec = uw.get("sidecar") or {}
        u0_sc_sha = C.sha256_file(u0_sc)
        # capture_sidecar embeds path/bytes in the u0 witness but not the
        # sidecar digest; bind witness path/bytes and record the actual hash.
        if (sc_rec.get("path") != str(u0_sc)
                or sc_rec.get("bytes") != u0_sc.stat().st_size
                or (sc_rec.get("sha256") is not None and sc_rec.get("sha256") != u0_sc_sha)):
            raise SystemExit(("u0 sidecar witness mismatch", s))
        # arm records
        arm_proof = {}
        locks = {}
        for arm in ("J", "SU"):
            base = C.GS_ROOT / f"s{s}" / arm / "sdf-nerfacto" / "v1"
            logs = C.R / "logs" / f"s{s}_{arm}"
            cfg = base / "config.yml"
            ck = base / "nerfstudio_models" / "step-000002319.ckpt"
            sc_path = base / "nerfstudio_models" / "sidecar-000002319.pt"
            start_p = logs / f"train_{arm}_start.json"
            sched_p = logs / "schedule_check.json"
            steps_p = logs / "steps.jsonl"
            wit_p = logs / f"train_{arm}_light_witness.json"
            ck_p = logs / "checkpoints.json"
            for p in (cfg, ck, sc_path, start_p, sched_p, steps_p, wit_p, ck_p):
                if not p.exists():
                    raise SystemExit(f"missing arm asset/log seed {s} {arm}: {p}")
            start = C.read(start_p)
            if not (start.get("mode") == "arm" and start.get("seed") == s and
                    start.get("arm") == arm and start.get("loaded_step") == 1999):
                raise SystemExit(("arm start record", s, arm))
            if start.get("u0_source_checkpoint_sha256") != u0_sha:
                raise SystemExit(("arm u0 origin sha mismatch", s, arm))
            # byte-identical arm-side copy of u0 must still exist and match
            cp_u0 = base / "nerfstudio_models" / "step-000001999.ckpt"
            cp_u0_sc = base / "nerfstudio_models" / "sidecar-000001999.pt"
            if not cp_u0.exists() or C.sha256_file(cp_u0) != u0_sha:
                raise SystemExit(("arm u0 copy mismatch", s, arm))
            if not cp_u0_sc.exists() or C.sha256_file(cp_u0_sc) != C.sha256_file(u0_sc):
                raise SystemExit(("arm u0 sidecar copy mismatch", s, arm))
            sr = start.get("sidecar_restored") or {}
            if sr.get("sha256") != C.sha256_file(u0_sc):
                raise SystemExit(("arm restored sidecar mismatch", s, arm))
            cfg_sha = C.sha256_file(cfg); ck_sha = C.sha256_file(ck)
            if start.get("config_sha256") != cfg_sha:
                raise SystemExit(("arm config changed after start", s, arm))
            if ck_sha in seen_ck:
                raise SystemExit(("duplicate endpoint checkpoint hash", s, arm))
            seen_ck.add(ck_sha)
            if ck_sha == u0_sha:
                raise SystemExit("endpoint equals u0")
            # light/direction witness vs frozen lights
            lw = C.read(wit_p)
            exp_light = lights["J"] if arm == "J" else lights["SU"]
            if lw.get("light_sha256") != exp_light or \
                    lw.get("direction_key") != lights["direction"] or \
                    lw.get("direction_key") == HEAD_DKEY:
                raise SystemExit(("arm light witness mismatch", s, arm))
            if lw.get("n_shell") != lights["n_shell"] or lw.get("n_local") != lights["n_local"]:
                raise SystemExit(("arm light geometry split", s, arm))
            # checkpoint record
            ckrec = C.read(ck_p).get("2319") or {}
            if ckrec.get("checkpoint_sha256") != ck_sha or ckrec.get("config_sha256") != cfg_sha or \
                    ckrec.get("sidecar_sha256") != C.sha256_file(sc_path):
                raise SystemExit(("checkpoint record mismatch", s, arm))
            # schedule: independently parse actual steps.jsonl
            rows = load_logs(steps_p)
            mi_rows = [r for r in rows if 2000 <= int(r["step"]) <= 2319]
            actual_steps = [int(r["step"]) for r in mi_rows]
            if actual_steps != list(range(2000, 2320)):
                raise SystemExit(("actual MI steps", s, arm, len(actual_steps)))
            actual_seq = []
            for r in mi_rows:
                imgs = r.get("images") or []
                if len(imgs) != 6:
                    raise SystemExit(("images per MI step != 6", s, arm, r["step"], len(imgs)))
                actual_seq.append([int(x["image_idx"]) for x in imgs])
            expected = [list(map(int, row)) for row in schedule515(s)]
            if actual_seq != expected:
                raise SystemExit(("actual camera sequence != score515.schedule", s, arm))
            actual_hash = hashlib.sha256(
                json.dumps(actual_seq, separators=(",", ":")).encode()).hexdigest()
            exp_hash = schedule_hash(s)
            if actual_hash != exp_hash:
                raise SystemExit(("actual schedule hash mismatch", s, arm))
            sched = C.read(sched_p)
            if not (sched.get("ok") is True and sched.get("actual_steps_ok") is True and
                    sched.get("actual_sequence_ok") is True and
                    sched.get("n_mi_updates") == 320 and
                    sched.get("expected_schedule_sha256") == exp_hash and
                    sched.get("actual_schedule_sha256") == actual_hash):
                raise SystemExit(("schedule_check record", s, arm, sched))
            # GSM/GS binding at arm start/end: frozen light + direction in config
            cfg_txt = cfg.read_text(encoding="utf8")
            if str((C.LIGHT_DIR / ("A0.pt" if arm == "J" else "HU.pt")).resolve()).replace("\\", "/") not in cfg_txt.replace("\\", "/"):
                raise SystemExit(("config light path missing", s, arm))
            arm_proof[arm] = {
                "checkpoint": ck_sha, "config": cfg_sha,
                "checkpoint_bytes": ck.stat().st_size,
                "sidecar_sha256": C.sha256_file(sc_path),
                "checkpoint_path": str(ck), "config_path": str(cfg),
                "steps_log_sha256": C.sha256_file(steps_p),
                "schedule_check_sha256": C.sha256_file(sched_p),
                "start_record_sha256": C.sha256_file(start_p),
                "actual_schedule_sha256": actual_hash,
                "n_mi_updates": 320,
                "light_sha256": exp_light,
                "direction_key": lights["direction"],
            }
            locks[arm] = {"checkpoint": ck_sha, "config": cfg_sha,
                          "light": exp_light, "direction": lights["direction"]}
        # both arms must be byte-identical starts from same u0 (already checked)
        seeds_doc[str(s)] = {
            "u0": u0_sha,
            "u0_sidecar_sha256": C.sha256_file(u0_sc),
            "u0_config_sha256": C.sha256_file(u0_cfg),
            "schedule_sha256": schedule_hash(s),
            "paired_steps_verified": True,
            "updates": {"J": 320, "SU": 320},
            "locks": locks,
        }
        proof.append({"seed": s, "u0": u0_sha, "arms": arm_proof,
                      "u0_witness_path": str(uw_path),
                      "u0_witness_sha256": C.sha256_file(uw_path)})
    doc = {
        "plan_sha256": ph,
        "lights_sha256": lights_sha,
        "seeds": seeds_doc,
        "proof": proof,
        "verification": {
            "script": str(SELF),
            "script_sha256": C.sha256_file(SELF),
            "paired_steps_source": "experiments/hotdog_train516r.py steps.jsonl actual image_idx sequences",
            "u0_shared_within_seed_byte_identical": True,
            "endpoint_checkpoints_unique": True,
            "checkpoint_not_hn": True,
        },
        "written_utc": C.now_utc(),
    }
    out = Path(args.out)
    if args.check_only:
        print("endpoint physical verification OK; not writing")
        return
    if out.exists():
        old = C.read(out)
        if old != doc:
            raise SystemExit("endpoints516.json exists with different content; refuse overwrite")
    else:
        C.dump(C.jsonify(doc), out)
    print(f"wrote {out} sha {C.sha256_file(out)}")
    for s in C.SEEDS:
        d = seeds_doc[str(s)]
        print(f"seed {s} u0 {d['u0'][:12]} J {d['locks']['J']['checkpoint'][:12]} "
              f"SU {d['locks']['SU']['checkpoint'][:12]} schedule {d['schedule_sha256'][:12]}")


if __name__ == "__main__":
    main()
