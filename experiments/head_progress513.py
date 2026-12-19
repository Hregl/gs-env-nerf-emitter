"""§5.13 progress checker / partial log auditor (read-only; no GPU work)."""
from __future__ import annotations
import json, os, time, hashlib
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party/nerf-emitter-main"
RES = ROOT / "results/head_paired_513"
LOGS = RES / "logs"
OUT_ROOT = REPO / "outputs/synthetic/head_paired_513"
ARMS = ["N", "SF", "SU", "J", "A"]
MILESTONES = {80: 2079, 160: 2159, 240: 2239, 320: 2319}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p):
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    pass
    return out


def main():
    summary = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "arms": {}, "schedule_consistency": {}, "queue": None}
    qp = LOGS / "queue_513.json"
    if qp.exists():
        try:
            summary["queue"] = json.loads(qp.read_text(encoding="utf8"))
        except Exception as e:
            summary["queue_error"] = repr(e)
    all_rows = {}
    for arm in ARMS:
        rows = read_jsonl(LOGS / f"train_{arm}_steps.jsonl")
        mi = [r for r in rows if 2000 <= int(r["step"]) <= 2319]
        all_rows[arm] = mi
        dit = OUT_ROOT / arm / "sdf-nerfacto/v1/nerfstudio_models"
        files = sorted(p.name for p in dit.glob("*")) if dit.exists() else []
        prog = None
        pp = LOGS / f"progress_{arm}.json"
        if pp.exists():
            try:
                prog = json.loads(pp.read_text(encoding="utf8"))
            except Exception:
                prog = None
        ck = {}
        cp = LOGS / f"train_{arm}_checkpoints.json"
        if cp.exists():
            try:
                ck = json.loads(cp.read_text(encoding="utf8"))
            except Exception:
                pass
        steps = sorted(int(r["step"]) for r in mi)
        missing_steps = sorted(set(range(2000, (max(steps) + 1) if steps else 2000)) - set(steps))
        dup_steps = len(steps) - len(set(steps))
        wall = [float(r["wall_s"]) for r in mi]
        lr_changes = []
        last_lr = None
        for r in mi:
            lr = r.get("lr_after")
            if lr != last_lr:
                lr_changes.append({"step": int(r["step"]), "u": int(r["step"]) - 1999,
                                   "lr": lr, "t": r.get("opt_t_after")})
                last_lr = lr
        summary["arms"][arm] = {
            "present": bool(rows), "n_mi_updates_logged": len(mi),
            "first_step": min(steps) if steps else None,
            "last_step": max(steps) if steps else None,
            "last_u": (max(steps) - 1999) if steps else 0,
            "mi_step_range": [min(steps) - 2000, max(steps) - 2000] if steps else None,
            "missing_steps": missing_steps[:20], "duplicate_steps": dup_steps,
            "step_wall_s": {
                "sum": float(sum(wall)) if wall else None,
                "mean": float(sum(wall) / len(wall)) if wall else None,
                "min": float(min(wall)) if wall else None,
                "max": float(max(wall)) if wall else None,
                "last": wall[-1] if wall else None,
            },
            "lr_change_history": lr_changes,
            "progress": prog,
            "checkpoint_log": ck,
            "ckpt_files": files,
            "endpoint_present": ("step-000002319.ckpt" in files),
            "milestones_present": {str(u): (f"step-{st:09d}.ckpt" in files)
                                   for u, st in MILESTONES.items()},
            "u0_copy_present": ("step-000001999.ckpt" in files),
            "start_present": (LOGS / f"train_{arm}_start.json").exists(),
            "stop_reason_logged": None,
        }
        # Inspect last log line for completion/failure hints
        lp = LOGS / f"run_{arm}.log"
        if lp.exists():
            tail = lp.read_text(encoding="utf8", errors="replace")[-4000:]
            summary["arms"][arm]["log_tail_last_200"] = tail[-200:]
    # Cross-arm image/LR consistency on overlapping steps
    overlap = sorted(set.intersection(*[set(int(r["step"]) for r in all_rows[a])
                                        for a in ARMS if all_rows[a]]) ) if any(all_rows.values()) else []
    mismatch_images = []
    mismatch_lr = []
    for st in overlap:
        recs = {a: next(r for r in all_rows[a] if int(r["step"]) == st)
                for a in ARMS if all_rows[a]}
        img_sets = {a: [im["image_idx"] for im in r["images"]] for a, r in recs.items()}
        seeds = {a: [im["render_seed_base"] for im in r["images"]] for a, r in recs.items()}
        lrs = {a: r.get("lr_after") for a, r in recs.items()}
        if len({json.dumps(v) for v in img_sets.values()}) > 1 or \
           len({json.dumps(v) for v in seeds.values()}) > 1:
            mismatch_images.append(st)
        if len({json.dumps(v, sort_keys=True) for v in lrs.values()}) > 1:
            mismatch_lr.append(st)
    summary["schedule_consistency"] = {
        "overlap_steps_checked": len(overlap),
        "image_or_seed_mismatch_steps": mismatch_images[:20],
        "lr_mismatch_steps": mismatch_lr[:20],
        "ok": (not mismatch_images and not mismatch_lr),
    }
    out = RES / "progress_summary513.json"
    tmp = str(out) + ".tmp"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print(f"wrote {out}")
    for arm in ARMS:
        a = summary["arms"][arm]
        print(f"{arm}: updates={a['n_mi_updates_logged']} last_u={a['last_u']} "
              f"endpoint={a['endpoint_present']} wall_sum={(a['step_wall_s']['sum'] or 0)/60:.1f}m")


if __name__ == "__main__":
    main()
