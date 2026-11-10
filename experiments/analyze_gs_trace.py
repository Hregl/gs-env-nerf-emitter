"""Analyze results/gs_trace.jsonl: how much GS query time is on repeated (o,d)."""
import json
import os

P = "D:/projPaperNew/results/gs_trace.jsonl"


def main():
    rows = [json.loads(l) for l in open(P)]
    seen = set()
    dup_calls = dup_rays = 0
    dup_dt = 0.0
    tot_dt = sum(r["dt"] for r in rows)
    tot_rays = sum(r["n"] for r in rows)
    for r in rows:
        if r["hash"] in seen:
            dup_calls += 1
            dup_rays += r["n"]
            dup_dt += r["dt"]
        seen.add(r["hash"])
    out = {
        "calls": len(rows), "unique_hashes": len(seen),
        "rays": tot_rays, "gs_time_s": tot_dt,
        "duplicate_calls": dup_calls,
        "duplicate_call_fraction": dup_calls / max(len(rows), 1),
        "duplicate_ray_fraction": dup_rays / max(tot_rays, 1),
        "duplicate_time_s": dup_dt,
        "duplicate_time_fraction": dup_dt / max(tot_dt, 1e-9),
    }
    print(json.dumps(out, indent=2))
    with open("D:/projPaperNew/results/gs_trace_analysis.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
