"""§2.65: summarize the same-run query profile (CUDA events + CPU dispatch).

Reads results/gs_query_profile.json (gs_env.query phases, accumulated over the
profiled steps) and results/query_profile/profile_step49.json (the torch
profiler's CPU op table for the warm step).  Prints per-phase wall (CPU
dispatch), device time, call counts, and the torch op table grouped into
sort / gather-index / elementwise / allocation / synchronisation.

Usage:
    python experiments/analyze_query_profile.py [profile_dir]
"""
import json
import os
import re
import sys

ROOT = r"D:/projPaperNew/results"
QPROF = os.path.join(ROOT, "gs_query_profile.json")


def main():
    pd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "query_profile")
    q = json.load(open(QPROF))
    print("=== gs_env.query phases (CUDA events, CPU dispatch wall) ===")
    print(f"{'phase':10s} {'n':>7s} {'wall_s':>9s} {'dev_s':>9s} "
          f"{'wall/call_ms':>12s} {'dev/call_ms':>11s} {'dev/wall':>8s}")
    for k, a in sorted(q.items()):
        n = max(a["n"], 1)
        print(f"{k:10s} {a['n']:7d} {a['wall']:9.3f} {a['dev']:9.3f} "
              f"{a['wall']/n*1e3:12.3f} {a['dev']/n*1e3:11.3f} "
              f"{a['dev']/max(a['wall'],1e-12):8.2f}")

    path = os.path.join(pd, "profile_step49.json")
    if not os.path.exists(path):
        cands = sorted(f for f in os.listdir(pd) if f.startswith("profile_step"))
        path = os.path.join(pd, cands[-1]) if cands else None
    if path is None:
        return
    d = json.load(open(path))
    ops = d["ops"]
    cpu = sum(o["cpu_us"] for o in ops)
    print(f"\n=== torch CPU op table, {os.path.basename(path)} ===")
    print(f"sum of self CPU time: {cpu/1e6:.2f} s over {sum(o['count'] for o in ops)} op calls")
    groups = {
        "sort": r"argsort|topk|::sort",
        "gather/index": r"gather|index_select|::index|take",
        "elementwise": r"where|mul|add|sub|div|exp|clamp|isfinite|abs|neg|sqrt|pow|rsqrt|maximum|minimum",
        "alloc/copy": r"empty|malloc|resize_|zeros|ones|fill_|copy_|to_copy|clone|contiguous",
        "shape/view": r"as_strided|unsqueeze|slice|permute|expand|view|reshape|transpose|detach",
        "sync/scalar": r"Synchronize|synchroniz|_local_scalar_dense|item|cudaDeviceSynchronize",
        "einsum/matmul": r"einsum|bmm|mm|matmul",
        "fancy-index": r"index\b|select",
    }
    for g, pat in groups.items():
        sel = [o for o in ops if re.search(pat, o["key"])]
        print(f"  {g:14s} {sum(o['cpu_us'] for o in sel)/1000:8.1f} ms  "
              f"{sum(o['count'] for o in sel):7d} calls")
    print("\n  top 12 by CPU self time:")
    for o in sorted(ops, key=lambda x: -x["cpu_us"])[:12]:
        print(f"    {o['cpu_us']/1000:8.1f} ms  x{o['count']:<6d} {o['key'][:70]}")


if __name__ == "__main__":
    main()
