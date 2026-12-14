"""Extract warmup timing/memory records from formal campaign logs."""
import json
import os
import re
import sys

O = r"D:/projPaperNew/results/head_direction_59"
pat = re.compile(r"\[(\w+)\] warmup (\d{4}) seed (\d+) wall ([\d.]+)s hot ([\d.]+)s "
                 r"peak (\d+) MiB peak_full (\d+) MiB nerf_queries (\d+)")
out = {}
for h in ("gs", "nerf"):
    for t in ("D256", "S256", "J256", "Z256", "L256"):
        p = os.path.join(O, "logs", f"camp_{h}_{t}.log")
        if not os.path.exists(p):
            continue
        m = None
        for line in open(p, encoding="utf-8", errors="replace"):
            mm = pat.search(line)
            if mm:
                m = mm
                break
        if m:
            out[f"{h}_{t}"] = {
                "tag": m.group(1), "frame": m.group(2), "seed": int(m.group(3)),
                "wall_s": float(m.group(4)), "hot_total_s": float(m.group(5)),
                "peak_mib": int(m.group(6)), "peak_full_mib": int(m.group(7)),
                "nerf_queries": int(m.group(8)), "source_log": p}
        else:
            out[f"{h}_{t}"] = {"missing": p}
    for t in ("A256", "O256"):
        p = os.path.join(O, "logs", f"reuse_{h}_{t}.log")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8", errors="replace"):
                mm = pat.search(line)
                if mm:
                    out[f"{h}_{t}"] = {
                        "tag": mm.group(1), "frame": mm.group(2), "seed": int(mm.group(3)),
                        "wall_s": float(mm.group(4)), "hot_total_s": float(mm.group(5)),
                        "peak_mib": int(mm.group(6)), "peak_full_mib": int(mm.group(7)),
                        "nerf_queries": int(mm.group(8)), "source_log": p}
                    break
dst = os.path.join(O, "warmup59.json")
json.dump(out, open(dst, "w"), indent=1)
print("wrote", dst, len(out), "entries")
for k, v in out.items():
    print(k, v.get("wall_s"), v.get("hot_total_s"), v.get("peak_full_mib"), v.get("nerf_queries", v.get("missing")))
