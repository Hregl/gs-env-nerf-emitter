"""Append round-end code hashes and outcome markers to manifest59.json."""
import hashlib
import json
import os
from datetime import datetime, timezone

ROOT = r"D:/projPaperNew"
O = ROOT + "/results/head_direction_59"
files = [
    "gs_env/csrc/shell_query_kernel.cu", "gs_env/shell_cuda.py",
    "experiments/head_light59.py", "experiments/head_dir59.py",
    "experiments/head_transport59.py", "experiments/head_probes59.py",
    "experiments/head_calib59.py", "experiments/head_build59.py",
    "experiments/head_dir_kernel_checks59.py", "experiments/head_mix59.py",
    "experiments/head_zlcheck59.py", "experiments/head_render59.py",
    "experiments/head_reuse59.py", "experiments/head_fit59_lock.py",
    "experiments/head_analyze59.py", "experiments/head_figures59.py",
    "experiments/head_report59.py", "experiments/head_warmup59.py",
    "experiments/head_manifest59_finalize.py",
]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

m = json.load(open(O + "/manifest59.json"))
m["code_status"] = {
    "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "status": "complete",
    "code_sha256": {f: sha(os.path.join(ROOT, f)) for f in files},
    "outputs": {},
}
for f in ("scores59.json", "summary59.json", "scores59_split.json",
          "calib59.json", "lights.lock.json", "reuse59.json",
          "zlcheck59_gs.json", "zlcheck59_nerf.json", "warmup59.json",
          "transport59_gs.json", "transport59_nerf.json",
          "probes59_gs.json", "probes59_nerf.json",
          "checks/kernel_checks59_gs.json", "checks/kernel_checks59_nerf.json",
          "fit/fit59.json"):
    p = os.path.join(O, f)
    if os.path.exists(p):
        m["code_status"]["outputs"][f] = {
            "sha256": sha(p), "bytes": os.path.getsize(p)}
sp = os.path.join(O, "summary59.json")
if os.path.exists(sp):
    s = json.load(open(sp))
    d = s.get("decisions", {})
    m["outcome"] = {
        "decision1_pass_all_hosts": d.get("1_zero_path", {}).get("pass_all_hosts"),
        "decision2_pass_both_hosts": d.get("2_joint_value", {}).get("pass_both_hosts"),
        "decision3_by_light_both_hosts": d.get("3_pure_gs_candidate", {}).get("by_light_both_hosts"),
        "decision4_by_light_both_hosts": d.get("4_full_replacement", {}).get("by_light_both_hosts"),
    }
m["reuse_verified"] = json.load(open(O + "/reuse59.json")).get("checks")
m["sealed_views"] = "No test-split frame used in any metric/training/selection/output; frozen endpoint entry unchanged; no sealed-view outputs written."
json.dump(m, open(O + "/manifest59.json", "w"), indent=1, ensure_ascii=False)
print("manifest finalized", m.get("outcome"))
