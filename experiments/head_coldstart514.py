"""Fresh-process cold-start timing for each frozen §5.14 arm.

Definition (measured by the parent around a fresh child process):
  process launch -> interpreter + module imports + guard install + eval_setup
  + step-2319 checkpoint reload + guard/object verification + one warmup
  render/denoise on fixed view 0009 seed 0 (no GT, no metrics, no export).
The earlier novel_timing_*.json field named cold_start_s stored end-of-process
elapsed by mistake and is not used as cold start here; raw files are preserved.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
RES = ROOT / "results" / "head_generalization_514"
ARMS = ["Nold", "N", "A", "J", "SF", "SU"]


def child(arm):
    t0 = time.time()
    from head_common514 import (RESULTS, load_arm, dump, TEST, SPP, SPP_BATCH,
                                gs_stats, NERF_COUNTER)
    import head_guard514 as G
    G.install("novel")
    ctx = load_arm(arm, "novel", witness_dir=RESULTS / "coldstart" / "credentials",
                   require_guard=False)
    pipeline = ctx["pipeline"]
    eval_cameras = ctx["dm"].eval_dataset.cameras.to(pipeline.device)
    sensor = pipeline.get_mi_sensor(eval_cameras, 0, filter_type="box")
    from nerfstudio.utils.mi_util import render_aggregate, disable_aabb
    with disable_aabb(pipeline.model):
        raw = render_aggregate(ctx["scene"], sensor=sensor, spp=SPP,
                               spp_per_batch=SPP_BATCH, power_of_two=False,
                               seed=0, denoise_no_gbuffer=False)
    import torch, mitsuba as mi
    torch.cuda.synchronize()
    den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
    _ = den(raw)
    torch.cuda.synchronize()
    info = {"arm": arm, "child_internal_s": float(time.time() - t0),
            "setup_s": float(ctx["load_s"]),
            "warmup_frame": TEST[0], "seed": 0,
            "guard": G.summary(),
            "param_digest": ctx["cred"].get("torch_param_digest_before_eval")}
    (RES / "coldstart").mkdir(parents=True, exist_ok=True)
    dump(info, RES / "coldstart" / f"child_{arm}.json")
    print(f"COLD_READY {arm}", flush=True)


def parent():
    out = {"round": "5.14", "definition":
           "parent wall time from fresh process launch to warmup render+denoise complete "
           "(imports+guard+eval_setup+step-2319 reload+verification+warmup on 0009 seed0; "
           "no GT/metrics/export/disk); warmup excludes scored frames",
           "arms": {}, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    script = str(Path(__file__).resolve())
    for arm in ARMS:
        t0 = time.time()
        proc = subprocess.run([sys.executable, script, "--child", arm],
                              cwd=str(ROOT), capture_output=True, text=True)
        wall = time.time() - t0
        if proc.returncode != 0 or f"COLD_READY {arm}" not in proc.stdout:
            raise RuntimeError((arm, proc.returncode, proc.stdout[-500:], proc.stderr[-1500:]))
        rec = {"cold_start_s": float(wall)}
        cpath = RES / "coldstart" / f"child_{arm}.json"
        if cpath.exists():
            rec["child"] = json.loads(cpath.read_text(encoding="utf8"))
        out["arms"][arm] = rec
        print(f"[coldstart {arm}] {wall:.2f}s", flush=True)
    (RES / "cold_start514.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print("COLDSTART_ALL_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", choices=ARMS, default=None)
    a = ap.parse_args()
    if a.child:
        child(a.child)
    else:
        parent()
