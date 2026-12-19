"""§5.13 one-click recoverable serial training queue: N -> SF -> SU -> J -> A.

Each arm runs in an independent subprocess with a clean environment. If a
process stops, the queue resumes the arm from its latest saved checkpoint
(with sidecar) before moving on; completed endpoints (step 2319) are skipped.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party/nerf-emitter-main"
OUT_ROOT = REPO / "outputs" / "synthetic" / "head_paired_513"
RESULTS = ROOT / "results" / "head_paired_513"
LOGS = RESULTS / "logs"
PY = Path("D:/anaconda/envs/nerfemitter/python.exe")
PREFIXES = ("GS_", "PAIR_", "SDF_", "ALB_", "MI_", "CALIB_", "LIGHT_", "SHELL_")
ALL_ARMS = ["N", "SF", "SU", "J", "A"]


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def clean_env():
    env = dict(os.environ)
    for k in list(env):
        if any(k.startswith(p) for p in PREFIXES):
            env.pop(k, None)
    env["PYTHONPATH"] = ";".join([
        str(REPO), str(REPO / "differentiable-sdf-rendering/python"),
        str(ROOT), str(ROOT / "tools"), str(ROOT / "experiments"),
        str(ROOT / "Head_5_9/Head_5_9"), str(ROOT / "Head_5_10"),
        str(ROOT / "Head_5_11"), str(ROOT / "Head_5_12"),
        str(ROOT / "Head_5_13")])
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    for k, v in {
        "GS_FAST_QUERY": "1", "GS_FAST_MODE": "cuda_shell",
        "GS_FAST_BACKWARD": "cuda", "GS_MAX_DEPTH": "2",
        "GS_CANDIDATE_K": "64", "GS_QUERY_CHUNK": "8192",
        "GS_OP_FORWARD_CHUNK": "65536", "GS_OP_BACKWARD_CHUNK": "32768",
        "GS_DIR_VJP_CHUNK": "65536",
    }.items():
        env[k] = v
    env.pop("GS_ENV_CHECKPOINT", None)
    return env


def arm_dir(arm):
    return OUT_ROOT / arm / "sdf-nerfacto" / "v1"


def ckpt_dir(arm):
    return arm_dir(arm) / "nerfstudio_models"


def endpoint(arm):
    p = ckpt_dir(arm) / "step-000002319.ckpt"
    return p.exists() and p.stat().st_size > 100_000_000


def latest_ckpt(arm):
    ck = sorted(ckpt_dir(arm).glob("step-*.ckpt"))
    if not ck:
        return None
    try:
        return max(int(p.stem.split("-")[-1]) for p in ck)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=ALL_ARMS)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--results-root", default=str(RESULTS))
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    state_path = LOGS / "queue_513.json"
    state = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "arms_order": args.arms, "arms": {}}
    env = clean_env()
    for arm in args.arms:
        if arm not in ALL_ARMS:
            raise SystemExit(f"unknown arm {arm}")
        rec = state["arms"].setdefault(arm, {"attempts": []})
        if endpoint(arm) and not rec.get("force"):
            rec["status"] = "already_complete"
            rec["endpoint"] = str(ckpt_dir(arm) / "step-000002319.ckpt")
            write_json(state, state_path)
            print(f"[queue] {arm} endpoint already present; skipping", flush=True)
            continue
        for attempt in range(args.max_retries + 1):
            lstep = latest_ckpt(arm)
            cmd = [str(PY), str(ROOT / "experiments" / "head_train513.py"),
                   "--mode", "arm", "--arm", arm,
                   "--output-root", str(OUT_ROOT),
                   "--results-root", str(Path(args.results_root))]
            if lstep is not None:
                cmd.append("--resume")
            log_path = LOGS / f"run_{arm}.log"
            t0 = time.time()
            rec["status"] = "running"
            rec["current_cmd"] = cmd
            rec["current_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            write_json(state, state_path)
            print(f"[queue] {arm} attempt {attempt+1} start cmd={' '.join(cmd)}", flush=True)
            with open(log_path, "a", encoding="utf8") as fh:
                fh.write(f"\n===== QUEUE START {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                         f"arm={arm} attempt={attempt+1} resume={lstep is not None} =====\n")
                fh.flush()
                rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            rec["attempts"].append({"attempt": attempt + 1, "resume_from": lstep,
                                    "rc": int(rc), "wall_s": dt,
                                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            rec["last_log"] = str(log_path)
            print(f"[queue] {arm} attempt {attempt+1} rc={rc} wall={dt/60:.1f}m "
                  f"endpoint={endpoint(arm)}", flush=True)
            if rc == 0 and endpoint(arm):
                rec["status"] = "complete"
                rec["endpoint"] = str(ckpt_dir(arm) / "step-000002319.ckpt")
                write_json(state, state_path)
                break
            rec["status"] = f"failed_rc_{rc}"
            write_json(state, state_path)
            if attempt < args.max_retries:
                print(f"[queue] {arm} retrying after failure", flush=True)
                time.sleep(10)
        else:
            rec["status"] = "failed_exhausted"
            write_json(state, state_path)
            print(f"[queue] {arm} failed after retries; stopping queue for inspection", flush=True)
            raise SystemExit(2)
    state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["status"] = "complete"
    write_json(state, state_path)
    print(f"[queue] ALL REQUESTED ARMS COMPLETE {args.arms}", flush=True)


if __name__ == "__main__":
    main()
