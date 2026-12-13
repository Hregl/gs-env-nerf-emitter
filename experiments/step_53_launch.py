"""§5.3.8: one real Head training step from the endpoint checkpoint, V3 vs shell.

Copies the step-2319 endpoint checkpoint into a separate run directory (the
formal endpoint is never touched), loads it, and runs a single Mitsuba update
(max-num-iterations 2320).  The launcher applies the requested query entry
before the pipeline is built.
"""
import argparse, os, shutil, sys
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
SRC = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1"
CFG = SRC + "/config.yml"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT53 = r"D:/projPaperNew/results/shell_query_53"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["q2", "v3", "shell"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--max-iters", type=int, default=2321)
    ap.add_argument("--load-step", type=int, default=2319)
    args = ap.parse_args()
    os.environ["GS_MAX_DEPTH"] = "2"
    os.environ["GS_CANDIDATE_K"] = "64"
    os.environ["GS_QUERY_CHUNK"] = "8192"
    os.environ["GS_OP_FORWARD_CHUNK"] = "65536"
    os.environ["GS_OP_BACKWARD_CHUNK"] = "8192"
    os.environ["PAIR_TIMING"] = "1"
    os.environ["GS_EVENTS"] = "1"
    os.environ["GS_EVENTS_OUT"] = os.path.join(OUT53, f"events_{args.tag}.json")
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    if args.mode == "shell":
        import head_gs_bounded_shell_eval  # noqa: F401
        print("[step53] shell entry active", flush=True)
    elif args.mode == "v3":
        import head_gs_bounded_fast_eval  # noqa: F401
        os.environ["GS_FAST_MODE"] = "v3"
        print("[step53] V3 entry active", flush=True)
    else:
        import head_gs_bounded_q2_eval  # noqa: F401
        print("[step53] Q2 entry active", flush=True)
    run_name = f"head_step53_{args.tag}"
    run_dir = os.path.join(REPO, "outputs", "synthetic", run_name, "sdf-nerfacto", "v1",
                           "nerfstudio_models")
    os.makedirs(run_dir, exist_ok=True)
    src_ck = os.path.join(SRC, "nerfstudio_models", f"step-{args.load_step:09d}.ckpt")
    dst_ck = os.path.join(run_dir, f"step-{args.load_step:09d}.ckpt")
    if not os.path.exists(dst_ck):
        shutil.copy2(src_ck, dst_ck)
        print("[step53] copied checkpoint", dst_ck, flush=True)
    os.chdir(REPO)
    sys.argv = ["nerfstudio/scripts/train.py", "sdf-nerfacto",
                "--experiment-name", run_name,
                "--output-dir", "outputs/synthetic", "--timestamp", "v1",
                "--machine.num-devices", "1", "--machine.seed", "42",
                "--load-dir", run_dir, "--load-step", str(args.load_step),
                "--pipeline.mi-opt-config-name", "diffuse-12-relativemaxl1-hqq",
                "--pipeline.gs-env-checkpoint", LIGHT,
                "--pipeline.no-update-nerf", "True",
                "--save-only-latest-checkpoint", "True",
                "--max-num-iterations", str(2320 + args.iters),
                "--steps-per-save", "10",
                "--steps-per-eval-image", "100000",
                "--steps-per-eval-batch", "100000",
                "--steps-per-eval-all-images", "100000",
                "instant-ngp-data", "--data", "data/instant-ngp/head_in_staircase_v2_rotated",
                "--load-mask", "True"]
    import runpy
    runpy.run_path("nerfstudio/scripts/train.py", run_name="__main__")


if __name__ == "__main__":
    main()
