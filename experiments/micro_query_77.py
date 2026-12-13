"""§4.77 microbenchmark: time the GS environment query op on a captured real
batch from the Teapot 0.5-stage training step.

Forward and forward+backward device times are measured with CUDA
synchronisation; the per-step query cost is estimated as per-ray time x the
ray count recorded in the training log (q_rays), to compare with the
uninstrumented render/backward wall times.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
CAP = r"D:/projPaperNew/results/teapot_prof77/capture"
OUT = r"D:/projPaperNew/results/teapot_prof77"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from emitters.gs_env_op import gs_env_op
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    env = pipeline.sdf_scene.environment()
    import mitsuba as mi
    rays = torch.load(r"D:/projPaperNew/results/real_rays_diag.pt", map_location="cpu")
    o_np = rays["o"].numpy().astype(np.float32).T   # saved as (N,3); op wants (3,N)
    d_np = rays["d"].numpy().astype(np.float32).T
    o = mi.TensorXf(o_np); d = mi.TensorXf(d_np)
    N = o_np.shape[1]
    print("captured N", N, flush=True)
    rep = {"N": int(N)}
    # scaling: fixed overhead + per-ray slope
    import drjit as dr
    for frac in (0.125, 0.25, 1.0):
        n = max(1024, int(N * frac))
        o_s = mi.TensorXf(np.ascontiguousarray(o_np[:, :n])); d_s = mi.TensorXf(np.ascontiguousarray(d_np[:, :n]))
        with torch.no_grad():
            for _ in range(2):
                gs_env_op(o_s, d_s, env.gs_env, env.gs_cfg, env.gs_index)
            torch.cuda.synchronize()
        ts = []
        for _ in range(args.reps):
            torch.cuda.synchronize(); t0 = time.time()
            gs_env_op(o_s, d_s, env.gs_env, env.gs_cfg, env.gs_index)
            torch.cuda.synchronize(); ts.append(time.time() - t0)
        med = float(np.median(ts))
        rep[f"n{n}"] = {"median_s": med, "reps": [round(x, 3) for x in ts],
                        "ms_per_Mray": med / (n / 1e6) * 1e3}
        print("N %9d  median %.3f s  (%.1f ms/Mray) reps %s" % (
            n, med, med / (n / 1e6) * 1e3, [round(x, 2) for x in ts]), flush=True)
    # backward at the full N
    try:
        o2 = mi.TensorXf(np.ascontiguousarray(o_np)); d2 = mi.TensorXf(np.ascontiguousarray(d_np))
        dr.enable_grad(o2); dr.enable_grad(d2)
        torch.cuda.synchronize(); t0 = time.time()
        r2 = gs_env_op(o2, d2, env.gs_env, env.gs_cfg, env.gs_index)
        loss = dr.sum(r2)
        torch.cuda.synchronize(); t1 = time.time()
        dr.backward(loss)
        torch.cuda.synchronize(); t2 = time.time()
        rep["fwd_bwd_s"] = (t2 - t0)
        rep["bwd_s"] = (t2 - t1)
        print("forward+backward %.3f s (backward approx %.3f s)" % (t2 - t0, t2 - t1), flush=True)
    except Exception as e:
        rep["bwd_error"] = repr(e)[:200]
        print("backward timing failed:", repr(e)[:200], flush=True)
    json.dump(rep, open(os.path.join(OUT, "query_bench.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
