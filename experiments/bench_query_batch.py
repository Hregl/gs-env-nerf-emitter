"""§2.62: batch-size replay of the 192,000 training rays through the GS query.

Same ray set, same query configuration, only the per-call batch size changes
(the query chunks internally at cfg.chunk_size).  Reports the total device
time, calls, us/ray, and verifies the radiance against the 400-ray baseline.

Run under torch.no_grad and stream outputs to CPU: the earlier version kept
the autograd graph of every call alive (env parameters require grad), which
grew without bound over the 480 calls and got the process killed.
"""
import json
import os
import time

import torch

ROOT = r"D:/projPaperNew/results"
ENV_PT = ROOT + "/head_env_final_near.pt"
RAYS = ROOT + "/real_rays_diag.pt"
N_TOTAL = 192_000
BATCHES = (400, 800, 1600, 3200, 6400)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    from gs_env import GaussianEnv, QueryConfig, query
    d = torch.load(ENV_PT, map_location="cpu", weights_only=False)
    env = GaussianEnv(d["centers"], d["scales"], d["quats"], d["opacities"], d["sh"])
    rays = torch.load(RAYS, map_location="cpu")
    o0, d0 = rays["o"].float(), rays["d"].float()
    n0 = o0.shape[0]
    rep = (N_TOTAL + n0 - 1) // n0
    o = torch.cat([o0] * rep, 0)[:N_TOTAL].to(DEV).double()
    dd = torch.cat([d0] * rep, 0)[:N_TOTAL].to(DEV).double()
    cfg = QueryConfig(max_depth=16, support="icosphere", chunk_size=256)
    # chunk_size is fixed across arms: the query's (m, N) intermediates with
    # N=17.7k Gaussians in float64 reach the 16 GB limit at chunk 1024 and
    # the driver spills to shared memory (the earlier run stalled at batch
    # 800).  Holding the inner chunk fixed isolates the per-call cost.

    out = {"n_rays": N_TOTAL, "ray_source": RAYS, "chunk_size": cfg.chunk_size,
           "runs": {}}
    ref = None
    for bs in BATCHES:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vals = []
        with torch.no_grad():
            for s in range(0, N_TOTAL, bs):
                vals.append(query(env, o[s:s + bs], dd[s:s + bs], cfg=cfg)
                            .detach().to("cpu"))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        L = torch.cat(vals, 0)
        del vals
        torch.cuda.empty_cache()
        if ref is None:
            ref = L
            diff = 0.0
        else:
            diff = float((L - ref).abs().max())
        out["runs"][str(bs)] = {"calls": (N_TOTAL + bs - 1) // bs,
                                "total_s": dt, "us_per_ray": dt / N_TOTAL * 1e6,
                                "max_abs_diff_vs_first": diff}
        print(f"batch {bs}: {dt:.2f} s, {dt / N_TOTAL * 1e6:.1f} us/ray, "
              f"calls {(N_TOTAL + bs - 1) // bs}, max diff {diff:.2e}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "query_batch_bench.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
