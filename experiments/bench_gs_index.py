"""Before/after table for the conservative angular candidate index.

Same rays for both backends: surface-like origins (radius ~0.15 GL) and
cosine-hemisphere directions (the training distribution).  Reports RGB and
origin/direction VJP errors, candidate-count median/P99, peak memory and
forward / forward+backward time.

Run:
    /d/anaconda/envs/nerfemitter/python.exe -u experiments/bench_gs_index.py
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, r"D:/projPaperNew")
import torch

from gs_env import GaussianEnv, QueryConfig, query, query_indexed
from gs_env.angular import AngularIndex

CKPT = "D:/projPaperNew/results/head_env_192.pt"
R_SHELL = 10.0
B_ORIGIN = 0.25
OUT = "D:/projPaperNew/results/bench_gs_index.json"


def make_rays(m, device="cuda", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    n = torch.randn(m, 3, device=device, generator=g)
    n /= n.norm(dim=1, keepdim=True)
    o = n * 0.12
    # cosine hemisphere around n
    u1 = torch.rand(m, 1, device=device, generator=g)
    u2 = torch.rand(m, 1, device=device, generator=g)
    r = torch.sqrt(u1); a = 2 * torch.pi * u2
    up = torch.where(n[:, 2:3].abs() < 0.999,
                     torch.tensor([0., 0., 1.], device=device),
                     torch.tensor([1., 0., 0.], device=device))
    t = torch.cross(up, n); t /= t.norm(dim=1, keepdim=True)
    b = torch.cross(n, t)
    loc = torch.cat([r * torch.cos(a), r * torch.sin(a), torch.sqrt(1 - u1)], -1)
    d = loc[:, 0:1] * t + loc[:, 1:2] * b + loc[:, 2:3] * n
    d /= d.norm(dim=1, keepdim=True)
    return o, d


def main():
    ck = torch.load(CKPT, weights_only=False)
    env = GaussianEnv(*(ck[k].cuda() for k in
                        ("centers", "scales", "quats", "opacities", "sh")))
    index = AngularIndex(env, (0.0, 0.0, 0.0), R_SHELL, B_ORIGIN, support="sigma3")
    cfg_bf = QueryConfig(max_depth=8, support="sigma3", chunk_size=128, fast_topk=True)
    cfg_ix = QueryConfig(max_depth=8, support="sigma3", chunk_size=128,
                         fast_topk=True, candidate_k=256)
    out = {}

    # candidate counts on a large batch
    o, d = make_rays(131072)
    _, _, cnt, fb = index.select(o, d, 256)
    out["candidate_counts"] = {
        "median": float(cnt.median()), "p99": float(torch.quantile(cnt.float(), 0.99)),
        "mean": float(cnt.float().mean()), "max": int(cnt.max()),
        "fallback_fraction": float(fb.float().mean())}

    # correctness on 4096 rays
    o, d = make_rays(4096)
    with torch.no_grad():
        L_bf = query(env, o, d, cfg=cfg_bf)
        L_ix = query_indexed(env, o, d, index, cfg=cfg_ix)
    out["rgb"] = {"max_abs": float((L_bf - L_ix).abs().max()),
                  "mean_abs": float((L_bf - L_ix).abs().mean())}
    o1 = o.clone().requires_grad_(True); d1 = d.clone().requires_grad_(True)
    o2 = o.clone().requires_grad_(True); d2 = d.clone().requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    L1 = query(env, o1, d1, cfg=cfg_bf); g1 = torch.autograd.grad(L1.sum(), (o1, d1))
    torch.cuda.synchronize()
    mem_bf = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    L2 = query_indexed(env, o2, d2, index, cfg=cfg_ix); g2 = torch.autograd.grad(L2.sum(), (o2, d2))
    torch.cuda.synchronize()
    mem_ix = torch.cuda.max_memory_allocated() / 1e9
    out["grad"] = {
        "o_max_abs": float((g1[0] - g2[0]).abs().max()),
        "d_max_abs": float((g1[1] - g2[1]).abs().max()),
        "o_rel": float((g1[0] - g2[0]).norm() / g1[0].norm().clamp_min(1e-12)),
        "d_rel": float((g1[1] - g2[1]).norm() / g1[1].norm().clamp_min(1e-12))}
    out["peak_memory_gb"] = {"bruteforce": mem_bf, "indexed": mem_ix}

    # timing: forward at 4096 and 16384, fwd+bwd at 4096
    def time_fwd(fn, o, d, n=3):
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(n):
            with torch.no_grad():
                fn(o, d)
        torch.cuda.synchronize(); return (time.time() - t0) / n

    def time_fwdbwd(fn, o, d, n=3):
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(n):
            oo = o.clone().requires_grad_(True); dd = d.clone().requires_grad_(True)
            L = fn(oo, dd); torch.autograd.grad(L.sum(), (oo, dd))
        torch.cuda.synchronize(); return (time.time() - t0) / n

    bf = lambda oo, dd: query(env, oo, dd, cfg=cfg_bf)
    ix = lambda oo, dd: query_indexed(env, oo, dd, index, cfg=cfg_ix)
    t = {}
    for m in (4096, 16384):
        o, d = make_rays(m)
        t[f"fwd_{m}"] = {"bruteforce": time_fwd(bf, o, d),
                         "indexed": time_fwd(ix, o, d)}
    o, d = make_rays(4096)
    t["fwdbwd_4096"] = {"bruteforce": time_fwdbwd(bf, o, d),
                        "indexed": time_fwdbwd(ix, o, d)}
    out["time_s"] = t
    print(json.dumps(out, indent=2))
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
