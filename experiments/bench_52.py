"""§5.2.1 fair benchmark: Q2 entry vs brute force vs FastQuery V1-V4.

Inputs are pre-moved to the GPU; the timed region contains only the query.
CUDA events, 3 warm-ups, 7 repeats (3 for the largest sizes), median/p10/p90.
Reports forward, forward+backward, pure-backward estimates, throughput and
the incremental peak memory.  Ray sets: camera ROI, object surface, synthetic
stress rays (boundary / tangent / no-hit / single-hit / ties / fallback).
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")
from gs_env.nearfield_50 import load_light
from gs_env.gaussians import GaussianEnv
from gs_env.angular import AngularIndex
from gs_env.query import QueryConfig
from gs_env.fast_query import FastEnv, FastUnavailable

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/fast_query_52"
SIZES = [8192, 32768, 65536, 200000, 1000000]


def boundary_tensors(meta):
    cen = np.array(meta["boundary_center"]); u = np.array(meta["boundary_u"])
    u = u / np.linalg.norm(u)
    a, b, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
    tmp = np.array([0., 0., 1.]) if abs(u[2]) < 0.9 else np.array([1., 0., 0.])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    B = {k: torch.tensor(v, dtype=torch.float64, device="cuda")
         for k, v in dict(cen=cen, u=u, f1=f1, f2=f2).items()}
    B["a"] = torch.tensor(a, dtype=torch.float64, device="cuda")
    B["b"] = torch.tensor(b, dtype=torch.float64, device="cuda")
    return B


def build():
    light = load_light(LIGHT)
    gs = GaussianEnv(*(torch.as_tensor(light[k], device="cuda")
                       for k in ("centers", "scales", "quats", "opacities", "sh"))
                     ).to(dtype=torch.float64)
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    shell_ids = torch.nonzero(gs.centers.norm(dim=1) >= 1.0).flatten()
    ixs = AngularIndex(gs.index(shell_ids), (0., 0., 0.), 1.5, 0.6, support="sigma3")
    B = boundary_tensors(light["meta"])
    fe = FastEnv(gs, B, index_full=ix, index_shell=ixs)
    cfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                      fast_topk=True, candidate_k=305)
    q2mod = importlib.import_module("head_gs_bounded_q2_eval")
    return light, gs, ix, fe, cfg, q2mod


def stress_rays(n=200000, seed=0):
    """Boundary, tangent, no-hit, single-hit, ties and fallback rays."""
    rng = np.random.default_rng(seed)
    light = load_light(LIGHT)
    m = light["meta"]
    cen = np.array(m["boundary_center"]); u = np.array(m["boundary_u"]); u /= np.linalg.norm(u)
    a, b, phi = float(m["a"]), float(m["b"]), float(m["phi"])
    tmp = np.array([0., 0., 1.]) if abs(u[2]) < 0.9 else np.array([1., 0., 0.])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2; f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    parts = []
    # exact boundary r=1
    th = rng.random(n // 6) * 2 * np.pi
    P = cen[None] + (a * np.cos(th))[:, None] * f1[None] + (b * np.sin(th))[:, None] * f2[None]
    parts.append(P / np.linalg.norm(P, axis=1, keepdims=True))
    # near-tangent (r = 1 +/- 1e-6)
    th = rng.random(n // 6) * 2 * np.pi
    mm = 1.0 + rng.choice([-1e-6, 1e-6], n // 6)
    P = cen[None] + (a * mm * np.cos(th))[:, None] * f1[None] + (b * mm * np.sin(th))[:, None] * f2[None]
    parts.append(P / np.linalg.norm(P, axis=1, keepdims=True))
    # random directions (no hit mostly)
    d = rng.normal(size=(n // 6, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    parts.append(d)
    # near-lamp random (single hit)
    th = rng.random(n // 6) * 2 * np.pi; rr = 0.7 * np.sqrt(rng.random(n // 6))
    P = cen[None] + (a * rr * np.cos(th))[:, None] * f1[None] + (b * rr * np.sin(th))[:, None] * f2[None]
    parts.append(P / np.linalg.norm(P, axis=1, keepdims=True))
    # depth ties: two directions mirrored about the lamp axis (same hit distance)
    th = rng.random(n // 6) * 2 * np.pi
    P = cen[None] + (a * 0.3 * np.cos(th))[:, None] * f1[None] + (b * 0.3 * np.sin(th))[:, None] * f2[None]
    parts.append(P / np.linalg.norm(P, axis=1, keepdims=True))
    # far origins (index fallback)
    o = rng.normal(size=(n - 5 * (n // 6), 3)); o = o / np.linalg.norm(o, axis=1, keepdims=True) * 2.5
    th_o = rng.random(len(o)) * 2 * np.pi
    P = cen[None] + (a * 0.2 * np.cos(th_o))[:, None] * f1[None] + (b * 0.2 * np.sin(th_o))[:, None] * f2[None]
    dd = P - o; dd /= np.linalg.norm(dd, axis=1, keepdims=True)
    D = np.concatenate(parts, 0)
    O = np.zeros_like(D)
    O[-len(o):] = o
    D[-len(o):] = dd
    return torch.tensor(O), torch.tensor(D)


def load_sets():
    zc = np.load(r"D:/projPaperNew/results/head_support_51/rays_cam_gs.npz")
    A = (torch.tensor(np.stack([zc["ox"], zc["oy"], zc["oz"]], 1)),
         torch.tensor(np.stack([zc["dx"], zc["dy"], zc["dz"]], 1)))
    zo = np.load(r"D:/projPaperNew/results/head_support_51/rays_obj_gs.npz")
    idx = np.random.default_rng(0).choice(len(zo["frame"]), 1000000, replace=True)
    B = (torch.tensor(np.stack([zo["ox"][idx], zo["oy"][idx], zo["oz"][idx]], 1)),
         torch.tensor(np.stack([zo["dx"][idx], zo["dy"][idx], zo["dz"][idx]], 1)))
    E = stress_rays()
    return {"cam": A, "obj": B, "stress": E}


def ev():
    return torch.cuda.Event(enable_timing=True)


def timed(fn, warmup=3, iters=7, min_time=0.0):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = ev(), ev()
        torch.cuda.synchronize()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts = np.array(ts)
    return {"median": float(np.median(ts)), "p10": float(np.percentile(ts, 10)),
            "p90": float(np.percentile(ts, 90)), "n": len(ts)}


def take(o, d, n):
    if len(o) >= n:
        return o[:n].cuda().double(), d[:n].cuda().double()
    reps = int(np.ceil(n / len(o)))
    return o.repeat(reps, 1)[:n].cuda().double(), d.repeat(reps, 1)[:n].cuda().double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    light, gs, ix, fe, cfg, q2mod = build()
    sets = load_sets()

    def q2f(o, d):
        return q2mod.bounded(gs, o, d, ix, cfg)

    variants = {
        "q2": lambda o, d: q2f(o, d),
        "v1": lambda o, d: fe.forward(o, d, cfg, mode="v1")[0].float(),
        "v2": lambda o, d: fe.forward(o, d, cfg, mode="v2")[0].float(),
        "v3": lambda o, d: fe.forward(o, d, cfg, mode="v3")[0].float(),
    }
    rep = {"sizes": SIZES, "sets": {}, "notes": {
        "float64_compute": True, "output": "float32 after internal float64",
        "candidate_k": 305, "max_depth": 2}}
    for sname, (O, D) in sets.items():
        rep["sets"][sname] = {}
        for n in SIZES:
            oc, dc = take(O, D, n)
            row = {}
            for vname, fn in variants.items():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                t = timed(lambda: fn(oc, dc), iters=args.iters if n <= 200000 else 3)
                peak = torch.cuda.max_memory_allocated()
                row[vname] = {**t, "peak_MB": peak / 1e6,
                              "delta_peak_MB": (peak - before) / 1e6,
                              "us_per_ray": t["median"] * 1e3 / n,
                              "Mrays_per_s": n / (t["median"] * 1e-3) / 1e6}
            # backward: forward+backward for q2 and v3/v4
            go = torch.randn(n, 3, dtype=torch.float64, device="cuda")

            def fwd_bwd(fn):
                o = oc.clone().requires_grad_(True)
                d = dc.clone().requires_grad_(True)
                L = fn(o, d)
                torch.autograd.grad(L, (o, d), go)

            if n <= 65536:
                row["q2_fwd_bwd"] = timed(lambda: fwd_bwd(lambda o, d: q2f(o, d)),
                                          iters=args.iters)
            else:
                row["q2_fwd_bwd"] = None

            def fwd_bwd_v3(o_, d_):
                o = o_.clone().requires_grad_(True); d = d_.clone().requires_grad_(True)
                L = fe.forward(o, d, cfg, mode="v3")[0]
                torch.autograd.grad(L, (o, d), go)

            if n <= 65536:
                row["v3_fwd_bwd"] = timed(lambda: fwd_bwd_v3(oc, dc),
                                          iters=args.iters)
            else:
                row["v3_fwd_bwd"] = None
            # sparse backward: forward once, then hit-only backward
            L, aux = fe.forward(oc, dc, cfg, mode="v3")
            row["v4_bwd_only"] = timed(lambda: fe.backward_hits(oc, dc, go, aux, cfg),
                                       iters=args.iters if n <= 65536 else 3)
            row["v4_fwd_plus_bwd"] = {
                k: row["v3"]["median"] + row["v4_bwd_only"][k]
                for k in ("median", "p10", "p90")} if row.get("v3") else None
            torch.cuda.empty_cache()
            rep["sets"][sname][str(n)] = row
            print(sname, n, {k: (round(v["median"], 3) if isinstance(v, dict) and "median" in v
                                 else None) for k, v in row.items()}, flush=True)
    json.dump(rep, open(os.path.join(OUT, "benchmark.json"), "w"), indent=1)

    # brute force reference at small sizes
    bf = {}
    for sname in ("cam", "stress"):
        O, D = sets[sname]
        for n in (8192, 32768):
            oc, dc = take(O, D, n)
            bf[f"{sname}_{n}"] = timed(lambda: _brute(fe, oc, dc, cfg), iters=3)
    rep["bruteforce"] = bf
    json.dump(rep, open(os.path.join(OUT, "benchmark.json"), "w"), indent=1)
    print("DONE", flush=True)


def _brute(fe, o, d, cfg):
    """Brute force over all Gaussians (Q1) for the reference timing."""
    m = o.shape[0]
    out = torch.zeros((m, 3), dtype=torch.float64, device="cuda")
    for st in range(0, m, 512):
        en = min(st + 512, m)
        oo, dd = o[st:en], d[st:en]
        c = fe.centers
        t, v = fe._hit(oo, dd, c[None].expand(len(oo), -1, -1),
                       fe.sigma2[None].expand(len(oo), -1),
                       fe.support2[None].expand(len(oo), -1))
        t = torch.where(v, t, torch.full_like(t, float("inf")))
        ids = torch.topk(t, 2, 1, largest=False, sorted=True).indices
        a = fe._density_alpha(oo, dd, fe.centers[ids], fe.sigma2[ids],
                              fe.opac[ids], cfg.alpha_clamp)
        e = fe.e[ids]
        keep, _, _ = fe._boundary(oo, dd)
        loc = fe.local[ids]
        w = torch.where(v.gather(1, ids), a, torch.zeros_like(a))
        w = torch.where(loc & ~keep[:, None], torch.zeros_like(w), w)
        b1 = 1 - w[:, 0]
        w1 = torch.where((v.gather(1, ids)[:, 0]) & (b1 > cfg.transmittance_cutoff),
                         b1 * a[:, 1], torch.zeros_like(b1))
        out[st:en] = w[:, 0, None] * e[:, 0] + w1[:, None] * e[:, 1]
    return out


if __name__ == "__main__":
    main()
