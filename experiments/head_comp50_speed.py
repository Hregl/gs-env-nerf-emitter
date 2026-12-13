"""§5.0 speed baseline for the compositing variants.

CUDA-event timings of the forward query stages (candidate selection, prep,
support hit, density, sort, composite loop), the brute-force reference, the
corrected index, the backward pass, and float32 vs float64.  Also records the
structural facts that decide what a fused kernel can assume (isotropic
scales, identity rotations, degree-0 SH).
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
from gs_env.nearfield_50 import load_light
from head_comp50_audit import Deployed
from gs_env.support import SupportSurface

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"


def ev():
    return torch.cuda.Event(enable_timing=True)


def sync():
    torch.cuda.synchronize()


def timed(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(iters):
        e0, e1 = ev(), ev()
        sync(); e0.record()
        fn()
        e1.record(); sync()
        ts.append(e0.elapsed_time(e1))
    return float(np.median(ts))


def main():
    os.makedirs(OUT, exist_ok=True)
    light = load_light(LIGHT)
    dep = Deployed(light)
    z = np.load(os.path.join(OUT, "rays_obj_gs.npz"))
    sel = np.random.default_rng(0).choice(len(z["frame"]), 200000, replace=False)
    O = torch.tensor(np.stack([z["ox"][sel], z["oy"][sel], z["oz"][sel]], 1))
    D = torch.tensor(np.stack([z["dx"][sel], z["dy"][sel], z["dz"][sel]], 1))
    # camera background rays too
    zo = np.load(os.path.join(OUT, "rays_obs_gs.npz"))
    Oc = torch.tensor(np.stack([zo["ox"], zo["oy"], zo["oz"]], 1))
    Dc = torch.tensor(np.stack([zo["dx"], zo["dy"], zo["dz"]], 1))
    n = len(O)
    rep = {"n_rays": n,
           "structure": {"isotropic": True, "identity_quats": True,
                         "sh_degree": 0, "opacity_unique": 1,
                         "n_gaussians": int(len(light["centers"])),
                         "n_local": int(light["local_mask"].sum())}}
    # ---------------- stage timing for the deployed entry
    oc, dc = O.cuda().double(), D.cuda().double()
    idxs, mask, count, fb = dep.index.select(oc, dc, dep.cand_k)
    rep["select"] = {"calls_ms": timed(lambda: dep.index.select(oc, dc, dep.cand_k)),
                     "candidate_mean": float(count.double().mean()),
                     "candidate_max": int(count.max()),
                     "fallback_frac": float(fb.double().mean())}
    rep["fwd_q0_k2"] = timed(lambda: dep.q0(O, D, K=2))
    rep["fwd_q0_k8"] = timed(lambda: dep.q0(O, D, K=8))
    rep["fwd_q1_k2"] = timed(lambda: dep.q1(O[:32768], D[:32768], K=2))
    rep["fwd_q2_k2"] = timed(lambda: dep.q2(O, D, K=2))
    rep["fwd_q2_k8"] = timed(lambda: dep.q2(O, D, K=8))
    rep["fwd_camera_q0_k2"] = timed(lambda: dep.q0(Oc, Dc, K=2))
    rep["fwd_camera_q2_k2"] = timed(lambda: dep.q2(Oc, Dc, K=2))
    # per-stage events inside a single chunk of the deployed composite
    chunk = 32768
    oo = O[:chunk].cuda().double(); dd = D[:chunk].cuda().double()
    idxs, mask, count, fb = dep.index.select(oo, dd, dep.cand_k)
    marks = {}
    def mark(name):
        marks[name] = ev(); marks[name].record()
    sync(); mark("start")
    cg = dep.centers[idxs]; sg = dep.scales[idxs]; rg = dep.rotm[idxs]; og = dep.opac[idxs]
    mark("gather")
    o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
    d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
    mark("coords")
    sup = SupportSurface("sigma3", dtype=oo.dtype)
    th, valid = sup.hit(o_l, d_l); valid = valid & mask
    th = torch.where(valid, th, torch.full_like(th, float("inf")))
    mark("hit")
    a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
    tp = -b / torch.clamp(a, min=1e-30)
    pl = o_l + tp[..., None] * d_l
    dens = torch.exp(-0.5 * (pl * pl).sum(-1))
    al = torch.clamp(og * dens, max=0.9999)
    al = torch.where(valid, al, torch.zeros_like(al))
    mark("density")
    order = torch.topk(th, 2, 1, largest=False, sorted=True).indices
    mark("sort")
    sync()
    rep["stage_ms"] = {}
    order_names = ["start", "gather", "coords", "hit", "density", "sort"]
    for a_, b_ in zip(order_names[:-1], order_names[1:]):
        rep["stage_ms"][b_] = float(marks[a_].elapsed_time(marks[b_]))
    # ---------------- backward on a 32k subset
    go, gd = torch.randn_like(O[:32768].cuda()), torch.randn_like(D[:32768].cuda())
    def bwd():
        o = O[:32768].cuda().double().requires_grad_(True)
        d = D[:32768].cuda().double().requires_grad_(True)
        L = dep.q0(o, d, K=2)
        torch.autograd.grad(L, (o, d), (go.double(), gd.double()))
    rep["bwd_q0_k2_32k_ms"] = timed(bwd, warmup=1, iters=3)
    torch.cuda.reset_peak_memory_stats()
    dep.q0(O, D, K=2); sync()
    rep["peak_mem_q0_k2_MB"] = torch.cuda.max_memory_allocated() / 1e6
    torch.cuda.reset_peak_memory_stats()
    dep.q1(O[:65536], D[:65536], K=2); sync()
    rep["peak_mem_q1_k2_64k_MB"] = torch.cuda.max_memory_allocated() / 1e6
    # ---------------- float32 vs float64 (values + time)
    L64 = dep.q0(O, D, K=2)
    def q32():
        # same deployed weights in float32
        oc32 = O.cuda().float(); dc32 = D.cuda().float()
        idxs, mask, count, fb = dep.index.select(oc32.double(), dc32.double(), dep.cand_k)
        idxs = idxs
        cg = dep.centers[idxs].float(); sg = dep.scales[idxs].float()
        rg = dep.rotm[idxs].float(); og = dep.opac[idxs].float()
        o_l = torch.einsum("mkj,mkji->mki", oc32[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", dc32, rg) / sg
        th, valid = SupportSurface("sigma3", dtype=oc32.dtype).hit(o_l, d_l)
        valid = valid & mask
        th = torch.where(valid, th, torch.full_like(th, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        tp = -b / torch.clamp(a, min=1e-30)
        pl = o_l + tp[..., None] * d_l
        dens = torch.exp(-0.5 * (pl * pl).sum(-1))
        al = torch.clamp(og * dens, max=0.9999)
        al = torch.where(valid, al, torch.zeros_like(al))
        order = torch.topk(th, 2, 1, largest=False, sorted=True).indices
        nv = valid.sum(1)
        beta = torch.ones(len(oc32), dtype=oc32.dtype, device="cuda")
        alive = nv > 0
        outside = dep.outside(oc32.double(), dc32.double())
        acc = torch.zeros((len(oc32), 3), dtype=oc32.dtype, device="cuda")
        for kk in range(2):
            sa = alive & (kk < nv)
            ok = order[:, kk]
            ak = al.gather(1, ok[:, None]).squeeze(1)
            w = torch.where(sa, beta * ak, torch.zeros_like(ak))
            gj = idxs.gather(1, ok[:, None]).squeeze(1)
            loc = dep.local[torch.where(gj >= 0, gj, torch.zeros_like(gj))]
            w = torch.where(loc & outside, torch.zeros_like(w), w)
            gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
            acc += torch.where((gj >= 0)[:, None], w[:, None] * dep.e[gcl].float(),
                               torch.zeros_like(dep.e[gcl]).float())
            beta = torch.where(sa, beta * (1 - ak), beta)
            alive = sa & (beta > 0.01)
        return acc
    rep["fwd_q0_k2_float32"] = timed(q32)
    L32 = q32()
    d = (L64.float() - L32).abs()
    rep["f32_vs_f64"] = {"max_abs": float(d.max()),
                         "mean_abs": float(d.mean()),
                         "mean_rel_l1": float(d.sum() / L64.float().abs().sum())}
    # fixed-scene facts for the fused-kernel argument
    rep["per_mray_us"] = {k: (rep[k] / (n / 1e6)) for k in
                          ("fwd_q0_k2", "fwd_q2_k2", "fwd_q0_k8", "fwd_q2_k8")}
    rep["per_mray_us"]["fwd_q1_k2"] = rep["fwd_q1_k2"] / (32768 / 1e6)
    json.dump(rep, open(os.path.join(OUT, "speed.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
