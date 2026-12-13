"""§5.2.7 precision study: float64 / float32 / mixed against the Q2 float64.

P0 = Q2 entry (float64 compute, float32 output)
P1 = FastQuery V3 float64
P2 = FastQuery V3 all-float32
P3 = mixed: intersection/order/boundary float64, density/composition float32

Ray sets: continuous camera/object rays (the §5.1 sets) and a boundary stress
subset.  Reports hit-ID agreement, radiance errors, zero-flip and outlier
fractions, and gradient agreement.
"""
import importlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import boundary_tensors, build, load_sets, stress_rays, take
from gs_env.query import QueryConfig

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/fast_query_52"


def f32_state(fe):
    return {"centers": fe.centers.float(), "sigma2": fe.sigma2.float(),
            "support2": fe.support2.float(), "opac": fe.opac.float(),
            "e": fe.e.float(), "local": fe.local,
            "boundary": {k: v.float() for k, v in fe.boundary.items()}}


def forward_v3_precision(fe, o, d, cfg, precision, st32=None):
    """V3 with a precision mode: 'f64', 'f32', 'mixed'."""
    if precision == "f64":
        L, aux = fe.forward(o, d, cfg, mode="v3")
        return L.float(), aux
    if st32 is None:
        st32 = f32_state(fe)
    if precision == "f32":
        o32 = o.cuda().float(); d32 = d.cuda().float()
        keep, pos, r = _boundary32(st32["boundary"], o32, d32)
        gidx, mask, fb = fe._candidates_split(o32.double(), d32.double(), cfg.candidate_k)
        c = st32["centers"][gidx]; s2 = st32["sigma2"][gidx]; sup2 = st32["support2"][gidx]
        t_f, v_f = _hit32(o32, d32, c, s2, sup2); v_f = v_f & mask
        near = fe.near_ids[None].expand(o32.shape[0], -1)
        t_n, v_n = _hit32(o32, d32, st32["centers"][near], st32["sigma2"][near],
                          st32["support2"][near])
        gsel, vsel = _top2_merge32(t_f, gidx, v_f, t_n, v_n, near)
        L = _compose32(o32, d32, st32, gsel, vsel, keep, fe.local[gsel], cfg)
        aux = {"ids": gsel, "valid": vsel, "keep": keep, "local": fe.local[gsel]}
        return L.float(), aux
    # mixed: selection in float64, density/composition in float32
    L64, aux = fe.forward(o, d, cfg, mode="v3")
    ids = aux["ids"]; valid = aux["valid"]
    o32 = o.cuda().float(); d32 = d.cuda().float()
    keep, pos, r = _boundary32(st32["boundary"], o32, d32)
    L = _compose32(o32, d32, st32, ids, valid, keep, fe.local[ids], cfg)
    return L.float(), aux


def _boundary32(B, o, d):
    du = d @ B["u"]
    denom = torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
    t = ((B["cen"][None] - o) @ B["u"]) / denom
    x = o + t[:, None] * d
    dx = x - B["cen"][None]
    X = dx @ B["f1"]; Y = dx @ B["f2"]
    r2 = (X / B["a"]) ** 2 + (Y / B["b"]) ** 2
    pos = (du > 1e-6) & (t > 0)
    return ~(pos & (r2 > 1.0)), pos, torch.sqrt(r2.clamp_min(0.0))


def _hit32(o, d, c, s2, sup2):
    v = o[:, None, :] - c
    a = (d * d).sum(-1)[:, None]
    b = (v * d[:, None, :]).sum(-1)
    cc = (v * v).sum(-1) - sup2
    disc = b * b - a * cc
    valid = (disc > 0.0) & (a > 0.0) & (cc > 0.0)
    sq = torch.sqrt(torch.clamp(disc, min=0.0))
    t = (-b - sq) / torch.clamp(a, min=1e-30)
    valid = valid & (t > 0.0)
    return t, valid


def _top2_merge32(t_f, id_f, v_f, t_n, v_n, near_ids):
    tf, of = torch.topk(torch.where(v_f, t_f, torch.full_like(t_f, float("inf"))), 2, 1,
                        largest=False, sorted=True)
    tn, on = torch.topk(torch.where(v_n, t_n, torch.full_like(t_n, float("inf"))), 2, 1,
                        largest=False, sorted=True)
    ids = torch.cat([id_f.gather(1, of), near_ids.gather(1, on)], 1)
    tt = torch.cat([tf, tn], 1); vv = torch.cat([v_f.gather(1, of), v_n.gather(1, on)], 1)
    tt = torch.where(vv, tt, torch.full_like(tt, float("inf")))
    order = torch.topk(tt, 2, 1, largest=False, sorted=True).indices
    ids = ids.gather(1, order); vv = vv.gather(1, order)
    ids = torch.where(vv, ids, torch.zeros_like(ids))
    return ids, vv


def _compose32(o, d, st, ids, valid, keep, is_local, cfg):
    c = st["centers"][ids]; s2 = st["sigma2"][ids]; op = st["opac"][ids]; e = st["e"][ids]
    v = o[:, None, :] - c
    a = (d * d).sum(-1)[:, None]
    b = (v * d[:, None, :]).sum(-1)
    tp = -b / torch.clamp(a, min=1e-30)
    p = v + tp[..., None] * d[:, None, :]
    dens = torch.exp(-0.5 * (p * p).sum(-1) / s2)
    alpha = torch.clamp(op * dens, max=cfg.alpha_clamp)
    w = torch.where(valid, alpha, torch.zeros_like(alpha))
    w = torch.where(is_local & ~keep[:, None], torch.zeros_like(w), w)
    b1 = 1 - torch.where(valid[:, 0], alpha[:, 0], torch.zeros_like(alpha[:, 0]))
    w1 = torch.where(valid[:, 0] & (b1 > cfg.transmittance_cutoff) & valid[:, 1],
                     b1 * alpha[:, 1], torch.zeros_like(b1))
    w1 = torch.where(is_local[:, 1] & ~keep, torch.zeros_like(w1), w1)
    return w[:, 0, None] * e[:, 0] + w1[:, None] * e[:, 1]


def stats(a, b, name, extra=None):
    d = a - b
    zero_flip = float((((a <= 0) != (b <= 0))).float().mean())
    lum_a = a @ torch.tensor([0.2126, 0.7152, 0.0722], device=a.device)
    lum_b = b @ torch.tensor([0.2126, 0.7152, 0.0722], device=b.device)
    dl = a - b
    out = {"name": name,
           "max_abs": float(d.abs().max()),
           "mean_abs": float(d.abs().mean()),
           "rel_l1": float(d.abs().sum() / max(b.abs().sum(), 1e-12)),
           "zero_flip": zero_flip,
           "outlier_frac": float((dl.abs().max(-1).values > 0.1 * (b.abs().max(-1).values + 1e-9)).float().mean
                                 ()),
           "mean_lum": float(lum_a.mean()), "ref_mean_lum": float(lum_b.mean())}
    if extra:
        out.update(extra)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    light, gs, ix, fe, cfg, q2mod = build()
    st32 = f32_state(fe)
    sets = load_sets()
    O_stress, D_stress = stress_rays(200000, seed=2)
    sets["stress"] = (O_stress, D_stress)
    rep = {"sizes": [8192, 65536, 200000], "sets": {}}
    for sname, (O, D) in sets.items():
        rep["sets"][sname] = {}
        for n in (8192, 65536, 200000):
            oc, dc = take(O, D, n)
            q2 = q2mod.bounded(gs, oc, dc, ix, cfg).detach()
            L1, aux1 = forward_v3_precision(fe, oc.cpu(), dc.cpu(), cfg, "f64", st32)
            L2, aux2 = forward_v3_precision(fe, oc.cpu(), dc.cpu(), cfg, "f32", st32)
            L3, aux3 = forward_v3_precision(fe, oc.cpu(), dc.cpu(), cfg, "mixed", st32)
            id_extra = {"id0_agree_vs_f64": float((aux2["ids"][:, 0] == aux1["ids"][:, 0]).float().mean()),
                        "id1_agree_vs_f64": float((aux2["ids"][:, 1] == aux1["ids"][:, 1]).float().mean())}
            idm = {"id0_agree_vs_f64": float((aux3["ids"][:, 0] == aux1["ids"][:, 0]).float().mean())}
            rep["sets"][sname][str(n)] = {
                "q2_vs_f64": stats(L1, q2, "fastf64_vs_q2"),
                "f32_vs_f64": stats(L2, L1, "f32_vs_f64", id_extra),
                "mixed_vs_f64": stats(L3, L1, "mixed_vs_f64", idm)}
            print(sname, n, "f32 rel", round(rep["sets"][sname][str(n)]["f32_vs_f64"]["rel_l1"], 6),
                  "mixed rel", round(rep["sets"][sname][str(n)]["mixed_vs_f64"]["rel_l1"], 6),
                  flush=True)
    # gradients on 4096 object rays
    O, D = sets["obj"]
    oc, dc = take(O, D, 4096)
    G = torch.randn(4096, 3, dtype=torch.float64, device="cuda")

    def grad_of(fn):
        o = oc.clone().requires_grad_(True); d = dc.clone().requires_grad_(True)
        L = fn(o, d)
        return torch.autograd.grad(L, (o, d), G)

    g0 = grad_of(lambda o, d: q2mod.bounded(gs, o, d, ix, cfg))
    g1 = grad_of(lambda o, d: forward_v3_precision(fe, o.cpu(), d.cpu(), cfg, "f64", st32)[0])
    g2 = grad_of(lambda o, d: forward_v3_precision(fe, o.cpu(), d.cpu(), cfg, "mixed", st32)[0])
    rep["grad"] = {}
    for nm, (x, y) in {"f64_vs_q2_do": (g1[0], g0[0]), "f64_vs_q2_dd": (g1[1], g0[1]),
                       "mixed_vs_q2_do": (g2[0], g0[0]), "mixed_vs_q2_dd": (g2[1], g0[1])}.items():
        den = max(float(y.abs().sum()), 1e-30)
        cos = float((x * y).sum() / (torch.linalg.norm(x) * torch.linalg.norm(y) + 1e-30))
        rep["grad"][nm] = {"rel_l1": float((x - y).abs().sum() / den), "cos": cos,
                           "max": float((x - y).abs().max())}
    json.dump(rep, open(os.path.join(OUT, "precision.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
