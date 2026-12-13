"""§5.3.0C precision: P0 f64 / P2 all-f32 / P3-corrected (f64 select + f32 compose).

P0  Q2/V3 operator in float64 (reference)
P2  the whole query in float32 (selection and composition)
P3c the float64 selection (ids, validity, ellipse keep) with float32
    density/alpha/emission composition of the two selected hits only

Ray classes: continuous camera/object, exact ellipse boundary, tangency, ties
and far-origin fallback.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, load_sets, stress_rays, take

OUT = r"D:/projPaperNew/results/shell_query_53"


def compose32(fe, o, d, ids, valid, keep, is_local, cfg):
    o32 = o.float(); d32 = d.float()
    c = fe.centers[ids].float(); s2 = fe.sigma2[ids].float()
    op = fe.opac[ids].float(); e = fe.e[ids].float()
    v = o32[:, None, :] - c
    a = (d32 * d32).sum(-1)[:, None]
    b = (v * d32[:, None, :]).sum(-1)
    tp = -b / torch.clamp(a, min=1e-30)
    p = v + tp[..., None] * d32[:, None, :]
    dens = torch.exp(-0.5 * (p * p).sum(-1) / s2)
    alpha = torch.clamp(op * dens, max=cfg.alpha_clamp)
    w = torch.where(valid, alpha, torch.zeros_like(alpha))
    w = torch.where(is_local & ~keep[:, None], torch.zeros_like(w), w)
    b1 = 1 - torch.where(valid[:, 0], alpha[:, 0], torch.zeros_like(alpha[:, 0]))
    w1 = torch.where(valid[:, 0] & (b1 > cfg.transmittance_cutoff) & valid[:, 1],
                     b1 * alpha[:, 1], torch.zeros_like(b1))
    w1 = torch.where(is_local[:, 1] & ~keep, torch.zeros_like(w1), w1)
    return w[:, 0, None] * e[:, 0] + w1[:, None] * e[:, 1]


def stats(a, b):
    d = a - b
    return {"rel_l1": float(d.abs().sum() / max(float(b.abs().sum()), 1e-12)),
            "max_abs": float(d.abs().max()),
            "mean_abs": float(d.abs().mean()),
            "zero_flip": float(((a.max(-1).values <= 0) != (b.max(-1).values <= 0)).float().mean())}


def main():
    light, gs, ix, fe, cfg, q2mod = build()
    sets = load_sets()
    so, sd = stress_rays(65536, seed=21)
    classes = {"continuous_obj": take(*sets["obj"], 65536),
               "continuous_cam": take(*sets["cam"], 16384),
               "boundary_tangent_ties": take(so, sd, 65536)}
    rep = {}
    for name, (O, D) in classes.items():
        Oc = O.cuda().double(); Dc = D.cuda().double()
        L1, aux = fe.forward(Oc, Dc, cfg, mode="v3")
        L3 = compose32(fe, Oc, Dc, aux["ids"], aux["valid"], aux["keep"],
                       aux["local"], cfg)
        # float32 input through the same float64 operator (native interface)
        L2, aux2 = fe.forward(Oc.float(), Dc.float(), cfg, mode="v3")
        rec = {"n": int(len(Oc)),
               "p3c_vs_p0": stats(L3, L1.float()),
               "f32input_vs_p0": stats(L2.float(), L1.float()),
               "f32input_id0_agree": float((aux2["ids"][:, 0] == aux["ids"][:, 0]).double().mean()),
               "f32input_id1_agree": float((aux2["ids"][:, 1] == aux["ids"][:, 1]).double().mean())}
        rep[name] = rec
        print(name, json.dumps(rec), flush=True)
    json.dump(rep, open(os.path.join(OUT, "precision.json"), "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
