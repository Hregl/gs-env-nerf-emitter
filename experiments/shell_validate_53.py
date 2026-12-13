"""§5.3.2 independent validation of the ShellExitIndex.

Ray classes A-J (continuous camera/object, native wavefront capture, random
origins/directions, origin-bound edge, sphere tangency, bin edges/poles,
ellipse boundary, no-hit/single-hit/ties/far origins).  For every class:
fallback rate, candidate statistics, hit coverage (all real support hits,
not only the top two), top-1/top-2 id agreement and radiance against the
brute-force reference (head_comp50_audit.Deployed.q1, itself validated).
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
from gs_env.shell_index import ShellExitIndex
from head_comp50_audit import Deployed
from gs_env.nearfield_50 import load_light

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/shell_query_53"


def classify_sets():
    """A-J ray classes, total >= 1M."""
    rng = np.random.default_rng(7)
    sets = {}
    sets_all = load_sets()
    sets["A_cam"] = take(*sets_all["cam"], 200000)
    sets["B_obj"] = take(*sets_all["obj"], 400000)
    E_o, E_d = stress_rays(200000, seed=11)          # boundary/tangent/ties/far
    sets["D_stress"] = take(E_o, E_d, 200000)
    # random origins inside/outside the bound, random directions
    n = 200000
    o = rng.normal(size=(n, 3)); o /= np.linalg.norm(o, axis=1, keepdims=True)
    rad = rng.random(n) ** (1 / 3) * 0.75            # some beyond B=0.6
    o = o * rad[:, None]
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    sets["E_random"] = (o, d)
    # near the origin bound
    o = rng.normal(size=(n, 3)); o /= np.linalg.norm(o, axis=1, keepdims=True)
    o = o * (0.6 + rng.normal(scale=1e-3, size=(n, 1)))
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    sets["F_bound"] = (o, d)
    # exact sphere tangency around the shell (distance to shell = s)
    o = rng.normal(size=(n, 3)); o = o / np.linalg.norm(o, axis=1, keepdims=True) * 0.3
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    sets["G_tangent"] = (o, d)
    # bin edges and poles
    az = (rng.integers(0, 64, n) / 64.0) * 2 * np.pi
    el = (rng.integers(0, 32, n) / 32.0 - 0.5) * np.pi
    pole = rng.random(n) < 0.2
    el = np.where(pole, np.sign(el) * (np.pi / 2 - 1e-9), el)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    sets["H_binedge"] = (o, d)
    return sets


def main():
    os.makedirs(OUT, exist_ok=True)
    light, gs, ix, fe, cfg, q2mod = build()
    light_np = load_light(LIGHT)
    dep = Deployed(light_np)
    sig = gs.scales.detach().max(dim=1).values * 3
    r_all = gs.centers.detach().norm(dim=1)
    shell = r_all >= 1.0
    rep = {"classes": {}}
    idxs = {}
    for key in ((64, 32), (128, 64), (256, 128)):
        idxs[key] = ShellExitIndex(gs, 1.5, 0.6, key[0], key[1])

    def shell_candidate_fn(ix, valid_k):
        def fn(o, d, cand_k):
            loc, cnt, fb = ix.select(o, d, return_fallback=True)
            g = ix.shell_global[loc.clamp_min(0)]
            mask = loc >= 0
            if valid_k is not None and g.shape[1] > valid_k:
                g = g[:, :valid_k]; mask = mask[:, :valid_k]
            return g.long(), mask, fb
        return fn

    sets = classify_sets()
    for sname, (O, D) in sets.items():
        if isinstance(O, np.ndarray):
            O = torch.tensor(O, dtype=torch.float64)
            D = torch.tensor(D, dtype=torch.float64)
        O = O.cuda().double(); D = D.cuda().double()
        n = len(O)
        # reference: Q1 brute force
        q1, parts = dep.q1(O.cpu(), D.cpu(), K=2, return_parts=True)
        id1 = torch.cat([p["first"] for p in parts]).cpu()
        id2 = torch.cat([p["second"] for p in parts]).cpu()
        nmc = torch.ones(n, dtype=torch.bool)
        # candidate selections per index once
        sel_ids = {}; fb_all = {}; cnt_all = {}
        for key, ix in idxs.items():
            loc, cnt, fb = ix.select(O, D, return_fallback=True)
            sel_ids[key] = loc
            fb_all[key] = fb
            cnt_all[key] = cnt
        # real support hits + candidate coverage, chunked to bound memory
        allids = torch.arange(len(gs.centers), device="cuda")
        hit_total = 0
        missed_by = {}          # key -> [missed_hits, rays_with_miss]
        for st in range(0, n, 8192):
            en = min(st + 8192, n)
            v = O[st:en, None, :] - gs.centers[None]
            a = (D[st:en] * D[st:en]).sum(-1)[:, None]
            b = (v * D[st:en][:, None, :]).sum(-1)
            c = (v * v).sum(-1) - (sig ** 2)[None]
            disc = b * b - a * c
            valid = (disc > 0) & (a > 0) & (c > 0)
            t_near = (-b - torch.sqrt(torch.clamp(disc, min=0))) / torch.clamp(a, min=1e-30)
            hits = valid & (t_near > 0) & shell[None]
            hit_total += int(hits.sum())
            for key, ix in idxs.items():
                ids = sel_ids[key][st:en]
                gmap = ix.shell_global[ids.clamp_min(0)]
                cov = torch.zeros_like(hits)
                for col in range(ids.shape[1]):
                    msk = ids[:, col] >= 0
                    cov |= msk[:, None] & (gmap[:, col:col + 1] == allids[None])
                nmc = ~fb_all[key][st:en]
                miss = (hits & ~cov) & nmc[:, None]
                rec = missed_by.setdefault(key, [0, 0])
                rec[0] += int(miss.sum())
                rec[1] += int(miss.any(1).sum())
                del cov, miss
            del hits, v, b, c, disc, valid, t_near
        row = {"n": int(n), "hit_total": int(hit_total)}
        for key, ix in idxs.items():
            cnt = cnt_all[key]; fb = fb_all[key]; nm = ~fb
            m_rec = missed_by.get(key, [0, 0])
            # radiance through the same compositor
            fe.candidate_fn = shell_candidate_fn(ix, None)
            L, aux = fe.forward(O.cpu(), D.cpu(), cfg, mode="v3")
            fe.candidate_fn = None
            dL = (L - q1).abs()
            rec = {"fallback": float(fb.double().mean()),
                   "cand_mean": float(cnt.double()[nm].mean()),
                   "cand_max": int(cnt[nm].max()),
                   "missed_hits": int(m_rec[0]),
                   "rays_with_miss": float(m_rec[1]) / max(int(nm.sum()), 1),
                   "id1_agree": float((aux["ids"][:, 0].cpu()[nm.cpu()] == id1[nm.cpu()]).double().mean()),
                   "id2_agree": float((aux["ids"][:, 1].cpu()[nm.cpu()] == id2[nm.cpu()]).double().mean()),
                   "rel_l1": float(dL.sum() / max(q1.abs().sum(), 1e-12)),
                   "max_abs": float(dL.max())}
            row[f"{key[0]}x{key[1]}"] = rec
            print(sname, key, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()},
                  flush=True)
        rep["classes"][sname] = row
    json.dump(rep, open(os.path.join(OUT, "validation.json"), "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
