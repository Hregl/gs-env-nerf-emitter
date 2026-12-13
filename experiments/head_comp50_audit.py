"""§5.0.1 cross-check and §5.0.2 query-operator audit (Q0 / Q1 / Q2).

Q0  the deployed bounded entry (angular index + §4.49 boundary patch),
    imported from tools/head_gs_bounded_eval (monkey-patches query_indexed)
Q1  brute force over all Gaussians, same support / ordering / boundary / depth
Q2  far field from the angular index plus all 13 local Gaussians appended,
    de-duplicated, sorted in the unified frame

Ray sources: the synthetic ellipse probes (§5.0.1) and, when present, the
regenerated §4.65 camera / object ray sets (§5.0.3).  Records candidate-miss
rates, duplicates, fallbacks, hit-ID agreement, radiance errors and the
dL/do, dL/dd comparison.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/tools")
from gs_env import GaussianEnv
from gs_env.angular import AngularIndex
from gs_env.gaussians import quat_to_matrix
from gs_env.nearfield_50 import (C0, W_LUM, composite as np_composite,
                                 ellipse_rays, load_light)
from gs_env.support import SupportSurface

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"


class Deployed:
    """The deployed bounded query, copied from tools/head_gs_bounded_eval."""

    def __init__(self, light_np, dev="cuda"):
        self.dev = dev
        torch.cuda.set_device(0)
        self.gs = GaussianEnv(*(torch.as_tensor(light_np[k], device=dev)
                                for k in ("centers", "scales", "quats",
                                          "opacities", "sh")))
        self.gs = self.gs.to(dtype=torch.float64)
        self.index = AngularIndex(self.gs, (0., 0., 0.), 1.5, 0.6,
                                  support="sigma3")
        meta = light_np["meta"]
        cen = np.array(meta["boundary_center"], np.float64)
        u = np.array(meta["boundary_u"], np.float64)
        u /= np.linalg.norm(u)
        a, b, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
        tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1., 0., 0.])
        e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        f1 = np.cos(phi) * e1 + np.sin(phi) * e2
        f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
        self.B = {k: torch.tensor(v, dtype=torch.float64, device=dev)
                  for k, v in dict(cen=cen, u=u, f1=f1, f2=f2).items()}
        self.a, self.b = a, b
        self.C0 = C0
        self.centers = self.gs.centers.detach()
        self.scales = self.gs.scales.detach()
        self.opac = self.gs.opacities.detach()
        self.e = torch.clamp(0.5 + C0 * self.gs.sh.detach(), min=0)[:, 0, :]
        self.rotm = quat_to_matrix(self.gs.quats.detach())
        self.rad = self.centers.norm(dim=1)
        self.local = self.rad < 1.0
        self.cand_k = min(self.index.k_bin, max(64, self.index.k_req))

    def outside(self, oo, dd):
        B = self.B
        du = dd @ B["u"]
        t = ((B["cen"][None] - oo) @ B["u"]) / torch.where(
            du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
        x = oo + t[:, None] * dd
        dx = x - B["cen"][None]
        X = dx @ B["f1"]; Y = dx @ B["f2"]
        return (du > 1e-6) & (t > 0) & (((X / self.a) ** 2 + (Y / self.b) ** 2) > 1.0)

    # ---------------------------------------------------------------- Q0
    def q0(self, o, d, K=2, chunk=32768, return_parts=False):
        o = o.to(self.dev).double(); d = d.to(self.dev).double()
        out = torch.zeros((len(o), 3), dtype=torch.float64, device=self.dev)
        parts = []
        for st in range(0, len(o), chunk):
            en = min(st + chunk, len(o))
            oo, dd = o[st:en], d[st:en]
            idxs, mask, count, fb = self.index.select(oo, dd, self.cand_k)
            L, aux = self._composite(idxs, mask, oo, dd, K)
            out[st:en] = L
            if return_parts:
                aux["fb"] = fb; aux["count"] = count
                parts.append(aux)
        return (out, parts) if return_parts else out

    def _composite(self, idxs, mask, oo, dd, K):
        mm, k = idxs.shape
        cg = self.centers[idxs]; sg = self.scales[idxs]
        rg = self.rotm[idxs]; og = self.opac[idxs]
        o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
        sup = SupportSurface("sigma3", dtype=oo.dtype)
        th, valid = sup.hit(o_l, d_l)
        valid = valid & mask
        th = torch.where(valid, th, torch.full_like(th, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        tp = -b / torch.clamp(a, min=1e-30)
        pl = o_l + tp[..., None] * d_l
        dens = torch.exp(-0.5 * (pl * pl).sum(-1))
        al = torch.clamp(og * dens, max=0.9999)
        al = torch.where(valid, al, torch.zeros_like(al))
        steps = max(1, min(K, k))
        order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
        nv = valid.sum(1)
        beta = torch.ones(mm, dtype=oo.dtype, device=self.dev)
        alive = nv > 0
        outside = self.outside(oo, dd)
        acc = torch.zeros((mm, 3), dtype=oo.dtype, device=self.dev)
        first = torch.full((mm,), -1, dtype=torch.long, device=self.dev)
        second = torch.full((mm,), -1, dtype=torch.long, device=self.dev)
        for kk in range(steps):
            sa = alive & (kk < nv)
            ok = order[:, kk]
            ak = al.gather(1, ok[:, None]).squeeze(1)
            w = beta * ak
            w = torch.where(sa, w, torch.zeros_like(w))
            gj = idxs.gather(1, ok[:, None]).squeeze(1)
            loc = self.local[torch.where(gj >= 0, gj, torch.zeros_like(gj))]
            w = torch.where(loc & outside, torch.zeros_like(w), w)
            gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
            acc += torch.where((gj >= 0)[:, None], w[:, None] * self.e[gcl],
                               torch.zeros_like(self.e[gcl]))
            if kk == 0:
                first = torch.where(sa, gj, first)
            if kk == 1:
                second = torch.where(sa, gj, second)
            beta = torch.where(sa, beta * (1 - ak), beta)
            alive = sa & (beta > 0.01)
        return acc, {"first": first, "second": second, "depth": None}

    # ---------------------------------------------------------------- Q1
    def q1(self, o, d, K=2, chunk=512, return_parts=False):
        """Brute force: all Gaussians, same support/order/boundary/depth."""
        o = o.to(self.dev).double(); d = d.to(self.dev).double()
        out = torch.zeros((len(o), 3), dtype=torch.float64, device=self.dev)
        parts = []
        for st in range(0, len(o), chunk):
            en = min(st + chunk, len(o))
            oo, dd = o[st:en], d[st:en]
            cg = self.centers; sg = self.scales
            rg = self.rotm; og = self.opac
            o_l = torch.einsum("mnj,nji->mni", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,nji->mni", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype)
            th, valid = sup.hit(o_l, d_l)
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
            tp = -b / torch.clamp(a, min=1e-30)
            pl = o_l + tp[..., None] * d_l
            dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=0.9999)
            al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(K, al.shape[1]))
            order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1)
            beta = torch.ones(len(oo), dtype=oo.dtype, device=self.dev)
            alive = nv > 0
            outside = self.outside(oo, dd)
            acc = torch.zeros((len(oo), 3), dtype=oo.dtype, device=self.dev)
            first = torch.full((len(oo),), -1, dtype=torch.long, device=self.dev)
            second = torch.full((len(oo),), -1, dtype=torch.long, device=self.dev)
            for kk in range(steps):
                sa = alive & (kk < nv)
                ok = order[:, kk]
                ak = al.gather(1, ok[:, None]).squeeze(1)
                w = torch.where(sa, beta * ak, torch.zeros_like(ak))
                loc = self.local[ok]
                w = torch.where(loc & outside, torch.zeros_like(w), w)
                acc += w[:, None] * self.e[ok]
                if kk == 0:
                    first = torch.where(sa, ok, first)
                if kk == 1:
                    second = torch.where(sa, ok, second)
                beta = torch.where(sa, beta * (1 - ak), beta)
                alive = sa & (beta > 0.01)
            out[st:en] = acc
            if return_parts:
                parts.append({"first": first, "second": second, "n_valid": nv,
                              "valid": valid, "order": order})
        return (out, parts) if return_parts else out

    # ---------------------------------------------------------------- Q2
    def q2(self, o, d, K=2, chunk=32768, return_parts=False):
        o = o.to(self.dev).double(); d = d.to(self.dev).double()
        out = torch.zeros((len(o), 3), dtype=torch.float64, device=self.dev)
        parts = []
        loc_idx = torch.nonzero(self.local).flatten().to(self.dev)
        for st in range(0, len(o), chunk):
            en = min(st + chunk, len(o))
            oo, dd = o[st:en], d[st:en]
            idxs, mask, count, fb = self.index.select(oo, dd, self.cand_k)
            # append the near Gaussians, de-duplicated
            extra = loc_idx[None].expand(len(oo), -1)
            dup = (idxs[:, :, None] == extra[:, None, :]).any(1)
            idx2 = torch.cat([idxs, extra], 1)
            mask2 = torch.cat([mask, ~dup], 1)
            L, aux = self._composite(idx2, mask2, oo, dd, K)
            out[st:en] = L
            if return_parts:
                aux["fb"] = fb; aux["dup_near"] = dup.sum(1)
                parts.append(aux)
        return (out, parts) if return_parts else out


def lum(L):
    if isinstance(L, np.ndarray):
        return L.astype(np.float64) @ W_LUM
    return (L.double() @ torch.tensor(W_LUM, dtype=torch.float64,
                                      device=L.device)).cpu().numpy()


def stats(a, b):
    d = a - b
    return {"mae": float(np.abs(d).mean()),
            "max_abs": float(np.abs(d).max()),
            "rel_l1": float(np.abs(d).sum() / max(np.abs(b).sum(), 1e-12)),
            "mean_a": float(a.mean()), "mean_b": float(b.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rays", choices=["ellipse", "obs", "obj"], default="ellipse")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--grad_rays", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    light = load_light(LIGHT)
    dep = Deployed(light)
    if args.rays == "ellipse":
        o, d, X, Y = ellipse_rays(light, n=args.n, seed=0)
    else:
        z = np.load(os.path.join(OUT, f"rays_{args.rays}_gs.npz"))
        o = np.stack([z["ox"], z["oy"], z["oz"]], 1)
        d = np.stack([z["dx"], z["dy"], z["dz"]], 1)
        if args.n and len(o) > args.n:
            sel = np.random.default_rng(0).choice(len(o), args.n, replace=False)
            o, d = o[sel], d[sel]
    ot = torch.tensor(o, dtype=torch.float64)
    dt = torch.tensor(d, dtype=torch.float64)
    rep = {"rays": args.rays, "n": len(o), "candidate_k": dep.cand_k,
           "k_bin": dep.index.k_bin, "k_req": dep.index.k_req}
    # ---------------- NumPy independent implementation, near-only
    Lnp = np_composite(o, d, light, K=2, near_only=True)
    near_env = dep.gs.index(torch.nonzero(dep.local).flatten())
    from gs_env.query import QueryConfig, query
    Ln_t = query(near_env, ot, dt,
                 cfg=QueryConfig(max_depth=2, support="sigma3", fast_topk=True,
                                 chunk_size=8192))
    rep["numpy_vs_torch_near"] = stats(lum(Lnp.astype(np.float64)),
                                       lum(Ln_t))

    # ---------------- Q0 / Q1 / Q2
    for K in (2, 4, 8, 13):
        L0, p0 = dep.q0(ot, dt, K=K, return_parts=True)
        L1, p1 = dep.q1(ot, dt, K=K, return_parts=True)
        L2, p2 = dep.q2(ot, dt, K=K, return_parts=True)
        first0 = torch.cat([p["first"] for p in p0])
        second0 = torch.cat([p["second"] for p in p0])
        first1 = torch.cat([p["first"] for p in p1])
        second1 = torch.cat([p["second"] for p in p1])
        rep.setdefault("K", {})[str(K)] = {
            "q0_vs_q1": stats(lum(L0), lum(L1)),
            "q2_vs_q1": stats(lum(L2), lum(L1)),
            "q0_vs_q2": stats(lum(L0), lum(L2)),
            "first_id_agree_q0q1": float((first0 == first1).double().mean()),
            "second_id_agree_q0q1": float((second0 == second1).double().mean()),
            "first_id_agree_q2q1": float((torch.cat([p["first"] for p in p2]) == first1).double().mean()),
            "nonzero_misjudge_q0q1": float((((lum(L0) > 0) != (lum(L1) > 0))).mean()),
            "fallback_frac": float(torch.cat([p["fb"] for p in p0]).double().mean()),
        }
        print(f"[audit {args.rays}] K{K} q0-q1 mae {rep['K'][str(K)]['q0_vs_q1']['mae']:.4g} "
              f"first agree {rep['K'][str(K)]['first_id_agree_q0q1']:.4f}", flush=True)

    # ---------------- candidate miss / duplicates on K=2 parts
    L1, p1 = dep.q1(ot, dt, K=2, return_parts=True)
    L0, p0 = dep.q0(ot, dt, K=2, return_parts=True)
    # per-ray candidate sets: recompute index lists
    idxs, mask, count, fb = dep.index.select(ot.to(dep.dev), dt.to(dep.dev),
                                             dep.cand_k)
    miss_any = 0; miss_total = 0; valid_total = 0
    first_missing = 0; second_missing = 0
    dup_any = 0
    # brute-force valid/order per chunk, aligned with p1 parts
    st0 = 0
    for part in p1:
        n = len(part["first"])
        sl = slice(st0, st0 + n); st0 += n
        valid = part["valid"]; order = part["order"]
        ii = idxs[sl]
        cand = torch.zeros_like(valid)
        ar = torch.arange(n, device=ii.device)[:, None].expand_as(ii)
        pos = ii >= 0
        cand[ar[pos], ii[pos]] = mask[sl][pos]
        miss = valid & ~cand
        miss_any += int((miss.any(1)).sum()); miss_total += int(miss.sum())
        valid_total += int(valid.sum())
        first_missing += int((~cand.gather(1, order[:, :1])).sum())
        if order.shape[1] > 1:
            second_missing += int((~cand.gather(1, order[:, 1:2])).sum())
        s, _ = torch.sort(torch.where(pos, ii, torch.full_like(ii, 10 ** 9)), dim=1)
        eq = (s[:, 1:] == s[:, :-1]) & (s[:, 1:] != 10 ** 9)
        dup_any += int(eq.any(1).sum())
    rep["candidates"] = {
        "valid_total": valid_total,
        "miss_total": miss_total,
        "miss_frac_of_valid": miss_total / max(valid_total, 1),
        "rays_with_any_miss": miss_any / len(ot),
        "first_hit_missing": first_missing / len(ot),
        "second_hit_missing": second_missing / len(ot),
        "rays_with_duplicates": dup_any / len(ot),
        "fallback_frac": float(fb.double().mean()),
        "count_mean": float(count.double().mean()),
        "count_max": int(count.max()),
    }

    # ---------------- gradients on a subset
    ng = min(args.grad_rays, len(ot))
    os_ = ot[:ng].clone().requires_grad_(True)
    ds_ = dt[:ng].clone().requires_grad_(True)
    g0 = torch.autograd.grad(dep.q0(os_, ds_, K=2).sum(), (os_, ds_))
    os2 = ot[:ng].clone().requires_grad_(True)
    ds2 = dt[:ng].clone().requires_grad_(True)
    g1 = torch.autograd.grad(dep.q1(os2, ds2, K=2).sum(), (os2, ds2))
    rep["grad"] = {
        "do": stats(g0[0].cpu().numpy(), g1[0].cpu().numpy()),
        "dd": stats(g0[1].cpu().numpy(), g1[1].cpu().numpy()),
    }
    json.dump(rep, open(os.path.join(OUT, f"audit_{args.rays}.json"), "w"),
              indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "K"}, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
