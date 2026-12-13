"""§5.0.3 observation-side comparison of compositing variants on camera rays.

The §4.65 camera set gives, for every lamp-face pixel that is not occluded,
the observed linear luminance and the GS radiance under the deployed entry.
Here the radiance is recomputed for each variant on the same saved rays:

  q0k2      the deployed entry (index + depth 2)
  q1k2      brute force, depth 2
  q2k2/4/8/13  the corrected entry (far index + all near appended), depth K
  zero_op   the 8 zero-emission near Gaussians removed entirely (depth 2/8)
  nearK     near-lamp-only compositing (independent reference)

and scored against the observation (MAE / RMSE / relative L1, by group and
by observed brightness class).
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
from gs_env.nearfield_50 import W_LUM, load_light
from head_comp50_audit import Deployed

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"


class BruteForce:
    """Brute-force compositor over an arbitrary Gaussian subset."""

    def __init__(self, light_np, keep=None):
        dev = "cuda"
        if keep is None:
            keep = np.arange(len(light_np["centers"]))
        self.keep = keep
        self.centers = torch.tensor(light_np["centers"][keep], device=dev)
        self.scales = torch.tensor(light_np["scales"][keep], device=dev)
        self.opac = torch.tensor(light_np["opacities"][keep], device=dev)
        self.e = torch.tensor(light_np["e"][keep], device=dev)
        from gs_env.gaussians import quat_to_matrix
        self.rotm = quat_to_matrix(torch.tensor(light_np["quats"][keep], device=dev))
        self.local = (np.linalg.norm(light_np["centers"][keep], axis=1) < 1.0)
        self.local = torch.tensor(self.local, device=dev)
        meta = light_np["meta"]
        cen = np.array(meta["boundary_center"]); u = np.array(meta["boundary_u"])
        u /= np.linalg.norm(u)
        a, b, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
        tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1., 0., 0.])
        e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
        f1 = np.cos(phi) * e1 + np.sin(phi) * e2
        f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
        self.B = {k: torch.tensor(v, device=dev) for k, v in
                  dict(cen=cen, u=u, f1=f1, f2=f2).items()}
        self.a, self.b = a, b
        from gs_env.support import SupportSurface
        self.sup = SupportSurface("sigma3", dtype=torch.float64)

    def outside(self, oo, dd):
        B = self.B
        du = dd @ B["u"]
        t = ((B["cen"][None] - oo) @ B["u"]) / torch.where(
            du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
        dx = oo + t[:, None] * dd - B["cen"][None]
        X = dx @ B["f1"]; Y = dx @ B["f2"]
        return (du > 1e-6) & (t > 0) & (((X / self.a) ** 2 + (Y / self.b) ** 2) > 1.0)

    def __call__(self, o, d, K=2, chunk=2048):
        o = o.cuda().double(); d = d.cuda().double()
        out = torch.zeros((len(o), 3), dtype=torch.float64, device="cuda")
        for st in range(0, len(o), chunk):
            en = min(st + chunk, len(o))
            oo, dd = o[st:en], d[st:en]
            o_l = torch.einsum("mnj,nji->mni", oo[:, None, :] - self.centers[None],
                               self.rotm) / self.scales
            d_l = torch.einsum("mj,nji->mni", dd, self.rotm) / self.scales
            th, valid = self.sup.hit(o_l, d_l)
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
            tp = -b / torch.clamp(a, min=1e-30)
            pl = o_l + tp[..., None] * d_l
            dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(self.opac[None] * dens, max=0.9999)
            al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(K, al.shape[1]))
            order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1)
            beta = torch.ones(len(oo), dtype=oo.dtype, device="cuda")
            alive = nv > 0
            outside = self.outside(oo, dd)
            acc = torch.zeros((len(oo), 3), dtype=oo.dtype, device="cuda")
            for kk in range(steps):
                sa = alive & (kk < nv)
                ok = order[:, kk]
                ak = al.gather(1, ok[:, None]).squeeze(1)
                w = torch.where(sa, beta * ak, torch.zeros_like(ak))
                w = torch.where(self.local[ok] & outside, torch.zeros_like(w), w)
                acc += w[:, None] * self.e[ok]
                beta = torch.where(sa, beta * (1 - ak), beta)
                alive = sa & (beta > 0.01)
            out[st:en] = acc
        return out


def score(pred, obs):
    pred = np.asarray(pred, np.float64); obs = np.asarray(obs, np.float64)
    d = pred - obs
    return {"mae": float(np.abs(d).mean()),
            "rmse": float(np.sqrt((d * d).mean())),
            "rel_l1": float(np.abs(d).sum() / max(np.abs(obs).sum(), 1e-12)),
            "pred_mean": float(pred.mean()), "obs_mean": float(obs.mean()),
            "zero_pred": float((pred <= 0).mean()),
            "bright_lost": float((((obs > 50) & (pred <= 0))).mean()),
            "n": int(len(obs))}


def main():
    light = load_light(LIGHT)
    z = np.load(os.path.join(OUT, "rays_obs_gs.npz"))
    o = torch.tensor(np.stack([z["ox"], z["oy"], z["oz"]], 1))
    d = torch.tensor(np.stack([z["dx"], z["dy"], z["dz"]], 1))
    obs = z["obs"].astype(np.float64)
    frame = z["frame"].astype(np.int64)
    group = z["group"]
    dep = Deployed(light)
    variants = {}
    variants["q0k2"] = dep.q0(o, d, K=2)
    variants["q1k2"] = dep.q1(o, d, K=2)
    for K in (2, 4, 8, 13):
        variants[f"q2k{K}"] = dep.q2(o, d, K=K)
    # near-lamp-only sweep on the same rays
    o_np = o.numpy(); d_np = d.numpy()
    from gs_env.nearfield_50 import composite as np_composite
    for K in (2, 4, 8, 13):
        variants[f"nearK{K}"] = np_composite(o_np, d_np, light, K=K, near_only=True)
    # zero-emission near Gaussians removed
    local = light["local_mask"]
    e_lum = light["e"] @ W_LUM
    zero_rows = np.nonzero(local & (e_lum <= 0))[0]
    keep = np.setdiff1d(np.arange(len(light["centers"])), zero_rows)
    bf = BruteForce(light, keep=keep)
    variants["zero_op_k2"] = bf(o, d, K=2)
    variants["zero_op_k8"] = bf(o, d, K=8)
    rep = {"n": int(len(obs)), "zero_emission_local_rows": zero_rows.tolist()}
    for name, L in variants.items():
        v = L.cpu().numpy() if isinstance(L, torch.Tensor) else L
        v = v @ W_LUM
        rep[name] = score(v, obs)
        # by lamp-visible group
        rep[name]["by_group"] = {
            str(int(g)): score(v[group == g], obs[group == g])
            for g in sorted(set(group.tolist()))}
        # by observed brightness class
        rep[name]["bright"] = score(v[obs > 50], obs[obs > 50])
        rep[name]["dim"] = score(v[obs <= 50], obs[obs <= 50])
    # paired differences vs the deployed entry
    ref = (variants["q0k2"].cpu().numpy() @ W_LUM) if isinstance(variants["q0k2"], torch.Tensor) else variants["q0k2"] @ W_LUM
    for name in ("q1k2", "q2k2", "q2k4", "q2k8", "q2k13", "zero_op_k2", "zero_op_k8"):
        v = variants[name]
        v = (v.cpu().numpy() if isinstance(v, torch.Tensor) else v) @ W_LUM
        dlt = v - ref
        rep[name]["vs_q0"] = {"mae": float(np.abs(dlt).mean()),
                              "mean": float(dlt.mean()),
                              "frac_increase": float((dlt > 0).mean()),
                              "frac_decrease": float((dlt < 0).mean())}
    json.dump(rep, open(os.path.join(OUT, "obscmp.json"), "w"), indent=1)
    for name in ("q0k2", "q1k2", "q2k2", "q2k4", "q2k8", "q2k13",
                 "zero_op_k2", "zero_op_k8", "nearK2", "nearK13"):
        r = rep[name]
        print(f"{name:12s} mae {r['mae']:8.3f} rmse {r['rmse']:8.3f} "
              f"rel {r['rel_l1']:.4f} zero {r['zero_pred']*100:5.2f}% "
              f"bright_lost {r['bright_lost']*100:5.2f}% pred_mean {r['pred_mean']:7.2f}",
              flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
