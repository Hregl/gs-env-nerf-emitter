"""§5.0.4 second step: re-fit the 13 near-lamp emissions at K > 2.

The deployed light was fitted under depth 2.  Its emission values do not
transfer to deeper compositing (the added hits overshoot both references), so
the fair test re-fits the near-lamp rows under each depth with the same
supervision (camera lamp-face pixels) and evaluates on held-out rotation
groups, plus the object-side NeRF diagnostic.

Linear model (exact):  y = L_shell(K) + sum_j W_j(K) m_j,
where W_j is the composited weight of near Gaussian j in the first K slots
(boundary rule included) and m_j >= 0 is its luminance emission.  Normal
equations A = W^T W, b = W^T y with a ridge; validated against an explicit
matrix solve.

Outputs: results/head_compositing_50/refit.json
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
from gs_env.support import SupportSurface

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"
RIDGE = 1e-3


def slot_weights(dep, o, d, K, chunk=4096):
    """Return ids (m,K), weights (m,K) and shell luminance (m,), beta K."""
    o = o.cuda().double(); d = d.cuda().double()
    m = len(o)
    ids_all = torch.full((m, K), -1, dtype=torch.long, device="cuda")
    w_all = torch.zeros((m, K), dtype=torch.float64, device="cuda")
    shell_L = torch.zeros((m, 3), dtype=torch.float64, device="cuda")
    beta_all = torch.zeros(m, dtype=torch.float64, device="cuda")
    local = dep.local.cpu().numpy()
    for st in range(0, m, chunk):
        en = min(st + chunk, m)
        oo, dd = o[st:en], d[st:en]
        cg = dep.centers; sg = dep.scales; rg = dep.rotm; og = dep.opac
        o_l = torch.einsum("mnj,nji->mni", oo[:, None, :] - cg[None], rg) / sg
        d_l = torch.einsum("mj,nji->mni", dd, rg) / sg
        th, valid = SupportSurface("sigma3", dtype=oo.dtype).hit(o_l, d_l)
        th = torch.where(valid, th, torch.full_like(th, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        tp = -b / torch.clamp(a, min=1e-30)
        pl = o_l + tp[..., None] * d_l
        dens = torch.exp(-0.5 * (pl * pl).sum(-1))
        al = torch.clamp(og[None] * dens, max=0.9999)
        al = torch.where(valid, al, torch.zeros_like(al))
        order = torch.topk(th, K, 1, largest=False, sorted=True).indices
        nv = valid.sum(1)
        beta = torch.ones(en - st, dtype=oo.dtype, device="cuda")
        alive = nv > 0
        outside = dep.outside(oo, dd)
        for kk in range(K):
            sa = alive & (kk < nv)
            ok = order[:, kk]
            ak = al.gather(1, ok[:, None]).squeeze(1)
            w = torch.where(sa, beta * ak, torch.zeros_like(ak))
            w = torch.where(dep.local[ok] & outside, torch.zeros_like(w), w)
            ids_all[st:en, kk] = ok
            w_all[st:en, kk] = w
            # shell-only radiance: local emissions are the fitted unknowns
            shell_L[st:en] += w[:, None] * dep.e[ok] * (~dep.local[ok])[:, None]
            beta = torch.where(sa, beta * (1 - ak), beta)
            alive = sa & (beta > 0.01)
        beta_all[st:en] = beta
    return ids_all, w_all, shell_L, beta_all


def design(dep, ids, w, n_local):
    """W (m, n_local) summed weights, and shell luminance (m,)."""
    m = ids.shape[0]
    Wmat = torch.zeros((m, n_local), dtype=torch.float64, device=ids.device)
    for kk in range(ids.shape[1]):
        ii = ids[:, kk]
        isloc = dep.local[ii.clamp_min(0)]
        # local id -> row in the local list
        loc_ids = torch.nonzero(dep.local).flatten()
        pos = torch.searchsorted(loc_ids, ii.clamp_min(0))
        valid = isloc & (ii >= 0)
        row = torch.arange(m, device=ids.device)[valid]
        Wmat[row, pos[valid].clamp_max(n_local - 1)] += w[valid, kk]
    return Wmat


def nnls_fit(A, b, ridge=RIDGE):
    n = A.shape[0]
    Aa = A + ridge * np.eye(n)
    try:
        from scipy.optimize import nnls
        x, _ = nnls(Aa, b)
    except Exception:
        x = np.linalg.solve(Aa, b)
        x = np.clip(x, 0, None)
    return x


def main():
    light = load_light(LIGHT)
    dep = Deployed(light)
    loc_ids = torch.nonzero(dep.local).flatten()
    n_local = len(loc_ids)
    z = np.load(os.path.join(OUT, "rays_obs_gs.npz"))
    O = torch.tensor(np.stack([z["ox"], z["oy"], z["oz"]], 1))
    D = torch.tensor(np.stack([z["dx"], z["dy"], z["dz"]], 1))
    obs = z["obs"].astype(np.float64)
    group = z["group"].astype(int)
    groups = sorted(set(group.tolist()))
    # object-side diagnostic
    zv = np.load(os.path.join(OUT, "objcmp_values.npz"))
    zo = np.load(os.path.join(OUT, "rays_obj_gs.npz"))
    idx = np.load(os.path.join(OUT, "objcmp_subset_idx.npy"))
    Oo = torch.tensor(np.stack([zo["ox"][idx], zo["oy"][idx], zo["oz"][idx]], 1))
    Do = torch.tensor(np.stack([zo["dx"][idx], zo["dy"][idx], zo["dz"][idx]], 1))
    nerf = zv["nerf"].astype(np.float64)
    boundary = zv["boundary"].astype(bool)
    rep = {"ridge": RIDGE, "n_camera": int(len(obs)),
           "n_object": int(len(nerf)), "folds": {}, "current_emission": None}
    cur = dep.e[loc_ids].cpu().numpy() @ W_LUM
    rep["current_emission"] = cur.tolist()
    # explicit-matrix validation of the normal equations
    rng = np.random.default_rng(0)
    Am = rng.random((200, n_local)); bm = rng.random(200)
    x_norm = nnls_fit(Am.T @ Am, Am.T @ bm, ridge=0.0)
    from scipy.optimize import nnls as _nnls
    x_exp, _ = _nnls(Am, bm)
    rep["normal_eq_check"] = {"max_abs": float(np.abs(x_norm - x_exp).max())}
    for K in (2, 4, 8, 13):
        ids, w, shell_L, beta = slot_weights(dep, O, D, K)
        Wmat = design(dep, ids, w, n_local)
        y = obs - (shell_L.cpu().numpy() @ W_LUM)
        Wc = Wmat.cpu().numpy()
        # object side
        ido, wo, shell_Lo, _ = slot_weights(dep, Oo, Do, K)
        Wo = design(dep, ido, wo, n_local).cpu().numpy()
        shell_o = shell_Lo.cpu().numpy() @ W_LUM
        fold = {}
        pred_cam = np.zeros(len(obs))
        obj_fold_preds = []
        m_all = np.zeros(n_local)
        for g in groups:
            tr = group != g; te = group == g
            A = Wc[tr].T @ Wc[tr]; bb = Wc[tr].T @ y[tr]
            m = nnls_fit(A, bb)
            pred_cam[te] = Wc[te] @ m + (shell_L.cpu().numpy()[te] @ W_LUM)
            fold[str(g)] = {
                "holdout_mae": float(np.abs(pred_cam[te] - obs[te]).mean()),
                "holdout_rmse": float(np.sqrt(((pred_cam[te] - obs[te]) ** 2).mean())),
                "holdout_rel_l1": float(np.abs(pred_cam[te] - obs[te]).sum()
                                        / np.abs(obs[te]).sum()),
                "m": m.tolist(),
            }
            # the fold's emission, applied to the whole object-ray diagnostic
            obj_fold_preds.append(Wo @ m + shell_o)
            m_all += m / len(groups)
        pred_obj_all = np.mean(obj_fold_preds, axis=0)
        ob_nb = ~boundary
        dlt = pred_obj_all - nerf
        base = zv["q0k2"].astype(np.float64)
        rep["folds"][str(K)] = {
            "holdout_mae": float(np.abs(pred_cam - obs).mean()),
            "holdout_rmse": float(np.sqrt(((pred_cam - obs) ** 2).mean())),
            "holdout_rel_l1": float(np.abs(pred_cam - obs).sum() / np.abs(obs).sum()),
            "object_mae_vs_nerf": float(np.abs(dlt).mean()),
            "object_mae_vs_nerf_nb": float(np.abs(dlt[ob_nb]).mean()),
            "object_mean": float(pred_obj_all.mean()),
            "object_frac_closer_than_base": float(
                (np.abs(dlt) < np.abs(base - nerf))[ob_nb].mean()),
            "m_mean": m_all.tolist(),
            "m_per_fold": fold,
        }
        print(f"[refit] K{K} cam heldout mae {np.abs(pred_cam-obs).mean():.3f} "
              f"rel_l1 {rep['folds'][str(K)]['holdout_rel_l1']:.4f} | "
              f"obj mae {np.abs(dlt[ob_nb]).mean():.2f} "
              f"closer {rep['folds'][str(K)]['object_frac_closer_than_base']*100:.1f}%",
              flush=True)
    # baseline: current emissions under each K (object side)
    for K in (2, 4, 8, 13):
        ids, w, shell_L, _ = slot_weights(dep, Oo, Do, K)
        Wo = design(dep, ids, w, n_local).cpu().numpy()
        pred = Wo @ cur + shell_L.cpu().numpy() @ W_LUM
        rep.setdefault("baseline_obj", {})[str(K)] = {
            "mae_vs_nerf": float(np.abs(pred - nerf).mean()),
            "mae_vs_nerf_nb": float(np.abs((pred - nerf)[~boundary]).mean()),
            "mean": float(pred.mean()),
        }
    json.dump(rep, open(os.path.join(OUT, "refit.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
