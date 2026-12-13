"""§4.69 fit: one non-negative per-row near-lamp emission correction.

Fit frames 0002 (g0, lamp), 0050 (g90, lamp), 0100 (g180, no-lamp), 0151
(g270, no-lamp), chosen from the 164 non-internal training frames.  For each
fit frame render P (all) and the 13 row-wise near contribution maps N_j at
64 spp, seed 1, through the class-split query (near rows 4605-4617, inside the
ellipse only).  Weighted constrained least squares (delta_j >= -1) with the
pre-registered weights / ridge / normalisation.  Writes the candidate light
and the row diagnostics.
"""
import json, os, sys, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy.optimize import lsq_linear

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
GS_LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_row_69"
SPP = 64
FIT = ("0002", "0050", "0100", "0151")
FIT_GROUP = {"0002": 0.0, "0050": 90.0, "0100": 180.0, "0151": 270.0}
NEAR0, NEAR1 = 4605, 4618
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
C0 = 0.28209479177387814
CLASS = {"mode": "all", "row": -1}


def install_class_query():
    import importlib
    import drjit as dr
    import mitsuba as mi
    gq = importlib.import_module("gs_env.query")
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    import head_gs_bounded_eval as bd
    B = bd.B
    cen_t = torch.tensor(B["cen"], dtype=torch.float64, device="cuda")
    u_t = torch.tensor(B["u"], dtype=torch.float64, device="cuda")
    f1t = torch.tensor(B["f1"], dtype=torch.float64, device="cuda")
    f2t = torch.tensor(B["f2"], dtype=torch.float64, device="cuda")
    a_ = float(B["a"]); b_ = float(B["b"])

    def split_query(gs, o, d, index, cfg):
        if index is None:
            return gq.__orig_query_indexed__(gs, o, d, index, cfg)
        mode = CLASS["mode"]; row = CLASS["row"]
        dev = gs.centers.device
        o = o.to(dev).double(); d = d.to(dev).double()
        centers = gs.centers.double().to(dev); scales = gs.scales.double().to(dev)
        quats = gs.quats.double().to(dev); opac = gs.opacities.double().to(dev)
        e = torch.clamp(0.5 + C0 * gs.sh.double().to(dev), min=0)[:, 0, :]
        rotm = quat_to_matrix(quats)
        out = torch.zeros((len(o), 3), dtype=torch.float64, device=dev)
        for st in range(0, len(o), 32768):
            en = min(st + 32768, len(o))
            oo, dd = o[st:en], d[st:en]
            idxs, mask, count, fb = index.select(oo, dd, cfg.candidate_k)
            mm, k = idxs.shape
            cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
            o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype)
            th, valid = sup.hit(o_l, d_l); valid = valid & mask
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            aa = (d_l * d_l).sum(-1); bb = (o_l * d_l).sum(-1); tp = -bb / torch.clamp(aa, min=1e-30)
            pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=cfg.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(cfg.max_depth, k)); order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1); beta = torch.ones(mm, dtype=oo.dtype, device=dev); alive = nv > 0
            du = dd @ u_t
            t = ((cen_t - oo) @ u_t) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
            x = oo + t[:, None] * dd; dx = x - cen_t
            X = dx @ f1t; Y = dx @ f2t
            inside = (du > 1e-6) & (t > 0) & (((X / a_) ** 2 + (Y / b_) ** 2) <= 1.0)
            acc = torch.zeros((en - st, 3), dtype=torch.float64, device=dev)
            for kk in range(steps):
                ok = order[:, kk]; sa = alive & (kk < nv); ak = al.gather(1, ok[:, None]).squeeze(1)
                w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
                local = (gcl >= NEAR0) & (gcl < NEAR1) & (gj >= 0)
                w = torch.where(local & ~inside, torch.zeros_like(w), w)
                if mode == "row":
                    keep = local & inside & (gcl == NEAR0 + row)
                    w = torch.where(keep, w, torch.zeros_like(w))
                acc += torch.where((gj >= 0)[:, None], w[:, None] * e[gcl], torch.zeros_like(e[gcl]))
                beta = torch.where(sa, beta * (1 - ak), beta)
                alive = sa & (beta > cfg.transmittance_cutoff)
            out[st:en] = acc
        return out.float()

    gq.query_indexed = split_query
    print("[fit69] class query installed", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    t0 = time.time()
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa: F401
    install_class_query()
    lk = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)
    e_l = torch.clamp(0.5 + C0 * lk["sh"], min=0)[:, 0, :].double().numpy()
    e_lum = e_l @ W_LUM
    rows = np.arange(NEAR0, NEAR1)
    e_rows = e_lum[rows]
    live = e_rows > 0
    print("near rows", len(rows), "nonzero", int(live.sum()), "emissions", np.round(e_rows, 3), flush=True)
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rep = {"step": int(step), "spp": SPP, "fit_frames": list(FIT), "near_rows": [NEAR0, NEAR1],
           "e_rows": e_rows.tolist(), "live": live.tolist(), "frames": {}}
    P_list = []; N_list = []; Y_list = []
    for stem in FIT:
        j = next(j for j in range(len(files)) if files[j][:-4] == stem)
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy(); H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        mask = m > 127
        Y = (obs[..., :3].astype(np.float64) @ W_LUM)[mask]
        CLASS["mode"] = "all"
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=64,
                               power_of_two=False, seed=1, params=pipeline.params)
        P = (np.asarray(img, dtype=np.float32)[..., :3].astype(np.float64) @ W_LUM)[mask]
        N = []
        for r in range(len(rows)):
            CLASS["mode"] = "row"; CLASS["row"] = r
            img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=64,
                                   power_of_two=False, seed=1, params=pipeline.params)
            N.append((np.asarray(img, dtype=np.float32)[..., :3].astype(np.float64) @ W_LUM)[mask])
        N = np.stack(N, 1)
        P_list.append(P); N_list.append(N); Y_list.append(Y)
        rep["frames"][stem] = {"group": FIT_GROUP[stem], "n_px": int(mask.sum()),
                               "P_mean": float(P.mean()), "Y_mean": float(Y.mean()),
                               "N_norms": np.linalg.norm(N, axis=0).tolist(),
                               "N_sums": N.sum(0).tolist()}
        print(stem, "n", int(mask.sum()), "P", round(float(P.mean()), 4), "Y", round(float(Y.mean()), 4),
              "N norms", np.round(np.linalg.norm(N, axis=0), 4).tolist(), flush=True)
    np.savez_compressed(os.path.join(OUT, "fit_arrays.npz"),
                        **{f"P_{s}": P_list[i] for i, s in enumerate(FIT)},
                        **{f"Y_{s}": Y_list[i] for i, s in enumerate(FIT)},
                        **{f"N_{s}": N_list[i] for i, s in enumerate(FIT)})
    print("fit arrays saved", flush=True)
    # row collinearity / effective rank on the fit frames
    A_all = np.concatenate([N_list[f][:, live] for f in range(len(FIT))], 0)
    norms = np.linalg.norm(A_all, axis=0)
    corr = np.corrcoef(A_all.T) if A_all.shape[1] > 1 else None
    sv = np.linalg.svd(A_all / np.maximum(norms, 1e-30), compute_uv=False)
    rep["rows_diag"] = {"norms": norms.tolist(), "singular_values_normed": sv.tolist(),
                        "rank_eff": int((sv > sv[0] * 1e-3).sum()) if len(sv) else 0,
                        "corr": (corr.tolist() if corr is not None else None)}
    print("row norms", np.round(norms, 4).tolist(), "sv", np.round(sv, 4).tolist(),
          "rank_eff", rep["rows_diag"]["rank_eff"], flush=True)
    # weighted constrained least squares
    Af = []; bf = []
    for f in range(len(FIT)):
        y = Y_list[f] - P_list[f]
        sse0 = float((y * y).sum())
        w = 1.0 / max(sse0, 1e-12)
        sw = np.sqrt(w)
        Af.append(N_list[f][:, live] * sw)
        bf.append(y * sw)
    A = np.concatenate(Af, 0); b = np.concatenate(bf, 0)
    c = np.linalg.norm(A, axis=0); c = np.maximum(c, 1e-30)
    An = A / c
    lam = 1e-3 * float(np.mean(np.diag(An.T @ An)))
    Aug = np.vstack([An, np.sqrt(lam) * np.eye(An.shape[1])])
    bAug = np.concatenate([b, np.zeros(An.shape[1])])
    res = lsq_linear(Aug, bAug, bounds=(-c, np.inf), method="trf")
    delta = np.zeros(len(rows)); delta[live] = res.x / c
    rep["fit"] = {"lambda": lam, "delta": delta.tolist(), "cost": float(res.cost),
                  "weights_sse0": [float(((Y_list[f] - P_list[f]) ** 2).sum()) for f in range(len(FIT))]}
    print("fit delta", np.round(delta, 5).tolist(), "lambda", lam, flush=True)
    # candidate light
    sh = lk["sh"].clone()
    e_new = e_l.copy()
    for r in np.nonzero(live)[0]:
        fac = 1.0 + delta[r]
        e_new[rows[r]] = e_l[rows[r]] * fac
        sh[rows[r], 0, :] = torch.tensor((e_new[rows[r]] - 0.5) / C0)
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in lk.items()}
    out["sh"] = sh
    meta = dict(lk.get("meta") or {})
    meta.update({"rule": "near_emission_69", "delta": delta.tolist(), "fit_frames": list(FIT),
                 "ridge": lam})
    out["meta"] = meta
    torch.save(out, os.path.join(OUT, "head_light_row69.pt"))
    # save the fit arrays for the consistency check
    np.savez_compressed(os.path.join(OUT, "fit_arrays.npz"),
                        **{f"P_{s}": P_list[i] for i, s in enumerate(FIT)},
                        **{f"Y_{s}": Y_list[i] for i, s in enumerate(FIT)},
                        **{f"N_{s}": N_list[i] for i, s in enumerate(FIT)})
    pos = np.nonzero(live)[0]
    rep["candidate"] = "head_light_row69.pt"
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(OUT, "fit.json"), "w"), indent=2)
    print("candidate saved; wall %.1f s" % rep["wall_s"], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
