"""§4.36: same-path depth-2 vs depth-8 comparison and the depth-2 bucket table.

Validates which operator reproduces each run's dumped Le, then reports the
path-weighted foreground/highlight RGB difference and redoes the §4.35
coverage-bucket table under the depth-2 operator actually used by the light
fit, u320 training and the formal novel-256 evaluation.
"""
import json, os
import numpy as np, torch, cv2, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
OUT = r"D:/projPaperNew/results/teapot_coverage_35"
C0 = 0.28209479177387814
FRAMES = [5, 15, 25, 35, 50, 60, 70, 80, 95, 105, 115, 125, 140, 150, 160, 170]
EDGES = [(0, 11), (12, 23), (24, 32), (33, 42), (43, 53), (54, 10 ** 9)]
NAMES = ["0-11", "12-23", "24-32", "33-42", "43-53", "54+"]


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = False
    cfg.pipeline.model.eval_use_mask = False
    cfg.pipeline.spp = 16; cfg.pipeline.primal_spp_mult = 1
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    train_files = [os.path.basename(str(x))
                   for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    N = int(gs.centers.shape[0])
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    centers = gs.centers.double(); scales = gs.scales.double()
    quats = gs.quats.double(); opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)
    e_rgb = torch.clamp(0.5 + C0 * ck["sh"].double().cuda(), min=0)[:, 0, :]
    cand = min(ix.k_bin, max(64, ix.k_req))
    qcfgs = {2: QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True, candidate_k=cand),
             8: QueryConfig(max_depth=8, support="sigma3", chunk_size=8192, fast_topk=True, candidate_k=cand)}
    covs = {}
    bidxs = {}
    for d, f in ((2, "camera_coverage_depth2.npz"), (8, "camera_coverage.npz")):
        z = np.load(os.path.join(OUT, f))
        nv = torch.from_numpy(z["n_views_1e3"]).long().cuda()
        b = torch.zeros(N, dtype=torch.long, device="cuda")
        for k, (lo, hi) in enumerate(EDGES):
            b[(nv >= lo) & (nv <= hi)] = k
        covs[d] = {"nv": nv, "e": torch.tensor(z["emission"]).double()}
        bidxs[d] = b

    def weights_for(depth, o_gl, d_gl):
        qcfg = qcfgs[depth]
        idx, mask, count, fallback = ix.select(o_gl, d_gl, qcfg.candidate_k)
        m, k = idx.shape
        cg = centers[idx]; sg = scales[idx]; rg = rotm[idx]; og = opac[idx]
        o_l = torch.einsum("mkj,mkji->mki", o_gl[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", d_gl, rg) / sg
        sup = SupportSurface("sigma3", dtype=o_gl.dtype)
        t_hit, valid = sup.hit(o_l, d_l); valid = valid & mask
        t_hit = torch.where(valid, t_hit, torch.full_like(t_hit, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        t_peak = -b / torch.clamp(a, min=1e-30)
        p_l = o_l + t_peak[..., None] * d_l
        density = torch.exp(-0.5 * (p_l * p_l).sum(-1))
        alpha = torch.clamp(og * density, max=qcfg.alpha_clamp)
        alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        steps = max(1, min(qcfg.max_depth, k))
        order = torch.topk(t_hit, steps, dim=1, largest=False, sorted=True).indices
        n_valid = valid.sum(1)
        beta = torch.ones(m, dtype=o_gl.dtype, device=o_gl.device)
        alive = n_valid > 0
        js = []; ws = []
        for kk in range(steps):
            ok = order[:, kk]
            step_alive = alive & (kk < n_valid)
            a_k = alpha.gather(1, ok[:, None]).squeeze(1)
            w = beta * a_k
            w = torch.where(step_alive, w, torch.zeros_like(w))
            gj = idx.gather(1, ok[:, None]).squeeze(1)
            js.append(torch.where(step_alive, gj, torch.full_like(gj, -1)))
            ws.append(w)
            beta = torch.where(step_alive, beta * (1.0 - a_k), beta)
            alive = step_alive & (beta > qcfg.transmittance_cutoff)
        return js, ws

    agg = {"2": {"tot": np.zeros(3), "hl": np.zeros(3), "b": np.zeros((len(EDGES), 3)),
                 "hb": np.zeros((len(EDGES), 3)), "absdiff": 0.0, "absdiff_hl": 0.0, "wsum": 0.0, "wsum_hl": 0.0},
           "8": {"tot": np.zeros(3), "hl": np.zeros(3), "b": np.zeros((len(EDGES), 3)),
                 "hb": np.zeros((len(EDGES), 3)), "absdiff": 0.0, "absdiff_hl": 0.0, "wsum": 0.0, "wsum_hl": 0.0},
           "abs_sum": np.zeros(3), "abs_sum_hl": np.zeros(3),
           "abs_w": np.zeros(3), "abs_w_hl": np.zeros(3),
           "n_paths": 0, "n_hl": 0, "nosup": {"2": 0, "8": 0}, "nosup_hl": {"2": 0, "8": 0},
           "per_frame": []}
    for j in FRAMES:
        rid = int(rot.rotation_ids[j])
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", train_files[j].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        ref = lum(img); thr = np.quantile(ref[mask], 0.9); hlmap = mask & (ref >= thr)
        P, W, WT, LE, PX, PY = [], [], [], [], [], []
        for f in sorted(os.listdir(OUT)):
            if f.startswith(f"objdump_{j:03d}_") and f.endswith(".npz"):
                with np.load(os.path.join(OUT, f)) as z:
                    P.append(z["p"]); W.append(z["wi"]); WT.append(z["w"]); LE.append(z["Le"])
                    PX.append(z["px"]); PY.append(z["py"])
        P = np.concatenate(P); W = np.concatenate(W); WT = np.concatenate(WT)
        LE = np.concatenate(LE); PX = np.concatenate(PX); PY = np.concatenate(PY)
        ok = (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
        P, W, WT, LE, PX, PY = P[ok], W[ok], WT[ok], LE[ok], PX[ok], PY[ok]
        fg = mask[PY, PX]; hl = hlmap[PY, PX]
        fgt = torch.tensor(fg).cuda(); hlt = torch.tensor(hl).cuda()
        T = rot.get_mi_transform(rid); inv = T.inverse()
        q = inv.transform_affine(mi.Point3f(*[P[:, c].astype(np.float32) for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[(-W[:, c]).astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(q.z), np.asarray(q.x), np.asarray(q.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        pg = torch.tensor(p_gl).cuda(); dg = torch.tensor(d_gl).cuda()
        WTd = torch.tensor(WT, dtype=torch.float64).cuda()
        Le = torch.tensor(LE, dtype=torch.float64).cuda()
        n = len(pg)
        preds = {2: torch.zeros((n, 3), dtype=torch.float64, device="cuda"),
                 8: torch.zeros((n, 3), dtype=torch.float64, device="cuda")}
        bs = {2: torch.zeros((len(EDGES), n, 3), dtype=torch.float64, device="cuda"),
              8: torch.zeros((len(EDGES), n, 3), dtype=torch.float64, device="cuda")}
        sup = {2: torch.zeros(n, dtype=torch.bool, device="cuda"),
               8: torch.zeros(n, dtype=torch.bool, device="cuda")}
        for st in range(0, n, 16384):
            en = min(st + 16384, n)
            ar = torch.arange(st, en, device="cuda")
            got = {}
            for depth in (2, 8):
                js, ws = weights_for(depth, pg[st:en], dg[st:en])
                for jj, ww in zip(js, ws):
                    v = jj >= 0
                    g = torch.where(v, jj, torch.zeros_like(jj))
                    c = torch.where(v[:, None], ww[:, None] * e_rgb[g], torch.zeros_like(e_rgb[g]))
                    bb = torch.where(v, bidxs[depth][g], torch.zeros_like(g))
                    bs[depth][bb, ar, :] += c
                    preds[depth][st:en] += c
                    sup[depth][st:en] |= v
                if depth == 2:
                    got["2"] = preds[2][st:en].clone()
                else:
                    got["8"] = preds[8][st:en].clone()
        Le_err = {d: float(((preds[d] - Le).abs() / torch.maximum(Le.abs(), torch.full_like(Le, 1e-9))).mean())
                  for d in (2, 8)}
        dd = (preds[2] - preds[8]).abs()
        agg["abs_sum"] += dd[fgt].sum(0).cpu().numpy()
        agg["abs_sum_hl"] += dd[hlt].sum(0).cpu().numpy()
        agg["abs_w"] += (dd[fgt] * WTd[fgt]).sum(0).cpu().numpy()
        agg["abs_w_hl"] += (dd[hlt] * WTd[hlt]).sum(0).cpu().numpy()
        for d in (2, 8):
            contrib = bs[d] * WTd[None, :, :]
            vf = contrib[:, fgt, :].sum(1).cpu().numpy(); vh = contrib[:, hlt, :].sum(1).cpu().numpy()
            agg[str(d)]["tot"] += vf.sum(0); agg[str(d)]["hl"] += vh.sum(0)
            agg[str(d)]["b"] += vf; agg[str(d)]["hb"] += vh
            agg[str(d)]["wsum"] += float(WTd[fgt].sum()); agg[str(d)]["wsum_hl"] += float(WTd[hlt].sum())
            agg["nosup"][str(d)] += int(((~sup[d]) & fgt).sum())
            agg["nosup_hl"][str(d)] += int(((~sup[d]) & hlt).sum())
        agg["n_paths"] += int(fg.sum()); agg["n_hl"] += int(hl.sum())
        pf = {"j": j, "rot": rid, "le_rel_err": Le_err,
              "fg_total_2": lum(agg["2"]["tot"]).item(), "fg_total_8": lum(agg["8"]["tot"]).item()}
        agg["per_frame"].append(pf)
        fg2 = float(lum((bs[2] * WTd[None, :, :])[:, fgt, :]).sum())
        fg8 = float(lum((bs[8] * WTd[None, :, :])[:, fgt, :]).sum())
        print(j, "rot", rid, "Le err d2/d8", round(Le_err[2], 6), round(Le_err[8], 6),
              "fg ratio_2/8", round(fg2 / max(fg8, 1e-12), 4), flush=True)
    # frame-5 depth-2 dump validation and path comparison
    z2 = None
    for f in sorted(os.listdir(OUT)):
        if f.startswith("objdump2_005_") and f.endswith(".npz"):
            with np.load(os.path.join(OUT, f)) as z:
                z2 = {k: z[k] for k in ("p", "wi", "w", "Le", "px", "py")}
    z8 = None
    for f in sorted(os.listdir(OUT)):
        if f.startswith("objdump_005_") and f.endswith(".npz"):
            with np.load(os.path.join(OUT, f)) as z:
                z8 = {k: z[k] for k in ("p", "wi", "w", "Le", "px", "py")}
    val = {"n2": int(len(z2["p"])), "n8": int(len(z8["p"]))}
    if len(z2["p"]) == len(z8["p"]):
        val["max_abs_p"] = float(np.abs(z2["p"] - z8["p"]).max())
        val["max_abs_wi"] = float(np.abs(z2["wi"] - z8["wi"]).max())
        val["max_abs_w"] = float(np.abs(z2["w"] - z8["w"]).max())
    # offline query of the depth-2 dump at both depths
    P2 = z2["p"]; W2 = z2["wi"]; LE2 = z2["Le"]
    inv5 = rot.get_mi_transform(int(rot.rotation_ids[5])).inverse()
    q = inv5.transform_affine(mi.Point3f(*[P2[:, c].astype(np.float32) for c in range(3)]))
    dv = inv5.transform_affine(mi.Vector3f(*[(-W2[:, c]).astype(np.float32) for c in range(3)]))
    p2g = np.stack([np.asarray(q.z), np.asarray(q.x), np.asarray(q.y)], 1).astype(np.float64); p2g = (p2g * 2 - 1) * s
    d2g = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
    d2g /= np.maximum(np.linalg.norm(d2g, axis=1, keepdims=True), 1e-12)
    pg2 = torch.tensor(p2g).cuda(); dg2 = torch.tensor(d2g).cuda()
    Le2 = torch.tensor(LE2, dtype=torch.float64).cuda()
    for depth in (2, 8):
        pr = torch.zeros((len(pg2), 3), dtype=torch.float64, device="cuda")
        for st in range(0, len(pg2), 16384):
            en = min(st + 16384, len(pg2))
            js, ws = weights_for(depth, pg2[st:en], dg2[st:en])
            for jj, ww in zip(js, ws):
                v = jj >= 0; g = torch.where(v, jj, torch.zeros_like(jj))
                pr[st:en] += torch.where(v[:, None], ww[:, None] * e_rgb[g], torch.zeros_like(e_rgb[g]))
        val[f"depth{depth}_vs_depth2_dump_mean_rel"] = float(((pr - Le2).abs() /
                                                              torch.maximum(Le2.abs(), torch.full_like(Le2, 1e-9))).mean())
    # depth-2 bucket table
    rep = {"frame5_validation": val,
           "per_frame": agg["per_frame"],
           "overall": {}, "emission_share": {}}
    for d in (2, 8):
        tot = lum(agg[str(d)]["tot"]).item(); htot = lum(agg[str(d)]["hl"]).item()
        rep["overall"][str(d)] = {
            "fg_total_rgb": agg[str(d)]["tot"].tolist(), "fg_total_lum": tot,
            "hl_total_rgb": agg[str(d)]["hl"].tolist(), "hl_total_lum": htot,
            "bucket_share": (lum(agg[str(d)]["b"]) / max(tot, 1e-12)).tolist(),
            "hbucket_share": (lum(agg[str(d)]["hb"]) / max(htot, 1e-12)).tolist(),
            "nosup_fg": agg["nosup"][str(d)], "nosup_hl": agg["nosup_hl"][str(d)]}
        ee = covs[d]["e"]; nvc = covs[d]["nv"].cpu(); esc = []
        for lo, hi in EDGES:
            m = (nvc >= lo) & (nvc <= hi); esc.append(float(ee[m].sum() / ee.sum()))
        rep["emission_share"][str(d)] = esc
    rep["fg_total_ratio_2_over_8"] = (agg["2"]["tot"] / np.maximum(agg["8"]["tot"], 1e-12)).tolist()
    rep["hl_total_ratio_2_over_8"] = (agg["2"]["hl"] / np.maximum(agg["8"]["hl"], 1e-12)).tolist()
    rep["fg_mean_abs_pred_diff_rgb"] = (agg["abs_sum"] / max(agg["n_paths"], 1)).tolist()
    rep["hl_mean_abs_pred_diff_rgb"] = (agg["abs_sum_hl"] / max(agg["n_hl"], 1)).tolist()
    rep["fg_weighted_abs_contrib_diff"] = agg["abs_w"].tolist()
    rep["hl_weighted_abs_contrib_diff"] = agg["abs_w_hl"].tolist()
    rep["bucket_names"] = NAMES
    json.dump(rep, open(os.path.join(OUT, "query_depth_36.json"), "w"), indent=2)
    print(json.dumps({"frame5_validation": val, "overall": rep["overall"],
                      "emission_share": rep["emission_share"],
                      "rgb_ratio": {"fg": rep["fg_total_ratio_2_over_8"], "hl": rep["hl_total_ratio_2_over_8"]},
                      "pred_absdiff": {"fg": rep["fg_mean_abs_pred_diff_rgb"],
                                       "hl": rep["hl_mean_abs_pred_diff_rgb"]}}, indent=1), flush=True)


if __name__ == "__main__":
    main()
