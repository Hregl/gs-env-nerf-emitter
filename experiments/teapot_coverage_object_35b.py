"""§4.35 step 1b (corrected): object-side contribution by coverage bucket.

Uses the deployed emitter query (max_depth=8, direction -si.wi, no guiding
factor; verified against the dumped Le at ratio 0.99997).  Reuses the cached
per-frame path dumps, splits each path's environment radiance by the
camera-side coverage bucket of its Gaussians, and reports foreground and
top-10% highlight shares.  Also checks the per-pixel closure against a 1-spp
render for one frame.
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
COV = r"D:/projPaperNew/results/teapot_coverage_35/camera_coverage.npz"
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
    from nerfstudio.utils.mi_util import render_aggregate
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
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    train_files = [os.path.basename(str(x))
                   for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    N = int(gs.centers.shape[0])
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=8, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    centers = gs.centers.double(); scales = gs.scales.double()
    quats = gs.quats.double(); opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)
    e_rgb = torch.clamp(0.5 + C0 * ck["sh"].double().cuda(), min=0)[:, 0, :]
    cov = np.load(COV)
    nv = torch.from_numpy(cov["n_views_1e3"]).long().cuda()
    bidx = torch.zeros(N, dtype=torch.long, device="cuda")
    for b, (lo, hi) in enumerate(EDGES):
        bidx[(nv >= lo) & (nv <= hi)] = b
    B = len(EDGES)

    def weights_for(o_gl, d_gl):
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

    agg = {"total": np.zeros(3), "buckets": np.zeros((B, 3)), "hl": np.zeros(3), "hbuckets": np.zeros((B, 3)),
           "n_fg": 0, "n_hl": 0, "n_nosup_fg": 0, "n_nosup_hl": 0, "le_err": [], "per_frame": []}
    for j in FRAMES:
        rid = int(rot.rotation_ids[j])
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", train_files[j].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        ref_lum = lum(img); thr = np.quantile(ref_lum[mask], 0.9); hlmap = mask & (ref_lum >= thr)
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
        T = rot.get_mi_transform(rid); inv = T.inverse()
        q = inv.transform_affine(mi.Point3f(*[P[:, c].astype(np.float32) for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[(-W[:, c]).astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(q.z), np.asarray(q.x), np.asarray(q.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        pg = torch.tensor(p_gl).cuda(); dg = torch.tensor(d_gl).cuda()
        n = len(pg)
        bsum = torch.zeros((B, n, 3), dtype=torch.float64, device="cuda")
        pred = torch.zeros((n, 3), dtype=torch.float64, device="cuda")
        support = torch.zeros(n, dtype=torch.bool, device="cuda")
        for st in range(0, n, 16384):
            en = min(st + 16384, n)
            js, ws = weights_for(pg[st:en], dg[st:en])
            for jj, ww in zip(js, ws):
                v = jj >= 0
                g = torch.where(v, jj, torch.zeros_like(jj))
                c = torch.where(v[:, None], ww[:, None] * e_rgb[g], torch.zeros_like(e_rgb[g]))
                bb = torch.where(v, bidx[g], torch.zeros_like(g))
                bsum[bb, torch.arange(st, en, device="cuda"), :] += c
                pred[st:en] += c
                support[st:en] |= v
        Le = torch.tensor(LE, dtype=torch.float64).cuda()
        err = (pred - Le).abs()
        den = torch.maximum(Le.abs(), torch.full_like(err, 1e-9))
        agg["le_err"].append({"j": j, "mean_rel": float((err / den).mean()),
                              "max_rel": float((err / den).max()), "mean_abs": float(err.mean())})
        WTd = torch.tensor(WT, dtype=torch.float64).cuda()
        contrib = bsum * WTd[None, :, :]  # (B,n,3)
        fgt = torch.tensor(fg).cuda(); hlt = torch.tensor(hl).cuda()
        v_fg = contrib[:, fgt, :].sum(1).cpu().numpy()
        v_hl = contrib[:, hlt, :].sum(1).cpu().numpy()
        t_fg = v_fg.sum(0); t_hl = v_hl.sum(0)
        agg["total"] += t_fg; agg["buckets"] += v_fg
        agg["hl"] += t_hl; agg["hbuckets"] += v_hl
        agg["n_fg"] += int(fg.sum()); agg["n_hl"] += int(hl.sum())
        agg["n_nosup_fg"] += int(((~support) & fgt).sum()); agg["n_nosup_hl"] += int(((~support) & hlt).sum())
        pf = {"j": j, "rot": rid, "fg": int(fg.sum()), "hl": int(hl.sum()),
              "nosup_fg": int(((~support) & fgt).sum()), "nosup_hl": int(((~support) & hlt).sum()),
              "fg_share": (lum(v_fg) / max(lum(t_fg), 1e-12)).tolist(),
              "hl_share": (lum(v_hl) / max(lum(t_hl), 1e-12)).tolist()}
        agg["per_frame"].append(pf)
        print(j, "rot", rid, "fg", int(fg.sum()), "hl", int(hl.sum()),
              "le mean rel", round(agg["le_err"][-1]["mean_rel"], 6),
              "fg shares", np.round(pf["fg_share"], 3).tolist(), flush=True)
    # per-pixel closure for one frame: dumped w*Le vs a 1-spp render with the same seed
    jchk = 5
    ridc = int(rot.rotation_ids[jchk])
    sensor = dm.mi_train_sensor_generator(jchk)
    rot.apply_sdf_scene(scene, jchk); rot.apply_mi_sensor(sensor, jchk)
    img1 = np.asarray(render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)[..., :3]).astype(np.float64)
    Pc, Wc, WTc, LEc, PXc, PYc = [], [], [], [], [], []
    for f in sorted(os.listdir(OUT)):
        if f.startswith(f"objdump_{jchk:03d}_") and f.endswith(".npz"):
            with np.load(os.path.join(OUT, f)) as z:
                Pc.append(z["p"]); Wc.append(z["wi"]); WTc.append(z["w"]); LEc.append(z["Le"])
                PXc.append(z["px"]); PYc.append(z["py"])
    PXc = np.concatenate(PXc); PYc = np.concatenate(PYc)
    okc = (PXc >= 0) & (PXc < 512) & (PYc >= 0) & (PYc < 512)
    contrib_pix = np.zeros((512, 512, 3))
    np.add.at(contrib_pix, (PYc[okc], PXc[okc]), np.concatenate(WTc)[okc] * np.concatenate(LEc)[okc])
    maskc = cv2.imread(os.path.join(DATA, "masks", train_files[jchk].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
    dchk = np.abs(contrib_pix - img1)[maskc]
    pixchk = {"j": jchk, "mean_abs": float(dchk.mean()), "max_abs": float(dchk.max()),
              "model_fg_mean": float(img1[maskc].mean()), "dump_fg_mean": float(contrib_pix[maskc].mean())}
    print("pixel closure", pixchk, flush=True)
    tot = lum(agg["total"]); htot = lum(agg["hl"])
    rep = {"query_depth": 8, "note": "emitter query: max_depth=8, direction -si.wi, no guiding factor",
           "bucket_names": NAMES,
           "overall": {
               "total_lum": float(tot), "highlight_lum": float(htot),
               "bucket_lum": lum(agg["buckets"]).tolist(),
               "bucket_share": (lum(agg["buckets"]) / max(tot, 1e-12)).tolist(),
               "hbucket_lum": lum(agg["hbuckets"]).tolist(),
               "hbucket_share": (lum(agg["hbuckets"]) / max(htot, 1e-12)).tolist(),
               "n_fg_paths": agg["n_fg"], "n_hl_paths": agg["n_hl"],
               "n_nosup_fg": agg["n_nosup_fg"], "n_nosup_hl": agg["n_nosup_hl"],
               "nosup_share_fg": agg["n_nosup_fg"] / max(agg["n_fg"], 1),
               "nosup_share_hl": agg["n_nosup_hl"] / max(agg["n_hl"], 1)},
           "le_closure": agg["le_err"], "per_frame": agg["per_frame"], "pixel_closure": pixchk}
    ee = torch.tensor(cov["emission"]).double(); nvc = nv.cpu(); esc = []
    for b, (lo, hi) in enumerate(EDGES):
        m = (nvc >= lo) & (nvc <= hi); esc.append(float(ee[m].sum() / ee.sum()))
    rep["emission_share_by_bucket"] = esc
    json.dump(rep, open(os.path.join(OUT, "object_contribution_depth8.json"), "w"), indent=2)
    print(json.dumps(rep["overall"], indent=1), flush=True)
    print("emission share", esc, flush=True)
    print("closure", [round(x["mean_rel"], 6) for x in agg["le_err"]], flush=True)


if __name__ == "__main__":
    main()
