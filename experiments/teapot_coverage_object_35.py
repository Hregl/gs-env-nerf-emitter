"""§4.35 step 1b: object-side shading contribution by camera-side coverage.

For 16 training frames (4 per rotation group), dump the real surface shading
paths of the u320 checkpoint and re-query the frozen GS light with per-Gaussian
weights.  Each path's environment radiance is split by the camera-side
coverage bucket of its contributing Gaussians (number of training views).  The
per-path reconstruction is validated against the dumped Le, and the
contributions are reported for the foreground and the top-10% highlight.
"""
import json, os, sys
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
BUCKET_EDGES = [(0, 5), (6, 11), (12, 23), (24, 32), (33, 42), (43, 53), (54, 10 ** 9)]
BUCKET_NAMES = ["0-5", "6-11", "12-23", "24-32", "33-42", "43-53", "54+"]


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def main():
    os.makedirs(OUT, exist_ok=True)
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
    env = scene.environment()
    s = float(pipeline.scene_scale)
    dm = pipeline.datamanager
    rot = pipeline.rotater
    train_files = [os.path.basename(str(x))
                   for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    N = int(gs.centers.shape[0])
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    centers = gs.centers.double(); scales = gs.scales.double()
    quats = gs.quats.double(); opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)
    e_rgb = torch.clamp(0.5 + C0 * ck["sh"].double().cuda(), min=0)  # (N,1,3) -> broadcast
    e_rgb = e_rgb[:, 0, :]
    cov = np.load(COV)
    nv = torch.from_numpy(cov["n_views_1e3"]).long().cuda()
    bidx = torch.zeros(N, dtype=torch.long, device="cuda")
    for b, (lo, hi) in enumerate(BUCKET_EDGES):
        bidx[(nv >= lo) & (nv <= hi)] = b
    B = len(BUCKET_EDGES)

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
        return js, ws, fallback

    rep = {"frames": [], "bucket_names": BUCKET_NAMES, "n_frames": len(FRAMES)}
    agg = {"total": np.zeros(3), "buckets": np.zeros((B, 3)), "highlight": np.zeros(3),
           "hbuckets": np.zeros((B, 3)), "n_paths": 0, "n_nosupport": 0,
           "n_hl_paths": 0, "n_hl_nosupport": 0, "le_err": [], "le_ratio": []}
    for j in FRAMES:
        rid = int(rot.rotation_ids[j])
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", train_files[j].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        ref_lum = lum(img)
        thr = np.quantile(ref_lum[mask], 0.9)
        hlmap = mask & (ref_lum >= thr)
        sensor = dm.mi_train_sensor_generator(j)
        rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        T = rot.get_mi_transform(rid)
        inv = T.inverse()
        pre = os.path.join(OUT, f"objdump_{j:03d}_")
        for f in os.listdir(OUT):
            if f.startswith(f"objdump_{j:03d}_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        _ = render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
        os.environ.pop("HL_DUMP", None)
        P, W, WT, LE, PX, PY, GW = [], [], [], [], [], [], []
        for f in sorted(os.listdir(OUT)):
            if f.startswith(f"objdump_{j:03d}_") and f.endswith(".npz"):
                with np.load(os.path.join(OUT, f)) as z:
                    P.append(z["p"]); W.append(z["wi"]); WT.append(z["w"]); LE.append(z["Le"])
                    PX.append(z["px"]); PY.append(z["py"]); GW.append(z["gw"])
        P = np.concatenate(P); W = np.concatenate(W); WT = np.concatenate(WT)
        LE = np.concatenate(LE); PX = np.concatenate(PX); PY = np.concatenate(PY); GW = np.concatenate(GW)
        ok = (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
        P, W, WT, LE, PX, PY, GW = P[ok], W[ok], WT[ok], LE[ok], PX[ok], PY[ok], GW[ok]
        fg = mask[PY, PX]
        hl = hlmap[PY, PX]
        # to global GS frame using this frame's rotation
        q = inv.transform_affine(mi.Point3f(*[P[:, c].astype(np.float32) for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[W[:, c].astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(q.z), np.asarray(q.x), np.asarray(q.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        p_gl_t = torch.tensor(p_gl).cuda(); d_gl_t = torch.tensor(d_gl).cuda()
        n = len(p_gl_t)
        bsum = torch.zeros((B, n, 3), dtype=torch.float64, device="cuda")
        le_pred = torch.zeros((n, 3), dtype=torch.float64, device="cuda")
        support = torch.zeros(n, dtype=torch.bool, device="cuda")
        for st in range(0, n, 16384):
            en = min(st + 16384, n)
            js, ws, fb = weights_for(p_gl_t[st:en], d_gl_t[st:en])
            for jj, ww in zip(js, ws):
                v = jj >= 0
                g = torch.where(v, jj, torch.zeros_like(jj))
                c = torch.where(v[:, None], ww[:, None] * e_rgb[g], torch.zeros_like(e_rgb[g]))
                bb = torch.where(v, bidx[g], torch.zeros_like(g))
                bsum[bb, torch.arange(st, en, device="cuda"), :] += c
                le_pred[st:en] += c
                support[st:en] |= v
        gwt = torch.tensor(GW, dtype=torch.float64).cuda()[:, None]
        le_err = (le_pred * gwt - torch.tensor(LE, dtype=torch.float64).cuda()).abs()
        le_den = torch.maximum(torch.tensor(LE, dtype=torch.float64).cuda().abs(),
                               torch.full_like(le_err, 1e-9))
        rep["frames"].append({"j": j, "rot": rid, "paths": int(n), "fg": int(fg.sum()), "hl": int(hl.sum()),
                              "no_support_all": int((~support).sum()),
                              "no_support_fg": int(((~support) & torch.tensor(fg).cuda()).sum()),
                              "no_support_hl": int(((~support) & torch.tensor(hl).cuda()).sum()),
                              "le_rel_err_mean": float((le_err / le_den).mean()),
                              "le_rel_err_max": float((le_err / le_den).max())})
        for tag, m in (("total", fg), ("highlight", hl)):
            mm = torch.tensor(m).cuda()
            contrib = bsum * (torch.tensor(WT, dtype=torch.float64).cuda() * gwt)[None, :, :]  # (B,n,3)
            vals = contrib.sum(1).cpu().numpy()
            total = vals.sum(0)
            if tag == "total":
                agg["total"] += total; agg["buckets"] += vals; agg["n_paths"] += int(m.sum())
                agg["n_nosupport"] += int(((~support) & mm).sum())
            else:
                agg["highlight"] += total; agg["hbuckets"] += vals; agg["n_hl_paths"] += int(m.sum())
                agg["n_hl_nosupport"] += int(((~support) & mm).sum())
            rep["frames"][-1][tag + "_bucket_lum"] = float(lum(vals).sum())
            rep["frames"][-1][tag + "_total_lum"] = float(lum(total))
            rep["frames"][-1][tag + "_shares"] = (lum(vals) / max(lum(total), 1e-12)).tolist()
        print(j, "rot", rid, "paths", n, "fg", int(fg.sum()), "hl", int(hl.sum()),
              "no-support fg", rep["frames"][-1]["no_support_fg"], "le rel err",
              round(rep["frames"][-1]["le_rel_err_mean"], 5), flush=True)
    tot = lum(agg["total"]); htot = lum(agg["highlight"])
    rep["overall"] = {
        "total_lum": float(tot), "highlight_lum": float(htot),
        "bucket_lum": lum(agg["buckets"]).tolist(),
        "bucket_share": (lum(agg["buckets"]) / max(tot, 1e-12)).tolist(),
        "hbucket_lum": lum(agg["hbuckets"]).tolist(),
        "hbucket_share": (lum(agg["hbuckets"]) / max(htot, 1e-12)).tolist(),
        "n_paths": agg["n_paths"], "n_no_support_fg": agg["n_nosupport"],
        "n_hl_paths": agg["n_hl_paths"], "n_no_support_hl": agg["n_hl_nosupport"],
        "no_support_path_share_fg": agg["n_nosupport"] / max(agg["n_paths"], 1),
        "no_support_path_share_hl": agg["n_hl_nosupport"] / max(agg["n_hl_paths"], 1)}
    # emission share by the same buckets (camera side)
    ee = torch.tensor(cov["emission"]).double()
    esc = []
    for b, (lo, hi) in enumerate(BUCKET_EDGES):
        m = (nv.cpu() >= lo) & (nv.cpu() <= hi)
        esc.append(float(ee[m].sum() / ee.sum()))
    rep["bucket_names"] = BUCKET_NAMES
    rep["emission_share_by_bucket"] = esc
    json.dump(rep, open(os.path.join(OUT, "object_contribution.json"), "w"), indent=2)
    print(json.dumps(rep["overall"], indent=1), flush=True)
    print("emission share", esc, flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
