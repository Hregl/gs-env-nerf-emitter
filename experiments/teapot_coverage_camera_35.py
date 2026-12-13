"""§4.35 step 1a: per-Gaussian training coverage from the actual light-fit rays.

For each training view, rebuild exactly the rays the frozen light estimate used
(all lamp background pixels, 1/16 of the other background pixels per 64x64
block), compute the real synthesis weights on the frozen shell, and record for
each Gaussian: number of distinct views, number of distinct rotation groups
(0/90/180/270), and total weight.  Rays with no valid Gaussian support are
counted separately.  Outputs feed the object-side contribution table.
"""
import json, os, time, sys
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
BLOCK, STRIDE, N_VIEWS = 64, 16, 180
COV_DEPTH = int(os.environ.get("COV_DEPTH", "8"))


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    t0 = time.time()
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
    rids = rot.rotation_ids.cpu().numpy()
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    N = int(gs.centers.shape[0])
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=COV_DEPTH, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    centers = gs.centers.double(); scales = gs.scales.double()
    quats = gs.quats.double(); opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)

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

    n_views_1e3 = torch.zeros(N, dtype=torch.long, device="cuda")
    n_views_1e2 = torch.zeros(N, dtype=torch.long, device="cuda")
    tot_w = torch.zeros(N, dtype=torch.float64, device="cuda")
    group_seen_1e3 = torch.zeros((4, N), dtype=torch.bool, device="cuda")
    ray_stats, total_rays, total_nosupport, total_fallback = [], 0, 0, 0
    for j in range(N_VIEWS):
        td = time.time()
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", train_files[j].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        obs = img.mean(-1); bg = ~mask; lamp = bg & (obs > 20.0)
        rows, cols = np.nonzero(bg)
        is_lamp = lamp[rows, cols]
        keep = is_lamp.copy()
        by = (rows // BLOCK) * (512 // BLOCK) + (cols // BLOCK)
        for blk in np.unique(by[~is_lamp]):
            idxb = np.nonzero((~is_lamp) & (by == blk))[0]
            if len(idxb):
                keep[idxb[::STRIDE]] = True
        rows, cols = rows[keep], cols[keep]
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        pos = mi.Point2f(((cols + 0.5) / 512.0).astype(np.float32),
                         ((rows + 0.5) / 512.0).astype(np.float32))
        rays, _ = sensor.sample_ray(0.0, 0.0, pos, mi.Point2f(0.5, 0.5))
        o = np.asarray(rays.o).reshape(-1, 3).astype(np.float32)
        d = np.asarray(rays.d).reshape(-1, 3).astype(np.float32)
        inv = env.world_transform().inverse()
        p = inv.transform_affine(mi.Point3f(*[o[:, c] for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[d[:, c] for c in range(3)]))
        p_gl = torch.stack([torch.from_numpy(np.asarray(p.z)).double(),
                            torch.from_numpy(np.asarray(p.x)).double(),
                            torch.from_numpy(np.asarray(p.y)).double()], 1).cuda()
        p_gl = (p_gl * 2 - 1) * s
        d_gl = torch.stack([torch.from_numpy(np.asarray(dv.z)).double(),
                            torch.from_numpy(np.asarray(dv.x)).double(),
                            torch.from_numpy(np.asarray(dv.y)).double()], 1).cuda()
        seen3 = torch.zeros(N, dtype=torch.bool, device="cuda")
        seen2 = torch.zeros(N, dtype=torch.bool, device="cuda")
        nosup = 0; nfb = 0; nr = int(p_gl.shape[0])
        for st in range(0, nr, 16384):
            en = min(st + 16384, nr)
            js, ws, fb = weights_for(p_gl[st:en], d_gl[st:en])
            nfb += int(fb.sum())
            any_support = torch.zeros(en - st, dtype=torch.bool, device="cuda")
            for jj, ww in zip(js, ws):
                v = jj >= 0
                any_support |= v
                tot_w.scatter_add_(0, torch.where(v, jj, torch.zeros_like(jj)),
                                   torch.where(v, ww, torch.zeros_like(ww)))
                m3 = v & (ww > 1e-3); m2 = v & (ww > 1e-2)
                if bool(m3.any()):
                    seen3[torch.unique(jj[m3])] = True
                if bool(m2.any()):
                    seen2[torch.unique(jj[m2])] = True
            nosup += int((~any_support).sum())
        n_views_1e3 += seen3.long(); n_views_1e2 += seen2.long()
        rid = int(rids[j]); group_seen_1e3[rid] |= seen3
        total_rays += nr; total_nosupport += nosup; total_fallback += nfb
        ray_stats.append({"j": j, "rot": rid, "rays": nr, "lamp": int(is_lamp.sum()),
                          "no_support": nosup, "fallback": nfb,
                          "gaussians_seen_1e-3": int(seen3.sum()), "gaussians_seen_1e-2": int(seen2.sum())})
        if j % 20 == 0:
            print(f"view {j}: rays {nr}, no-support {nosup}, seen {int(seen3.sum())} ({time.time()-t0:.0f}s)", flush=True)
    n_groups = group_seen_1e3.long().sum(0)
    n_groups_1e2 = torch.zeros(N, dtype=torch.long, device="cuda")
    # second threshold groups: recompute from a 4xN boolean is not stored for 1e-2;
    # store the group count for 1e-3 only (primary), 1e-2 view counts as sensitivity.
    sh = ck["sh"].double().cuda()
    e = torch.clamp(0.5 + C0 * sh, min=0).mean(-1)
    np.savez(os.path.join(OUT, f"camera_coverage_depth{COV_DEPTH}.npz"),
             n_views_1e3=n_views_1e3.cpu().numpy(), n_views_1e2=n_views_1e2.cpu().numpy(),
             n_groups_1e3=n_groups.cpu().numpy(), total_weight=tot_w.cpu().numpy(),
             emission=e.cpu().numpy(), rotation_ids=rids,
             group_seen_1e3=group_seen_1e3.cpu().numpy())
    nv = n_views_1e3.cpu().numpy(); ng = n_groups.cpu().numpy(); ee = e.cpu().numpy()
    def q(a, p):
        return float(np.quantile(a.astype(np.float64), p))
    rep = {
        "n_views": N_VIEWS, "n_rays": total_rays, "no_support_rays": total_nosupport,
        "fallback_rays": total_fallback,
        "views_with_no_support": int(sum(1 for r in ray_stats if r["no_support"] > 0)),
        "n_views_threshold_1e-3": {"min": int(nv.min()), "p10": q(nv, .1), "median": q(nv, .5),
                                   "p90": q(nv, .9), "max": int(nv.max())},
        "n_views_threshold_1e-2": {"min": int(n_views_1e2.cpu().numpy().min()),
                                   "p10": q(n_views_1e2.cpu().numpy(), .1),
                                   "median": q(n_views_1e2.cpu().numpy(), .5),
                                   "p90": q(n_views_1e2.cpu().numpy(), .9),
                                   "max": int(n_views_1e2.cpu().numpy().max())},
        "n_groups_threshold_1e-3": {"hist": {str(int(k)): int(v) for k, v in
                                             zip(*np.unique(ng, return_counts=True))}},
        "gaussians_with_zero_views": int((nv == 0).sum()),
        "gaussians_with_lt3_views": int((nv < 3).sum()),
        "gaussians_with_lt6_views": int((nv < 6).sum()),
        "gaussians_with_all4_groups": int((ng == 4).sum()),
        "emission_of_low_coverage": {},
        "query_depth": COV_DEPTH, "query_note": "coverage computed under the query depth of the entry under test",
        "rotation_groups": [float(x) for x in rot.unique_rotations],
        "rotation_frames": {str(int(k)): int(v) for k, v in zip(*np.unique(rids, return_counts=True))},
        "per_view": ray_stats}
    for tag, m in (("zero_views", nv == 0), ("1_2_views", (nv >= 1) & (nv <= 2)),
                   ("3_5_views", (nv >= 3) & (nv <= 5)), ("6_11_views", (nv >= 6) & (nv <= 11)),
                   ("12_23_views", (nv >= 12) & (nv <= 23)), ("24plus_views", nv >= 24)):
        rep["emission_of_low_coverage"][tag] = {
            "n": int(m.sum()), "emission_sum": float(ee[m].sum()),
            "emission_share": float(ee[m].sum() / max(ee.sum(), 1e-12))}
    json.dump(rep, open(os.path.join(OUT, f"camera_coverage_depth{COV_DEPTH}.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("n_rays", "no_support_rays", "fallback_rays",
                                          "n_views_threshold_1e-3", "n_views_threshold_1e-2",
                                          "n_groups_threshold_1e-3", "gaussians_with_zero_views",
                                          "gaussians_with_lt3_views", "gaussians_with_lt6_views",
                                          "gaussians_with_all4_groups", "emission_of_low_coverage")}, indent=1), flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
