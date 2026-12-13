"""§4.42 step 2: one bounded local-lamp fit for Head.

Same 13 local Gaussians and 4,605-row shell as §4.41; a shared finite luminous
boundary (disk at the localised lamp plane, radius from the p90 observed
angular extent) masks the local Gaussians' contribution whenever a ray's
intersection with the lamp plane lies outside the disk.  The same rule is
applied in the fit and (by the forward script) in the object-shading query.
The emission is re-estimated once with the same rays and 2,000-iteration
FISTA.
"""
import json, math, os, time
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
SRC = r"D:/projPaperNew/results/head_local_lamp_41/head_local_light.pt"
EXT = r"D:/projPaperNew/results/head_light_split_41/lamp_extent.json"
OUT = r"D:/projPaperNew/results/head_bounded_lamp_42"
STRIDE, BLOCK, C0 = 16, 64, 0.28209479177387814
CEN = np.array([-0.5291722478176436, 0.04549098682058346, 0.5397215379589693])


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    t_start = time.time()
    ck = torch.load(SRC, map_location="cpu", weights_only=False)
    centers_np = ck["centers"].numpy()
    rad = np.linalg.norm(centers_np, axis=1)
    local_mask_np = rad < 1.0
    depth = float(np.linalg.norm(CEN))
    u = CEN / depth
    ext = json.load(open(EXT))
    theta = math.radians(float(np.percentile([x["theta_deg"] for x in ext], 90)))
    r_bound = depth * math.tan(theta)
    print("boundary depth", depth, "theta_deg", math.degrees(theta), "radius", r_bound,
          "local rows", int(local_mask_np.sum()), flush=True)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    N = int(gs.centers.shape[0])
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    centers_t = gs.centers.double(); scales_t = gs.scales.double()
    quats_t = gs.quats.double(); opac_t = gs.opacities.double(); rotm = quat_to_matrix(quats_t)
    local_mask = torch.from_numpy(local_mask_np).cuda()
    u_t = torch.tensor(u, dtype=torch.float64, device="cuda")
    cen_t = torch.tensor(CEN, dtype=torch.float64, device="cuda")

    def weights_for(o, d):
        idxs, mask, count, fb = ix.select(o, d, qcfg.candidate_k)
        m, k = idxs.shape
        cg = centers_t[idxs]; sg = scales_t[idxs]; rg = rotm[idxs]; og = opac_t[idxs]
        o_l = torch.einsum("mkj,mkji->mki", o[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", d, rg) / sg
        sup = SupportSurface("sigma3", dtype=o.dtype)
        th, valid = sup.hit(o_l, d_l); valid = valid & mask
        th = torch.where(valid, th, torch.full_like(th, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1); tp = -b / torch.clamp(a, min=1e-30)
        pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
        al = torch.clamp(og * dens, max=qcfg.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
        steps = max(1, min(qcfg.max_depth, k)); order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
        nv = valid.sum(1); beta = torch.ones(m, dtype=o.dtype, device=o.device); alive = nv > 0
        # boundary: plane through the lamp centre with normal u
        du = d @ u_t
        t = ((cen_t - o) @ u_t) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
        x = o + t[:, None] * d
        outside = (du > 1e-6) & (t > 0) & ((x - cen_t).norm(dim=1) > r_bound)
        js = []; ws = []
        for kk in range(steps):
            ok = order[:, kk]; sa = alive & (kk < nv); ak = al.gather(1, ok[:, None]).squeeze(1)
            w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
            gj = idxs.gather(1, ok[:, None]).squeeze(1)
            loc = local_mask[torch.where(gj >= 0, gj, torch.zeros_like(gj))]
            w = torch.where(loc & outside, torch.zeros_like(w), w)
            js.append(torch.where(sa, gj, torch.full_like(gj, -1))); ws.append(w)
            beta = torch.where(sa, beta * (1 - ak), beta); alive = sa & (beta > qcfg.transmittance_cutoff)
        return js, ws

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    A = torch.zeros(N * N, dtype=torch.float64, device="cuda"); bb = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    n_rays = n_lamp = 0
    for j in range(len(dm.mi_train_dataset)):
        name = files[j]
        img = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        obs = img.mean(-1); bg = ~m; lampj = bg & (obs > 20.0)
        rows, cols = np.nonzero(bg)
        is_lamp = lampj[rows, cols]
        keep = is_lamp.copy(); wgt = np.ones(len(rows), np.float64)
        by = (rows // BLOCK) * (512 // BLOCK) + (cols // BLOCK)
        for blk in np.unique(by[~is_lamp]):
            idxb = np.nonzero((~is_lamp) & (by == blk))[0]
            if len(idxb):
                keep[idxb[::STRIDE]] = True
        wgt[~is_lamp] = STRIDE
        rows, cols = rows[keep], cols[keep]; wgt = wgt[keep]
        y = torch.from_numpy(img[rows, cols].astype(np.float64)).cuda()
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        pos = mi.Point2f(((cols + .5) / 512).astype(np.float32), ((rows + .5) / 512).astype(np.float32))
        rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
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
        wt = torch.from_numpy(wgt).double().cuda()
        for st in range(0, len(p_gl), 16384):
            en = min(st + 16384, len(p_gl))
            js, ws = weights_for(p_gl[st:en], d_gl[st:en])
            for jj, ww in zip(js, ws):
                v = jj >= 0; g = torch.where(v, jj, torch.zeros_like(jj))
                A.index_add_(0, g * N + g, wt[st:en] * ww * ww); bb.index_add_(0, g, (wt[st:en] * ww)[:, None] * y[st:en])
            if len(js) >= 2:
                j1, w1 = js[0], ws[0]; j2, w2 = js[1], ws[1]; v = (j1 >= 0) & (j2 >= 0)
                g1 = torch.where(v, j1, torch.zeros_like(j1)); g2 = torch.where(v, j2, torch.zeros_like(j2))
                cr = wt[st:en] * (w1 * w2) * v; A.index_add_(0, g1 * N + g2, cr); A.index_add_(0, g2 * N + g1, cr)
        n_rays += len(p_gl); n_lamp += int(is_lamp.sum())
        if j % 30 == 0:
            print("view", j, "rays", n_rays, flush=True)
    t_acc = time.time()
    torch.manual_seed(0)
    diag = torch.diagonal(A.reshape(N, N)).clone(); ridge = 1e-8 * float(diag.mean())
    Am = A.reshape(N, N) + torch.eye(N, dtype=torch.float64, device="cuda") * ridge; Am = 0.5 * (Am + Am.T)
    v = torch.randn(N, dtype=torch.float64, device="cuda"); v /= v.norm()
    for _ in range(50):
        v = Am @ v; L = float(v.norm()); v /= v.norm()
    x = torch.zeros(N, 3, dtype=torch.float64, device="cuda"); yv = x.clone(); tt = 1.0
    for it in range(2000):
        gr = Am @ yv - bb; xn = torch.clamp(yv - gr / L, min=0.0)
        tn = 0.5 * (1 + (1 + 4 * tt * tt) ** 0.5); yv = xn + ((tt - 1) / tn) * (xn - x); x = xn; tt = tn
    sh = ((x - 0.5) / C0).float().unsqueeze(1)
    light = {"centers": ck["centers"], "scales": ck["scales"], "quats": ck["quats"],
             "opacities": ck["opacities"], "sh": sh,
             "meta": {"source": "Head; bounded local lamp (disk at lamp plane)",
                      "boundary_center": CEN.tolist(), "boundary_u": u.tolist(),
                      "boundary_depth": depth, "boundary_radius": r_bound,
                      "boundary_theta_deg": math.degrees(theta),
                      "n_local": int(local_mask_np.sum()), "n_rays": int(n_rays),
                      "n_lamp_rays": int(n_lamp), "fista_iters": 2000, "ridge": ridge,
                      "scene_scale": s}}
    out = os.path.join(OUT, "head_bounded_light.pt")
    torch.save(light, out)
    info = {"boundary_center": CEN.tolist(), "boundary_u": u.tolist(), "boundary_depth": depth,
            "boundary_radius": r_bound, "boundary_theta_deg": math.degrees(theta),
            "n_local": int(local_mask_np.sum()), "n_rays": int(n_rays), "n_lamp_rays": int(n_lamp),
            "emission_mean": float(x.mean()), "emission_max": float(x.max()), "ridge": ridge,
            "wall_total_s": time.time() - t_start, "wall_accum_s": t_acc - t_start, "out": out}
    json.dump(info, open(os.path.join(OUT, "fit.json"), "w"), indent=2)
    print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
