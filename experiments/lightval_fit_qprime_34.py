"""§4.34: fit Q' once (Q's original-ray subset + six corrected up-looking views)."""
import os, json, math, sys, time
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0.0, 0.0, 1.2], np.float64)
N = 4608
R = 2.2
STRIDE = 8
N_VIEWS = 180
TARGET = np.array([0.0, 0.0, 2.1])


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED); return im[..., :3][..., ::-1].astype(np.float32)


def main():
    t0 = time.time()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    from lightval_scene import scene_dict, look_at
    from lightval_floor_value import patch_of
    cams = json.load(open(os.path.join(OUT, "cameras.json")))["centers"]
    dirs = fib(N)
    base_scale = R * math.tan(math.sqrt(4 * math.pi / N) / 2) * 1.1
    centers_np = dirs * R
    scales_np = np.full((N, 3), base_scale)
    # P geometry: paved 87-cell lamp face
    lamp_x, hy, hz, cz = -1.98, 0.5, 0.5, 0.1
    hit = centers_np[:, 0] < -1e-6
    t = np.zeros(N)
    t[hit] = (lamp_x - 0.0) / centers_np[hit, 0]
    Pf = centers_np * t[:, None]
    onface = hit & (np.abs(Pf[:, 1] - 0.0) <= hy) & (np.abs(Pf[:, 2] - cz) <= hz)
    idx = np.nonzero(onface)[0]
    cells = []
    for b in range(9):
        n = 10 if b < 6 else 9
        for c in range(n):
            cells.append((b, c, n))
    assert len(cells) == len(idx) == 87
    thick = base_scale
    for row, (b, c, n) in zip(idx, cells):
        sy = 1.0 / n; sz = 1.0 / 9
        centers_np[row] = [lamp_x + 0.005, -0.5 + (c + 0.5) * sy, -0.4 + (b + 0.5) * sz]
        scales_np[row] = [thick, sy / 2, sz / 2]
    geom = {"centers": torch.tensor(centers_np, dtype=torch.float32),
            "scales": torch.tensor(scales_np, dtype=torch.float32),
            "quats": torch.tensor([0., 0., 0., 1.]).repeat(N, 1),
            "opacities": torch.full((N,), 0.95),
            "sh": torch.zeros(N, 1, 3)}
    gs = GaussianEnv(*(geom[k].double().to("cuda") for k in ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    centers = gs.centers.double(); scales = gs.scales.double(); quats = gs.quats.double(); opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)

    def weights_for(o, d):
        idxs, mask, count, fallback = ix.select(o, d, qcfg.candidate_k)
        good = ~fallback
        m, k = idxs.shape
        cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
        o_l = torch.einsum("mkj,mkji->mki", o[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", d, rg) / sg
        sup = SupportSurface("sigma3", dtype=o.dtype)
        t_hit, valid = sup.hit(o_l, d_l); valid = valid & mask
        t_hit = torch.where(valid, t_hit, torch.full_like(t_hit, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        tt = -b / torch.clamp(a, min=1e-30); p = o_l + tt[..., None] * d_l
        dens = torch.exp(-0.5 * (p * p).sum(-1))
        alpha = torch.clamp(og * dens, max=qcfg.alpha_clamp); alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        steps = max(1, min(qcfg.max_depth, k)); order = torch.topk(t_hit, steps, 1, largest=False, sorted=True).indices
        nv = valid.sum(1); beta = torch.ones(m, dtype=o.dtype, device=o.device); alive = nv > 0
        js = []; ws = []
        for kk in range(steps):
            ok = order[:, kk]; sa = alive & (kk < nv); ak = alpha.gather(1, ok[:, None]).squeeze(1)
            w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w)); gj = idxs.gather(1, ok[:, None]).squeeze(1)
            w = torch.where(good, w, torch.zeros_like(w))
            js.append(torch.where(sa, gj, torch.full_like(gj, -1))); ws.append(w)
            beta = torch.where(sa, beta * (1 - ak), beta); alive = sa & (beta > qcfg.transmittance_cutoff)
        return js, ws

    A = torch.zeros(N * N, dtype=torch.float64, device="cuda"); bb = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    n_rays = 0
    for j in range(N_VIEWS):
        img = exr(os.path.join(OUT, "images", f"{j:04d}.exr"))
        C = np.array(cams[j])
        sc = mi.load_dict(scene_dict(look_at(C, CENTER)))
        sensor = sc.sensors()[0]
        yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]
        yy = yy.ravel(); xx = xx.ravel()
        pos = mi.Point2f(((xx + 0.5) / 512.0).astype(np.float32), ((yy + 0.5) / 512.0).astype(np.float32))
        rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
        o = np.asarray(rays.o).reshape(-1, 3).astype(np.float64) - CENTER
        d = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
        yv = torch.from_numpy(img[yy, xx].astype(np.float64)).cuda()
        keep = np.arange(len(o)) % 30 != 0
        o, d, yv = o[keep], d[keep], yv[torch.from_numpy(keep).cuda()]
        o_t = torch.from_numpy(o).double().cuda(); d_t = torch.from_numpy(d).double().cuda()
        for st in range(0, len(o_t), 16384):
            en = min(st + 16384, len(o_t))
            js, ws = weights_for(o_t[st:en], d_t[st:en])
            for jj, ww in zip(js, ws):
                v = jj >= 0; g = torch.where(v, jj, torch.zeros_like(jj))
                A.index_add_(0, g * N + g, ww * ww); bb.index_add_(0, g, ww[:, None] * yv[st:en])
            if len(js) >= 2:
                j1, w1 = js[0], ws[0]; j2, w2 = js[1], ws[1]; v = (j1 >= 0) & (j2 >= 0)
                g1 = torch.where(v, j1, torch.zeros_like(j1)); g2 = torch.where(v, j2, torch.zeros_like(j2))
                cr = w1 * w2 * v; A.index_add_(0, g1 * N + g2, cr); A.index_add_(0, g2 * N + g1, cr)
        n_rays += len(o_t)
        if j % 30 == 0:
            print("view", j, "rays", n_rays, flush=True)
    # six corrected up-looking views: all 4096 rays each
    up_cells = 0
    for k in range(6):
        img = exr(os.path.join(OUT, "images_extra_up", f"{k:04d}.exr"))
        pose = np.array(json.load(open(os.path.join(OUT, "extra_views.json")))["poses"][k])
        T = mi.ScalarTransform4f.look_at(origin=[float(c) for c in pose],
                                         target=[float(c) for c in TARGET], up=[0., 0., 1.])
        sc = mi.load_dict(scene_dict(T))
        sensor = sc.sensors()[0]
        yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]
        yy = yy.ravel(); xx = xx.ravel()
        pos = mi.Point2f(((xx + .5) / 512).astype(np.float32), ((yy + .5) / 512).astype(np.float32))
        rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
        si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        pidp = patch_of(ph)
        up_cells += int((vis & ((pidp == 20) | (pidp == 22))).sum())
        o = np.asarray(rays.o).reshape(-1, 3).astype(np.float64) - CENTER
        d = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
        yv = torch.from_numpy(img[yy, xx].astype(np.float64)).cuda()
        o_t = torch.from_numpy(o).double().cuda(); d_t = torch.from_numpy(d).double().cuda()
        for st in range(0, len(o_t), 16384):
            en = min(st + 16384, len(o_t))
            js, ws = weights_for(o_t[st:en], d_t[st:en])
            for jj, ww in zip(js, ws):
                v = jj >= 0; g = torch.where(v, jj, torch.zeros_like(jj))
                A.index_add_(0, g * N + g, ww * ww); bb.index_add_(0, g, ww[:, None] * yv[st:en])
            if len(js) >= 2:
                j1, w1 = js[0], ws[0]; j2, w2 = js[1], ws[1]; v = (j1 >= 0) & (j2 >= 0)
                g1 = torch.where(v, j1, torch.zeros_like(j1)); g2 = torch.where(v, j2, torch.zeros_like(j2))
                cr = w1 * w2 * v; A.index_add_(0, g1 * N + g2, cr); A.index_add_(0, g2 * N + g1, cr)
        n_rays += len(o_t)
        print("up view", k, "rays", n_rays, "ceiling so far", up_cells, flush=True)
    assert n_rays == 737196, n_rays
    t_acc = time.time()
    torch.manual_seed(0)
    diag = torch.diagonal(A.reshape(N, N)).clone(); ridge = 1e-8 * float(diag.mean())
    Am = A.reshape(N, N) + torch.eye(N, dtype=torch.float64, device="cuda") * ridge; Am = 0.5 * (Am + Am.T)
    v = torch.randn(N, dtype=torch.float64, device="cuda"); v /= v.norm()
    for _ in range(50):
        v = Am @ v; L = float(v.norm()); v /= v.norm()
    x = torch.zeros(N, 3, dtype=torch.float64, device="cuda"); yv2 = x.clone(); tt = 1.0
    for it in range(2000):
        gr = Am @ yv2 - bb; xn = torch.clamp(yv2 - gr / L, min=0.0)
        tn = 0.5 * (1 + (1 + 4 * tt * tt) ** 0.5); yv2 = xn + ((tt - 1) / tn) * (xn - x); x = xn; tt = tn
    t_done = time.time()
    sh = ((x - 0.5) / 0.28209479177387814).float().unsqueeze(1)
    light = {"centers": geom["centers"], "scales": geom["scales"], "quats": geom["quats"],
             "opacities": geom["opacities"], "sh": sh,
             "meta": {"source": "lightval synthetic room; P geometry; Q ray budget; 6 corrected up views",
                      "n_views": N_VIEWS, "n_rays": int(n_rays), "stride": STRIDE, "radius": R, "scale": base_scale,
                      "extra": "images_extra_up, ceiling-hit rays %d" % up_cells}}
    torch.save(light, os.path.join(OUT, "gs_light_Qp.pt"))
    info = {"n_rays": int(n_rays), "extra_ceiling_rays": int(up_cells),
            "emission_mean": float(x.mean()), "emission_max": float(x.max()), "ridge": ridge, "L": L,
            "wall_total_s": t_done - t0, "wall_accum_s": t_acc - t0, "wall_solve_s": t_done - t_acc}
    json.dump(info, open(os.path.join(OUT, "fit_Qp.json"), "w"), indent=2)
    print("fit Q' done", json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
