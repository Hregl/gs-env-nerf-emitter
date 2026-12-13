"""§4.40: Head radiance fit with the geometry produced by the Teapot rule.

Solver reference is the formal Teapot endpoint file snap_2000.pt: 1/16
background sampling, 2,000 FISTA iterations, ridge 1e-8 of the diagonal mean.
Geometry: 4,608 Fibonacci directions at GL radius 1.5, the 3 rows selected by
the original bright-pixel projection rule moved to the single localised
chandelier depth.  Head training images only (180 views).
"""
import json, math, os, sys, time
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
AUDIT = r"D:/projPaperNew/results/cross_scene_lamp_40/head.json"
OUT = r"D:/projPaperNew/results/head_rule_light_40"
N, RADIUS, STRIDE, BLOCK = 4608, 1.5, 16, 64
C0 = 0.28209479177387814


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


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
    cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    train_files = [os.path.basename(str(x))
                   for x in dm.train_dataset._dataparser_outputs.image_filenames]
    audit = json.load(open(AUDIT))
    cen = np.array(audit["strict"][0]["center"])
    depth = float(np.linalg.norm(cen))
    print("chandelier depth", depth, "dir", (cen / depth).tolist(), flush=True)
    # geometry: fib shell + nearest-point depth for selected rows
    dirs = fib(N)
    blue = dirs.mean(0); blue /= np.linalg.norm(blue)
    # (single candidate; all selected rows take its depth)
    gdepth = np.full(N, depth)
    X = dirs * gdepth[:, None]
    lamp = []
    for j in range(len(dm.mi_train_dataset)):
        name = train_files[j]
        im = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        lamp.append((~m) & (im.mean(-1) > 20.0))
    c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()
    hit = np.zeros(N, np.int64)
    for j in range(len(c2w)):
        R, C = c2w[j, :3, :3], c2w[j, :3, 3]
        pc = (X - C) @ R
        front = pc[:, 2] < -1e-9
        u = 256.0 * pc[:, 0] / np.where(front, -pc[:, 2], 1.0) + 256.0
        v = -256.0 * pc[:, 1] / np.where(front, -pc[:, 2], 1.0) + 256.0
        inimg = front & (u >= 0) & (u < 512) & (v >= 0) & (v < 512)
        ui = np.clip(np.round(u).astype(int), 0, 511); vi = np.clip(np.round(v).astype(int), 0, 511)
        hit += inimg & lamp[j][vi, ui]
    sel = np.nonzero(hit >= 3)[0]
    print("selected", len(sel), "hits", hit[sel].tolist(), flush=True)
    base_scale = RADIUS * math.tan(math.sqrt(4 * math.pi / N) / 2) * 1.1
    centers = dirs * RADIUS
    scales = np.full((N, 3), base_scale)
    centers[sel] = dirs[sel] * gdepth[sel, None]
    scales[sel] = base_scale * gdepth[sel, None] / RADIUS
    geom = {"centers": torch.tensor(centers, dtype=torch.float32),
            "scales": torch.tensor(scales, dtype=torch.float32),
            "quats": torch.tensor([0., 0., 0., 1.]).repeat(N, 1),
            "opacities": torch.full((N,), 0.95), "sh": torch.zeros(N, 1, 3)}
    gs = GaussianEnv(*(geom[k].double().to("cuda") for k in ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    centers_t = gs.centers.double(); scales_t = gs.scales.double()
    quats_t = gs.quats.double(); opac_t = gs.opacities.double(); rotm = quat_to_matrix(quats_t)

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
        js = []; ws = []
        for kk in range(steps):
            ok = order[:, kk]; sa = alive & (kk < nv); ak = al.gather(1, ok[:, None]).squeeze(1)
            w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w)); gj = idxs.gather(1, ok[:, None]).squeeze(1)
            js.append(torch.where(sa, gj, torch.full_like(gj, -1))); ws.append(w)
            beta = torch.where(sa, beta * (1 - ak), beta); alive = sa & (beta > qcfg.transmittance_cutoff)
        return js, ws

    A = torch.zeros(N * N, dtype=torch.float64, device="cuda"); bb = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    n_rays = n_lamp = 0
    for j in range(len(dm.mi_train_dataset)):
        name = train_files[j]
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
            print("view", j, "rays", n_rays, "lamp", n_lamp, flush=True)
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
    light = {"centers": geom["centers"], "scales": geom["scales"], "quats": geom["quats"],
             "opacities": geom["opacities"], "sh": sh,
             "meta": {"source": "Head; Teapot rule geometry (4608 fib, r=1.5, bright-hit selection)",
                      "n_selected": int(len(sel)), "selected_hits": [int(h) for h in hit[sel]],
                      "depth": depth, "n_rays": int(n_rays), "n_lamp_rays": int(n_lamp),
                      "stride": STRIDE, "block": BLOCK, "radius": RADIUS, "fista_iters": 2000,
                      "ridge": ridge, "scene_scale": s}}
    out = os.path.join(OUT, "head_rule_light.pt")
    torch.save(light, out)
    info = {"n_rays": int(n_rays), "n_lamp_rays": int(n_lamp), "n_selected": int(len(sel)),
            "selected_hits": [int(h) for h in hit[sel]], "depth": depth,
            "emission_mean": float(x.mean()), "emission_max": float(x.max()),
            "ridge": ridge, "L": L, "wall_accum_s": t_acc - t0, "wall_total_s": time.time() - t0,
            "out": out, "candidate": audit["strict"][0]}
    json.dump(info, open(os.path.join(OUT, "fit.json"), "w"), indent=2)
    print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
