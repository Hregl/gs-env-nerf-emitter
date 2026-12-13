"""§4.43 step 1: true internal validation split and a 164-frame disk light.

Selects 4 fully visible lamp frames per rotation group (16 validation views),
excludes them from the lamp localisation, the angular-extent p90 and the
NNLS, rebuilds the bounded disk light from the remaining 164 training views,
and records the disk geometry.  The previous 8 diagnostic frames and the 20
test views are untouched.
"""
import itertools, json, math, os, time
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
OUT = r"D:/projPaperNew/results/head_geom_split_43"
N, RADIUS, STRIDE, BLOCK, C0 = 4608, 1.5, 16, 64, 0.28209479177387814
TOL_PX, MIN_SUPPORT, MIN_FRAC, BRIGHT = 15.0, 4, 0.30, 20.0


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
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(c2w))]
    n_frames = len(c2w)
    # observations and fully visible bright components
    lums, masks = {}, {}
    comps = {}
    for j in range(n_frames):
        im = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        mk = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                        cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        lums[j] = im.mean(-1); masks[j] = mk
        b = ((~mk) & (lums[j] > 20.0)).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(b, 8)
        lst = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 50 or x <= 2 or y <= 2 or x + w >= 510 or y + h >= 510:
                continue
            ys, xs = np.nonzero(lab == i)
            lst.append({"area": int(a), "cx": float(xs.mean()), "cy": float(ys.mean()),
                        "r_px": float(np.sqrt(a / np.pi))})
        comps[j] = lst
    # size-stratified, fully visible validation frames (one largest component per frame)
    per_frame = {}
    for j in range(n_frames):
        if comps[j]:
            c = max(comps[j], key=lambda z: z["area"])
            per_frame[j] = c
    val = []
    for g in sorted(set(rots)):
        cand = sorted([(per_frame[j]["area"], j) for j in per_frame if rots[j] == g])
        if len(cand) < 4:
            val += [j for _, j in cand]
            continue
        idx = sorted(set(int(round(q * (len(cand) - 1))) for q in (0.2, 0.45, 0.7, 0.9)))
        while len(idx) < 4:
            for i in range(len(cand)):
                if i not in idx:
                    idx.append(i); break
            idx = sorted(set(idx))
        val += [cand[i][1] for i in idx[:4]]
    val = sorted(set(val))
    train = [j for j in range(n_frames) if j not in val]
    print("val", val, "train n", len(train), flush=True)
    # detection (same thresholds as the Teapot rule)
    bulbs = []
    for j in train:
        lum = lums[j]
        b = ((lum > 60) & (~masks[j])).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(b, 8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 15 or lum[lab == i].max() < 75:
                continue
            if x <= 2 or y <= 2 or x + w >= 510 or y + h >= 510:
                continue
            ys, xs = np.nonzero(lab == i)
            M = c2w[j]
            cam = np.array([(xs.mean() - 256.0) / 256.0, -(ys.mean() - 256.0) / 256.0, -1.0])
            dd = M[:3, :3] @ cam; dd /= np.linalg.norm(dd)
            bulbs.append({"j": j, "rot": rots[j], "C": M[:3, 3], "d": dd})
    def intersect(a, b):
        o1, d1, o2, d2 = a["C"], a["d"], b["C"], b["d"]
        w0 = o1 - o2; B = d1 @ d2; D = d1 @ w0; E = d2 @ w0
        den = 1.0 - B * B
        if abs(den) < 1e-9:
            return None
        s_ = (B * E - D) / den; t_ = (E - B * D) / den
        if s_ < 0.05 or t_ < 0.05:
            return None
        p1, p2 = o1 + s_ * d1, o2 + t_ * d2
        return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))
    groups = {}
    for r in sorted(set(rots)):
        group = [j for j in train if rots[j] == r]
        sub = [b for b in bulbs if b["rot"] == r]
        pts = []
        for a, b in itertools.combinations(sub, 2):
            if a["j"] == b["j"] or np.linalg.norm(a["C"] - b["C"]) < 0.25:
                continue
            hit = intersect(a, b)
            if hit is not None and hit[1] < 0.03:
                pts.append(hit[0])
        pts = np.array(pts) if pts else np.zeros((0, 3))
        clusters = []
        if len(pts):
            used = np.zeros(len(pts), bool)
            for i in range(len(pts)):
                if used[i]:
                    continue
                members = [i]; used[i] = True; changed = True
                while changed:
                    changed = False
                    cen = np.mean(pts[members], 0)
                    for k in range(len(pts)):
                        if not used[k] and np.linalg.norm(pts[k] - cen) < 0.06:
                            members.append(k); used[k] = True; changed = True
                clusters.append((np.mean(pts[members], 0), len(members)))
        accepted = []
        for cen, num in sorted(clusters, key=lambda c: -c[1]):
            valid = support = 0; errs = []
            for j in group:
                M = c2w[j]; pc = (cen - M[:3, 3]) @ M[:3, :3]
                if pc[2] >= -1e-6:
                    continue
                u = 256 * pc[0] / (-pc[2]) + 256; v = -256 * pc[1] / (-pc[2]) + 256
                if not (0 <= u < 512 and 0 <= v < 512):
                    continue
                xi, yi = int(round(u)), int(round(v))
                if not (0 <= xi < 512 and 0 <= yi < 512) or masks[j][yi, xi]:
                    continue
                valid += 1
                cand = [b for b in sub if b["j"] == j]
                # reproject component centroids
                e = np.inf
                for c in comps.get(j, []):
                    e = min(e, np.hypot(c["cx"] - u, c["cy"] - v))
                errs.append(e)
                if e < TOL_PX and lums[j][yi, xi] > BRIGHT:
                    support += 1
            if valid and support >= MIN_SUPPORT and support / valid >= MIN_FRAC:
                accepted.append({"center": [float(x) for x in cen], "support": int(support),
                                 "median_reproj_px": float(np.median(errs)) if errs else None})
        groups[str(int(r))] = {"n_frames": len(group), "n_components": len(sub),
                               "accepted": accepted}
    pts = []
    for g, gi in groups.items():
        for r in gi["accepted"]:
            pts.append((np.array(r["center"]), r["support"], r["median_reproj_px"], float(g)))
    pts.sort(key=lambda t: -t[1])
    merged = []
    for P, sp, er, g in pts:
        for m in merged:
            if np.linalg.norm(m["P"] - P) < 0.05:
                m["P"] = np.mean([m["P"], P], 0); m["support"] = max(m["support"], sp); m["groups"].add(g)
                break
        else:
            merged.append({"P": P, "support": sp, "groups": {g}})
    strict = [m for m in merged if m["support"] >= 8 and len(m["groups"]) >= 2]
    print("strict", [(m["support"], sorted(m["groups"]), m["P"].tolist()) for m in strict], flush=True)
    P = np.stack([m["P"] for m in strict]); depth = float(np.linalg.norm(P[0]))
    cen = P[0]; u = cen / depth
    # extent p90 from the 164 training frames, using the component nearest the projection
    ths = []
    for j in train:
        M = c2w[j]; pc = (cen - M[:3, 3]) @ M[:3, :3]
        if pc[2] >= -1e-6:
            continue
        uu = 256 * pc[0] / (-pc[2]) + 256; vv = -256 * pc[1] / (-pc[2]) + 256
        if not (0 <= uu < 512 and 0 <= vv < 512):
            continue
        for c in comps.get(j, []):
            if np.hypot(c["cx"] - uu, c["cy"] - vv) < 15:
                ths.append(c["r_px"] * 90 / 512)
    theta = float(np.percentile(ths, 90))
    print("extent n", len(ths), "theta p90", theta, flush=True)
    # local grid
    th = math.radians(theta); sig = th / 3; spacing = math.sqrt(3) * sig
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    pts_l = []
    n = int(math.ceil(th / spacing)) + 1
    for i in range(-n, n + 1):
        for k in range(-n, n + 1):
            x = (i + 0.5 * (k % 2)) * spacing; y = k * spacing * math.sqrt(3) / 2
            if math.hypot(x, y) <= th:
                d = u + x * e1 + y * e2; d /= np.linalg.norm(d); pts_l.append(d)
    local = np.array(pts_l); n_local = len(local)
    r_bound = depth * math.tan(th)
    print("n_local", n_local, "r_bound", r_bound, flush=True)
    centers_np = np.concatenate([fib(N) * RADIUS, local * depth], 0)
    scales_np = np.concatenate([np.full((N, 3), RADIUS * math.tan(math.sqrt(4 * math.pi / N) / 2) * 1.1),
                                np.full((n_local, 3), depth * math.tan(sig))], 0)
    NN = len(centers_np)
    geom = {"centers": torch.tensor(centers_np, dtype=torch.float32),
            "scales": torch.tensor(scales_np, dtype=torch.float32),
            "quats": torch.tensor([0., 0., 0., 1.]).repeat(NN, 1),
            "opacities": torch.full((NN,), 0.95), "sh": torch.zeros(NN, 1, 3)}
    gs = GaussianEnv(*(geom[k].double().to("cuda") for k in ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    centers_t = gs.centers.double(); scales_t = gs.scales.double()
    quats_t = gs.quats.double(); opac_t = gs.opacities.double(); rotm = quat_to_matrix(quats_t)
    local_mask = torch.from_numpy(np.arange(NN) >= N).cuda()
    u_t = torch.tensor(u, dtype=torch.float64, device="cuda"); cen_t = torch.tensor(cen, dtype=torch.float64, device="cuda")

    def weights_for(o, d):
        idxs, mask, count, fb = ix.select(o, d, qcfg.candidate_k)
        m, k = idxs.shape
        cg = centers_t[idxs]; sg = scales_t[idxs]; rg = rotm[idxs]; og = opac_t[idxs]
        o_l = torch.einsum("mkj,mkji->mki", o[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", d, rg) / sg
        sup = SupportSurface("sigma3", dtype=o.dtype)
        thit, valid = sup.hit(o_l, d_l); valid = valid & mask
        thit = torch.where(valid, thit, torch.full_like(thit, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1); tp = -b / torch.clamp(a, min=1e-30)
        pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
        al = torch.clamp(og * dens, max=qcfg.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
        steps = max(1, min(qcfg.max_depth, k)); order = torch.topk(thit, steps, 1, largest=False, sorted=True).indices
        nv = valid.sum(1); beta = torch.ones(m, dtype=o.dtype, device=o.device); alive = nv > 0
        du = d @ u_t; t = ((cen_t - o) @ u_t) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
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

    A = torch.zeros(NN * NN, dtype=torch.float64, device="cuda"); bb = torch.zeros(NN, 3, dtype=torch.float64, device="cuda")
    n_rays = n_lamp = 0
    for j in train:
        name = files[j]
        img = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mk = masks[j]; obs = img.mean(-1); bg = ~mk; lampj = bg & (obs > 20.0)
        rows, cols = np.nonzero(bg); is_lamp = lampj[rows, cols]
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
                A.index_add_(0, g * NN + g, wt[st:en] * ww * ww); bb.index_add_(0, g, (wt[st:en] * ww)[:, None] * y[st:en])
            if len(js) >= 2:
                j1, w1 = js[0], ws[0]; j2, w2 = js[1], ws[1]; v = (j1 >= 0) & (j2 >= 0)
                g1 = torch.where(v, j1, torch.zeros_like(j1)); g2 = torch.where(v, j2, torch.zeros_like(j2))
                cr = wt[st:en] * (w1 * w2) * v; A.index_add_(0, g1 * NN + g2, cr); A.index_add_(0, g2 * NN + g1, cr)
        n_rays += len(p_gl); n_lamp += int(is_lamp.sum())
        if j % 40 == 0:
            print("view", j, "rays", n_rays, flush=True)
    torch.manual_seed(0)
    diag = torch.diagonal(A.reshape(NN, NN)).clone(); ridge = 1e-8 * float(diag.mean())
    Am = A.reshape(NN, NN) + torch.eye(NN, dtype=torch.float64, device="cuda") * ridge; Am = 0.5 * (Am + Am.T)
    v = torch.randn(NN, dtype=torch.float64, device="cuda"); v /= v.norm()
    for _ in range(50):
        v = Am @ v; L = float(v.norm()); v /= v.norm()
    x = torch.zeros(NN, 3, dtype=torch.float64, device="cuda"); yv = x.clone(); tt = 1.0
    for it in range(2000):
        gr = Am @ yv - bb; xn = torch.clamp(yv - gr / L, min=0.0)
        tn = 0.5 * (1 + (1 + 4 * tt * tt) ** 0.5); yv = xn + ((tt - 1) / tn) * (xn - x); x = xn; tt = tn
    sh = ((x - 0.5) / C0).float().unsqueeze(1)
    light = {"centers": geom["centers"], "scales": geom["scales"], "quats": geom["quats"],
             "opacities": geom["opacities"], "sh": sh,
             "meta": {"source": "Head; 164-frame true-split bounded disk light",
                      "val_frames": val, "n_train": len(train), "n_local": int(n_local),
                      "theta_deg": theta, "r_bound": r_bound, "depth": depth,
                      "boundary_center": cen.tolist(), "boundary_u": u.tolist(),
                      "n_rays": int(n_rays), "n_lamp_rays": int(n_lamp), "fista_iters": 2000,
                      "ridge": ridge, "scene_scale": s}}
    out = os.path.join(OUT, "head_split_light.pt")
    torch.save(light, out)
    info = {"val_frames": val, "n_train": len(train), "n_local": int(n_local), "theta_deg": theta,
            "r_bound": r_bound, "depth": depth, "boundary_center": cen.tolist(),
            "boundary_u": u.tolist(), "strict": [{"center": m["P"].tolist(), "support": m["support"],
            "groups": sorted(m["groups"])} for m in strict], "n_rays": int(n_rays),
            "n_lamp_rays": int(n_lamp), "emission_mean": float(x.mean()),
            "emission_max": float(x.max()), "ridge": ridge, "out": out}
    json.dump(info, open(os.path.join(OUT, "split.json"), "w"), indent=2)
    print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
