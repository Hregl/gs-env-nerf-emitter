"""§4.54 candidate: Teapot light with Head-style bounded in-plane lamps.

Two rules, both solved on the same 164 build views with the same 1/16
stratified background + all-lamp ray budget and the same FISTA solver:

  original : the current 4,608-Gaussian geometry (4,557 shell + 51 near) with
             the radiance re-solved on the build subset.
  bounded  : the 4,557 background shell plus, for each of the seven strict
             lamps, a 3x3 grid of local Gaussians on the lamp plane inside a
             finite disk (radius from the observed blob), with the emission
             zeroed outside the disk.

The lamp geometry (points, plane normals, radii) comes from
results/teapot_lamp_geo_54/lamps.json.  Outputs both light checkpoints with
their build wall clocks and the lamp boundary metadata for the query wrapper.
"""
import argparse, json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/"
       "sdf-nerfacto/v1/config.yml")
SNAP = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
LAMPS = r"D:/projPaperNew/results/teapot_lamp_geo_54/lamps.json"
OUT = r"D:/projPaperNew/results/teapot_bounded_light_54"
C0 = 0.28209479177387814
BLOCK, STRIDE = 64, 16
POSITIONS = [4, 15, 26, 37]
GRID = 0.6      # local grid extent as a fraction of the lamp radius
SIG = 0.45      # local Gaussian sigma as a fraction of the lamp radius
FISTA = 20000


def make_local(lamps, s):
    """Local Gaussians and their per-lamp boundary data in the GL frame."""
    centers, scales, quats, opac, lamp_id = [], [], [], [], []
    planes = []
    for li, L in enumerate(lamps):
        P = np.array(L["P"], float)          # room coordinates, same frame as the light
        n = np.array(L["normal_toward_centre"], float)
        n = n / np.linalg.norm(n)
        tmp = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(n, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        r_l = float(L["radius_room_median"])
        planes.append({"P": P.tolist(), "n": n.tolist(), "e1": e1.tolist(), "e2": e2.tolist(),
                       "r": r_l, "lamp_id": li})
        for du in (-GRID, 0.0, GRID):
            for dv in (-GRID, 0.0, GRID):
                c = P + du * r_l * e1 + dv * r_l * e2
                centers.append(c)
                scales.append(np.full(3, SIG * r_l))
                quats.append([0.0, 0.0, 0.0, 1.0])
                opac.append(1.0)
                lamp_id.append(li)
    return (torch.tensor(centers, dtype=torch.float32),
            torch.tensor(scales, dtype=torch.float32),
            torch.tensor(quats, dtype=torch.float32),
            torch.tensor(opac, dtype=torch.float32),
            np.array(lamp_id), planes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["original", "bounded"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rule = args.rule
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.load_step = 1999
    cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); s = float(pipeline.scene_scale)
    dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    build = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        build += [j for j in js if j not in val]
    if args.limit:
        build = build[:args.limit]
    print(f"rule {rule}: {len(build)} build views", flush=True)
    ck = torch.load(SNAP, map_location="cpu", weights_only=False)
    cen = ck["centers"].float(); sca = ck["scales"].float(); qua = ck["quats"].float()
    opa = ck["opacities"].float()
    near = cen.norm(dim=1) < 1.2
    lamps = json.load(open(LAMPS))["lamps"]
    planes = None
    if rule == "original":
        geom = {"centers": cen, "scales": sca, "quats": qua, "opacities": opa}
        n_shell = len(cen)
        lamp_id = None
    else:
        c_l, s_l, q_l, o_l, lamp_id, planes = make_local(lamps, s)
        geom = {"centers": torch.cat([cen[~near], c_l], 0),
                "scales": torch.cat([sca[~near], s_l], 0),
                "quats": torch.cat([qua[~near], q_l], 0),
                "opacities": torch.cat([opa[~near], o_l], 0)}
        n_shell = int((~near).sum())
        print(f"bounded geometry: shell {n_shell} + local {len(c_l)}", flush=True)
    N = int(geom["centers"].shape[0])
    sh0 = torch.zeros((N, 1, 3), dtype=torch.float64)
    gs = GaussianEnv(*(geom[k].double().cuda() for k in
                       ("centers", "scales", "quats", "opacities")),
                     sh0.cuda())
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    print("N", N, "k_bin", int(ix.k_bin), "k_req", int(ix.k_req), "cand", int(qcfg.candidate_k), flush=True)
    env.set_gs(gs, qcfg, s, ix)
    centers = gs.centers.double(); scales = gs.scales.double()
    quats = gs.quats.double(); opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)
    if rule == "bounded":
        pl_P = torch.tensor([p["P"] for p in planes], dtype=torch.float64, device="cuda")
        pl_n = torch.tensor([p["n"] for p in planes], dtype=torch.float64, device="cuda")
        pl_e1 = torch.tensor([p["e1"] for p in planes], dtype=torch.float64, device="cuda")
        pl_e2 = torch.tensor([p["e2"] for p in planes], dtype=torch.float64, device="cuda")
        pl_r = torch.tensor([p["r"] for p in planes], dtype=torch.float64, device="cuda")
        lid = torch.tensor(lamp_id, dtype=torch.long, device="cuda")
        is_local = torch.zeros(N, dtype=torch.bool, device="cuda")
        is_local[n_shell:] = True
    def weights_for(o_gl, d_gl):
        idx, mask, count, fallback = ix.select(o_gl, d_gl, qcfg.candidate_k)
        if not getattr(weights_for, "_printed", False):
            print("select shape", tuple(idx.shape), flush=True); weights_for._printed = True
        if bool(fallback.any()):
            raise RuntimeError("index fallback")
        m, k = idx.shape
        cg = centers[idx]; sg = scales[idx]; rg = rotm[idx]; og = opac[idx]
        o_l = torch.einsum("mkj,mkji->mki", o_gl[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", d_gl, rg) / sg
        sup = SupportSurface("sigma3", dtype=o_gl.dtype)
        t_hit, valid = sup.hit(o_l, d_l)
        valid = valid & mask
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
            st = alive & (kk < n_valid)
            a_k = alpha.gather(1, ok[:, None]).squeeze(1)
            w = beta * a_k
            w = torch.where(st, w, torch.zeros_like(w))
            gj = idx.gather(1, ok[:, None]).squeeze(1)
            gj = torch.where(st, gj, torch.full_like(gj, -1))
            if rule == "bounded" and os.environ.get("NO_BOUNDARY", "0") != "1":
                # zero the local-Gaussian weight outside its lamp disk
                inl = gj >= n_shell
                if bool(inl.any()):
                    ri = torch.nonzero(inl).flatten()
                    gl = gj[ri] - n_shell
                    li = lid[gl]
                    oo = o_gl[ri].double(); dd = d_gl[ri].double()
                    P = pl_P[li]; nrm = pl_n[li]
                    e1 = pl_e1[li]; e2 = pl_e2[li]; rr = pl_r[li]
                    nd = (dd * nrm).sum(-1)
                    t = ((P - oo) * nrm).sum(-1) / torch.where(nd.abs() > 1e-9, nd,
                                                               torch.full_like(nd, 1e-9))
                    x = oo + t[:, None] * dd
                    dx = x - P
                    u = (dx * e1).sum(-1); v = (dx * e2).sum(-1)
                    inside = (nd > 1e-6) & (t > 0) & ((u * u + v * v) <= rr * rr)
                    w = w.clone()
                    w[ri] = torch.where(inside, w[ri], torch.zeros_like(w[ri]))
            js.append(gj); ws.append(w)
            beta = torch.where(st, beta * (1.0 - a_k), beta)
            alive = st & (beta > qcfg.transmittance_cutoff)
        return js, ws
    A = torch.zeros(N * N, dtype=torch.float64, device="cuda")
    bb = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    n_rays = n_lamp = 0
    t_obs = t_w = 0.0
    for j in build:
        td = time.time()
        img = cv2.imread(os.path.join(DATA, "images", files[j]),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)
        if mask.ndim == 3:
            mask = mask[..., 0]
        mask = mask > 128
        obs = img.mean(-1); bg = ~mask
        lamp = bg & (obs > 20.0)
        rows, cols = np.nonzero(bg)
        is_lamp = lamp[rows, cols]
        keep = is_lamp.copy(); w = np.ones(len(rows), np.float64)
        by = (rows // BLOCK) * (512 // BLOCK) + (cols // BLOCK)
        for blk in np.unique(by[~is_lamp]):
            idxb = np.nonzero((~is_lamp) & (by == blk))[0]
            if len(idxb) == 0:
                continue
            keep[idxb[::STRIDE]] = True
        w[~is_lamp] = STRIDE
        rows, cols = rows[keep], cols[keep]; w = w[keep]
        y = torch.from_numpy(img[rows, cols].astype(np.float64)).cuda()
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
        t_obs += time.time() - td
        tw = time.time(); wt = torch.from_numpy(w).double().cuda()
        for st in range(0, p_gl.shape[0], 2048):
            en = min(st + 2048, p_gl.shape[0])
            js, ws = weights_for(p_gl[st:en], d_gl[st:en])
            ww = wt[st:en]
            for jj, wws in zip(js, ws):
                valid = jj >= 0
                g = torch.where(valid, jj, torch.zeros_like(jj))
                A.index_add_(0, g * N + g, ww * wws * wws)
                bb.index_add_(0, g, (ww * wws)[:, None] * y[st:en])
            if len(js) >= 2:
                j1, w1 = js[0], ws[0]; j2, w2 = js[1], ws[1]
                v = (j1 >= 0) & (j2 >= 0)
                g1 = torch.where(v, j1, torch.zeros_like(j1)); g2 = torch.where(v, j2, torch.zeros_like(j2))
                cross = ww * (w1 * w2) * v
                A.index_add_(0, g1 * N + g2, cross); A.index_add_(0, g2 * N + g1, cross)
        t_w += time.time() - tw
        n_rays += int(p_gl.shape[0]); n_lamp += int(is_lamp.sum())
        if j % 20 == 0:
            print(f"view {j}: rays {p_gl.shape[0]} lamp {int(is_lamp.sum())} cum {n_rays} ({time.time()-t0:.0f}s)", flush=True)
    print(f"rays {n_rays} lamp {n_lamp}; obs {t_obs:.0f}s weights {t_w:.0f}s", flush=True)
    diag = torch.diagonal(A.reshape(N, N)).clone()
    ridge = 1e-8 * float(diag.mean())
    A = A.reshape(N, N) + torch.eye(N, dtype=torch.float64, device="cuda") * ridge
    A = 0.5 * (A + A.T)
    x = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    yv = x.clone(); t = 1.0
    v = torch.randn(N, dtype=torch.float64, device="cuda"); v /= v.norm()
    for _ in range(50):
        v = A @ v; L = float(v.norm()); v /= v.norm()
    L = max(L, 1e-12)
    tsolve = time.time()
    for it in range(FISTA):
        grad = A @ yv - bb
        xn = torch.clamp(yv - grad / L, min=0.0)
        tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        yv = xn + ((t - 1.0) / tn) * (xn - x)
        x = xn; t = tn
    tsolve = time.time() - tsolve
    e_est = x.clamp(min=0)
    est = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in geom.items()}
    est["sh"] = ((e_est - 0.5) / C0).float().unsqueeze(1)
    meta = {"rule": rule, "radius": 1.5, "n": int(N), "n_shell": int(n_shell),
            "n_local": int(N - n_shell), "build_views": len(build),
            "n_rays": int(n_rays), "n_lamp_rays": int(n_lamp),
            "stride": STRIDE, "block": BLOCK, "ridge": float(ridge),
            "fista_iters": FISTA, "solve_s": float(tsolve),
            "obs_s": float(t_obs), "weights_s": float(t_w),
            "build_wall_s": float(time.time() - t0)}
    if rule == "bounded":
        meta["lamp_planes"] = planes
        meta["local_lamp_ids"] = [int(v) for v in lamp_id]
    est["meta"] = meta
    p = os.path.join(OUT, f"teapot_light_{rule}.pt")
    torch.save(est, p)
    print(json.dumps({k: meta[k] for k in ("rule", "n", "n_shell", "n_local", "build_views",
                                          "n_rays", "n_lamp_rays", "solve_s", "build_wall_s")},
                     indent=1), flush=True)
    print("wrote", p, "DONE", flush=True)


if __name__ == "__main__":
    main()
