"""§4.58 training-side near-lamp multiplier direction (51 Gaussians).

Signal: the object's training shading paths (the actual SDF surface points at
the build-view foreground pixels, a fixed 64-direction cosine set, the frozen
base colour) plus the training background classes (lamp core, 15 px ring,
ordinary background).  Representation unchanged: the original 4,608-Gaussian
light geometry, the 51 near Gaussians, the query scale.

For each foreground pixel / background ray the query is split into the shell
and the 51 near Gaussians (each with its own transmittance), giving the linear
coefficient of each near multiplier.  A small QP on the linearised SSE (bounds
|m-1| <= 0.1) minimises the foreground SSE change subject to each background
class SSE not increasing.  One candidate is saved; no validation frame is used.
"""
import argparse, json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage
from scipy.optimize import minimize

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/"
       "sdf-nerfacto/v1/eval_config.yml")
ORIG = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_original.pt"
OUT = r"D:/projPaperNew/results/teapot_near_direction_58"
C0 = 0.28209479177387814
POSITIONS = [4, 15, 26, 37]
NDIR = 64
FG_STRIDE = 8
BG_BLOCK, BG_STRIDE = 64, 16
RING_PX = 15
CORE_THR = 20.0
N_VIEWS = 16
BOUND = 0.1


def fibonacci_cosine(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    r = np.sqrt(i / n)
    phi = i * (np.pi * (3 - np.sqrt(5)))
    z = np.sqrt(np.clip(1 - i / n, 0, 1))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, default=N_VIEWS)
    args = ap.parse_args()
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
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"; cfg.load_step = 2319
    cfg.pipeline.gs_env_checkpoint = Path(ORIG); cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); s = float(pipeline.scene_scale)
    dm = pipeline.datamanager; rot = pipeline.rotater; sdf_shape = pipeline.sdf_object
    o = torch.load(ORIG, map_location="cpu", weights_only=False)
    gs = env.gs_env; ix = env.gs_index; qcfg = env.gs_cfg
    near_o = gs.centers.norm(dim=1) < 1.2
    n_near = int(near_o.sum()); n_all = int(gs.centers.shape[0])
    print("near", n_near, "of", n_all, flush=True)
    centers = gs.centers.double(); scales = gs.scales.double(); quats = gs.quats.double()
    opac = gs.opacities.double(); rotm = quat_to_matrix(quats)
    e_all = torch.clamp(0.5 + C0 * gs.sh.double(), min=0)[:, 0, :].cuda()  # (4608,3)
    e_lum = e_all.mean(-1)
    near_idx = torch.nonzero(near_o).flatten().cuda()
    slot = torch.full((n_all,), -1, dtype=torch.long, device="cuda")
    slot[near_idx] = torch.arange(n_near, device="cuda")
    e_near_lum = e_lum[near_idx]

    def query(o_gl, d_gl):
        """Returns shell luminance (m,), near coefficient luminance (m,n_near)."""
        m_all = len(o_gl)
        sh_out = torch.zeros(m_all, dtype=torch.float64, device="cuda")
        nr_out = torch.zeros((m_all, n_near), dtype=torch.float64, device="cuda")
        for st in range(0, m_all, 4096):
            en = min(st + 4096, m_all)
            oo, dd = o_gl[st:en], d_gl[st:en]
            idxs, mask, count, fb = ix.select(oo, dd, qcfg.candidate_k)
            if bool(fb.any()):
                raise RuntimeError("fallback")
            m, k = idxs.shape
            cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
            o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype)
            th, valid = sup.hit(o_l, d_l); valid = valid & mask
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
            tp = -b / torch.clamp(a, min=1e-30)
            pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=qcfg.alpha_clamp)
            al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(qcfg.max_depth, k))
            order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1)
            beta = torch.ones(m, dtype=oo.dtype, device=oo.device); alive = nv > 0
            for kk in range(steps):
                ok = order[:, kk]; sa = alive & (kk < nv)
                ak = al.gather(1, ok[:, None]).squeeze(1)
                w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                shellm = (gj >= 0) & (slot[torch.where(gj >= 0, gj, torch.zeros_like(gj))] < 0)
                sh_out[st:en] += torch.where(shellm, w * e_lum[torch.where(shellm, gj, torch.zeros_like(gj))],
                                             torch.zeros_like(w))
                nm = gj >= 0
                sl = slot[torch.where(nm, gj, torch.zeros_like(gj))]
                nm = nm & (sl >= 0)
                if bool(nm.any()):
                    ri = torch.nonzero(nm).flatten()
                    sli = sl[ri]
                    vals = w[ri] * e_near_lum[sli]
                    nr_out[st:en].index_put_((ri, sli), vals, accumulate=True)
                beta = torch.where(sa, beta * (1 - ak), beta)
                alive = sa & (beta > qcfg.transmittance_cutoff)
        return sh_out, nr_out

    # views: 4 per rotation group, spread over the build frames
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    build = {}
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        b = [j for j in js if j not in val]
        pick = [b[int(round(x))] for x in np.linspace(2, len(b) - 3, args.views // len(set(rots)))]
        build[g] = pick
    views = [j for g in sorted(build) for j in build[g]]
    print("views", [files[j] for j in views], flush=True)
    # albedo texture
    ck = torch.load(str(cfg.load_dir / "step-000002319.ckpt"), map_location="cpu", weights_only=False)["pipeline"]
    alb_vol = np.asarray(ck["principled-bsdf.base_color.volume.data"], dtype=np.float32)[..., :3]
    tex = mi.load_dict({"type": "volume", "volume": {"type": "gridvolume", "data": mi.TensorXf(alb_vol)}})
    alb_bsdf = mi.load_dict({"type": "diffuse", "reflectance": tex})
    dirs_local = torch.tensor(fibonacci_cosine(NDIR), dtype=torch.float64, device="cuda")
    C_f, r_f = [], []
    C_bg = {"core": [], "ring": [], "ordinary": []}
    r_bg = {"core": [], "ring": [], "ordinary": []}
    for j in views:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        p = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(p.parent.parent / "masks" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m is None:
            m = np.zeros((H, W), np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        # ---- foreground surface paths
        ys, xs = np.nonzero(mask)
        sel = np.arange(len(ys))[::FG_STRIDE]
        ys, xs = ys[sel], xs[sel]
        pos = mi.Point2f(((xs + .5) / W).astype(np.float32), ((ys + .5) / H).astype(np.float32))
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos, mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        tt = np.asarray(pi.t).reshape(-1); hit = np.isfinite(tt) & (tt > 0)
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        P = np.asarray(si.p).reshape(-1, 3); N = np.asarray(si.n).reshape(-1, 3)
        alb = np.asarray(alb_bsdf.eval_diffuse_reflectance(si)).reshape(-1, 3).mean(-1)
        hit = hit & np.isfinite(P).all(1) & np.isfinite(N).all(1)
        nn = N[hit]
        up = np.where(np.abs(nn[:, 2:3]) < 0.999, np.array([0., 0., 1.]), np.array([1., 0., 0.]))
        t1 = np.cross(up, nn); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(nn, t1)
        dl = dirs_local.cpu().numpy()
        D = (dl[None, :, 0:1] * t1[:, None, :] + dl[None, :, 1:2] * t2[:, None, :]
             + dl[None, :, 2:3] * nn[:, None, :]).reshape(-1, 3).astype(np.float32)
        O = np.repeat(P[hit], NDIR, axis=0)
        inv = env.world_transform().inverse()
        po = inv.transform_affine(mi.Point3f(*[O[:, c] for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[D[:, c] for c in range(3)]))
        p_gl = np.stack([np.asarray(po.z), np.asarray(po.x), np.asarray(po.y)], 1)
        p_gl = torch.tensor((p_gl * 2 - 1) * s, dtype=torch.float64, device="cuda")
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1)
        d_gl = torch.tensor(d_gl, dtype=torch.float64, device="cuda")
        d_gl = d_gl / d_gl.norm(dim=1, keepdim=True).clamp(min=1e-12)
        sh, nr = query(p_gl, d_gl)
        sh = sh.cpu().numpy().reshape(-1, NDIR).mean(1)
        nr = nr.cpu().numpy().reshape(-1, NDIR, n_near).mean(1)
        alb_h = alb[hit]
        shell_f = sh * alb_h
        c_f = nr * alb_h[:, None]
        obs_f = obs[ys[hit], xs[hit]].mean(-1).astype(np.float64)
        pred_f = shell_f + c_f.sum(1)
        # ---- background rays
        lo = obs.mean(-1); bg = ~mask
        lamp = bg & (lo > CORE_THR)
        ring = np.zeros_like(lamp)
        if lamp.any():
            ring = (cv2.dilate(lamp.astype(np.uint8), np.ones((2 * RING_PX + 1,) * 2, np.uint8)) > 0) & bg & ~lamp
        ordinary = bg & ~lamp & ~ring
        rows, cols = np.nonzero(bg)
        is_lamp = lamp[rows, cols]
        keep = is_lamp.copy(); w = np.ones(len(rows), np.float64)
        by = (rows // BG_BLOCK) * (512 // BG_BLOCK) + (cols // BG_BLOCK)
        for blk in np.unique(by[~is_lamp]):
            idxb = np.nonzero((~is_lamp) & (by == blk))[0]
            if len(idxb) == 0:
                continue
            keep[idxb[::BG_STRIDE]] = True
        rows, cols = rows[keep], cols[keep]
        posb = mi.Point2f(((cols + .5) / W).astype(np.float32), ((rows + .5) / H).astype(np.float32))
        rayb, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), posb, mi.Point2f(0.5, 0.5), mi.Bool(True))
        ob = np.asarray(rayb.o).reshape(-1, 3).astype(np.float32)
        db = np.asarray(rayb.d).reshape(-1, 3).astype(np.float32)
        pob = inv.transform_affine(mi.Point3f(*[ob[:, c] for c in range(3)]))
        dvb = inv.transform_affine(mi.Vector3f(*[db[:, c] for c in range(3)]))
        p_gb = np.stack([np.asarray(pob.z), np.asarray(pob.x), np.asarray(pob.y)], 1)
        p_gb = torch.tensor((p_gb * 2 - 1) * s, dtype=torch.float64, device="cuda")
        d_gb = np.stack([np.asarray(dvb.z), np.asarray(dvb.x), np.asarray(dvb.y)], 1)
        d_gb = torch.tensor(d_gb, dtype=torch.float64, device="cuda")
        d_gb = d_gb / d_gb.norm(dim=1, keepdim=True).clamp(min=1e-12)
        shb, nrb = query(p_gb, d_gb)
        shb = shb.cpu().numpy(); nrb = nrb.cpu().numpy()
        obsb = obs[rows, cols].mean(-1).astype(np.float64)
        predb = shb + nrb.sum(1)
        cls = np.where(lamp[rows, cols], "core", np.where(ring[rows, cols], "ring", "ordinary"))
        for cname in ("core", "ring", "ordinary"):
            selc = cls == cname
            if not selc.any():
                continue
            C_bg[cname].append(nrb[selc]); r_bg[cname].append(obsb[selc] - predb[selc])
        C_f.append(c_f); r_f.append(obs_f - pred_f)
        print(p.name, "fg", int(hit.sum()), "bg", int(len(rows)), flush=True)
    C_f = np.concatenate(C_f); r_f = np.concatenate(r_f)
    for k in C_bg:
        C_bg[k] = np.concatenate(C_bg[k]) if C_bg[k] else np.zeros((0, n_near))
        r_bg[k] = np.concatenate(r_bg[k]) if r_bg[k] else np.zeros(0)
    print("data fg", C_f.shape, "bg", {k: C_bg[k].shape for k in C_bg}, flush=True)

    def sse(C, r, d):
        e = r - C @ d
        return float((e * e).sum() - (r * r).sum()), -2.0 * (C.T @ (r - C @ d))

    fg_scale = max(float((r_f * r_f).sum()), 1e-12)
    bg_scale = {k: max(float((r_bg[k] * r_bg[k]).sum()), 1e-12) for k in r_bg}

    def fg_fun(d):
        return sse(C_f, r_f, d)[0] / fg_scale

    def fg_jac(d):
        return sse(C_f, r_f, d)[1] / fg_scale

    cons = []
    for k in C_bg:
        if len(r_bg[k]) == 0:
            continue
        def make(kk):
            return lambda d: -sse(C_bg[kk], r_bg[kk], d)[0] / bg_scale[kk]
        def makej(kk):
            return lambda d: -sse(C_bg[kk], r_bg[kk], d)[1] / bg_scale[kk]
        cons.append({"type": "ineq", "fun": make(k), "jac": makej(k)})
    x0 = np.zeros(n_near)
    res = minimize(fg_fun, x0, jac=fg_jac, method="SLSQP",
                   bounds=[(-BOUND, BOUND)] * n_near, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    print("QP", res.success, res.message, flush=True)
    d = res.x
    rep = {"n_near": n_near, "ndir": NDIR, "n_views": len(views), "n_fg": int(len(r_f)),
           "n_bg": {k: int(len(r_bg[k])) for k in r_bg},
           "bounds": BOUND, "success": bool(res.success), "message": str(res.message),
           "d": [float(x) for x in d],
           "d_abs_mean": float(np.abs(d).mean()), "d_max": float(np.abs(d).max()),
           "n_nonzero": int((np.abs(d) > 1e-4).sum()),
           "fg_sse_before": float((r_f * r_f).sum()),
           "fg_sse_after": float(((r_f - C_f @ d) ** 2).sum()),
           "fg_sse_change_pct": float(100 * (((r_f - C_f @ d) ** 2).sum() - (r_f * r_f).sum()) / (r_f * r_f).sum()),
           "bg_sse_before": {k: float((r_bg[k] * r_bg[k]).sum()) for k in r_bg},
           "bg_sse_after": {k: float(((r_bg[k] - C_bg[k] @ d) ** 2).sum()) for k in r_bg},
           "wall_s": time.time() - t0}
    # save the candidate light
    sh = o["sh"].clone()
    e_new = e_all.clone()
    e_new[near_idx] = e_all[near_idx] * torch.tensor(d, dtype=torch.float64, device="cuda")[:, None] + e_all[near_idx]  # m = 1 + d
    sh_new = ((e_new - 0.5) / C0).float().unsqueeze(1)
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in o.items()}
    out["sh"] = sh_new
    meta = dict(o.get("meta") or {})
    meta.update({"rule": "near_direction_58", "radius": 1.5,
                 "multipliers": [float(1 + x) for x in d],
                 "source": "51 near-Gaussian multipliers from object training shading paths + background classes",
                 "n_views": len(views), "n_fg": int(len(r_f))})
    out["meta"] = meta
    torch.save(out, os.path.join(OUT, "teapot_light_neardir.pt"))
    json.dump(rep, open(os.path.join(OUT, "direction.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("success", "d_abs_mean", "d_max", "n_nonzero",
                                          "fg_sse_change_pct", "bg_sse_before", "bg_sse_after")}, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
