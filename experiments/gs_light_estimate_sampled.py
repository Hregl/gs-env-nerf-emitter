"""§3.6 stratified ray sampling for the radiance estimate (1/16 of the
non-lamp background, all lamp pixels).

Geometry, camera set and solve objective are unchanged from §3.5 (geometry hash
8278f82be2a341e7, 4,608 RGB DC, all 180 training views).  Rays are generated
directly from the training sensors for the selected pixels - no full-image
render or dump - and weighted by the inverse inclusion probability:

    lamp-region background pixel (observed luminance > 20, outside the mask): w = 1
    other background pixel, stratified 1/16 per 64x64 image block:          w = 16

so the weighted normal equations target the same full-background least squares;
the ridge is rescaled with the diagonal mean, preserving its relative size.

Outputs
  results/teapot_light_estimate_s16/estimate.json
  results/teapot_geom_from_images_est_s16.pt

Usage: python experiments/gs_light_estimate_sampled.py
"""
import json
import os
import time

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
SHELL_GEOM = r"D:/projPaperNew/results/teapot_geom_from_images.pt"
OUT = r"D:/projPaperNew/results/teapot_light_estimate_s16"
SHELL_OUT = r"D:/projPaperNew/results/teapot_geom_from_images_est_s16.pt"
C0 = 0.28209479177387814
BLOCK = 64
STRIDE = 16
N_VIEWS = 180


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface

    t0 = time.time()
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    dm = pipeline.datamanager
    rot = pipeline.rotater
    train_files = [os.path.basename(str(x))
                   for x in dm.train_dataset._dataparser_outputs.image_filenames]

    ck = torch.load(SHELL_GEOM, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    N = int(gs.centers.shape[0])
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    env.set_gs(gs, qcfg, s, ix)
    centers = gs.centers.double(); scales = gs.scales.double()
    quats = gs.quats.double(); opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)

    def weights_for(o_gl, d_gl):
        idx, mask, count, fallback = ix.select(o_gl, d_gl, qcfg.candidate_k)
        if bool(fallback.any()):
            raise RuntimeError(f"index fallback on {int(fallback.sum())} rays")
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

    A = torch.zeros(N * N, dtype=torch.float64, device="cuda")
    bb = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    cnt = torch.zeros(N, dtype=torch.long, device="cuda")
    view_cnt = torch.zeros(N, dtype=torch.long, device="cuda")
    t_obs = t_w = 0.0
    n_rays = 0
    n_lamp = 0
    views = list(range(min(N_VIEWS, len(dm.mi_train_dataset))))
    for j in views:
        td = time.time()
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", train_files[j].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        obs = img.mean(-1)
        bg = ~mask
        lamp = bg & (obs > 20.0)
        rows, cols = np.nonzero(bg)
        is_lamp = lamp[rows, cols]
        keep = is_lamp.copy()
        w = np.ones(len(rows), np.float64)
        # stratified 1/STRIDE of the non-lamp background, per BLOCK x BLOCK block
        by = (rows // BLOCK) * (512 // BLOCK) + (cols // BLOCK)
        for blk in np.unique(by[~is_lamp]):
            idxb = np.nonzero((~is_lamp) & (by == blk))[0]
            if len(idxb) == 0:
                continue
            selb = idxb[::STRIDE]
            keep[selb] = True
        w[~is_lamp] = STRIDE
        rows, cols = rows[keep], cols[keep]
        w = w[keep]
        y = torch.from_numpy(img[rows, cols].astype(np.float64)).cuda()
        # direct sensor rays for the selected pixel centres
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j)
            rot.apply_mi_sensor(sensor, j)
        pos = mi.Point2f(((cols + 0.5) / 512.0).astype(np.float32),
                         ((rows + 0.5) / 512.0).astype(np.float32))
        rays, _ = sensor.sample_ray(0.0, 0.0, pos, mi.Point2f(0.5, 0.5))
        o = np.asarray(rays.o).reshape(-1, 3).astype(np.float32)
        d = np.asarray(rays.d).reshape(-1, 3).astype(np.float32)
        inv = env.world_transform().inverse()
        p = inv.transform_affine(mi.Point3f(*[o[:, c] for c in range(3)]))
        # sensor d is the camera ray direction (the dump's wi was its negation)
        dv = inv.transform_affine(mi.Vector3f(*[(d[:, c]) for c in range(3)]))
        p_gl = torch.stack([torch.from_numpy(np.asarray(p.z)).double(),
                            torch.from_numpy(np.asarray(p.x)).double(),
                            torch.from_numpy(np.asarray(p.y)).double()], 1).cuda()
        p_gl = (p_gl * 2 - 1) * s
        d_gl = torch.stack([torch.from_numpy(np.asarray(dv.z)).double(),
                            torch.from_numpy(np.asarray(dv.x)).double(),
                            torch.from_numpy(np.asarray(dv.y)).double()], 1).cuda()
        t_obs += time.time() - td
        tw = time.time()
        wt = torch.from_numpy(w).double().cuda()
        for st in range(0, p_gl.shape[0], 16384):
            en = min(st + 16384, p_gl.shape[0])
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
                g1 = torch.where(v, j1, torch.zeros_like(j1))
                g2 = torch.where(v, j2, torch.zeros_like(j2))
                cross = ww * (w1 * w2) * v
                A.index_add_(0, g1 * N + g2, cross)
                A.index_add_(0, g2 * N + g1, cross)
            cnt.index_add_(0, torch.cat([torch.where(x >= 0, x, torch.zeros_like(x)) for x in js]),
                           torch.cat([(x >= 0).long() for x in js]))
            uniq = torch.unique(torch.cat([x[x >= 0] for x in js]))
            view_cnt[uniq] += 1
        t_w += time.time() - tw
        n_rays += int(p_gl.shape[0])
        n_lamp += int(is_lamp.sum())
        if j % 20 == 0:
            print(f"view {j}: rays {p_gl.shape[0]} (lamp pixels {int(is_lamp.sum())}) "
                  f"cumulative {n_rays} ({time.time()-t0:.0f}s)", flush=True)
    print(f"rays {n_rays} (lamp {n_lamp} kept at w=1, others w={STRIDE}); "
          f"obs {t_obs:.0f}s, weights {t_w:.0f}s", flush=True)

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
    for it in range(20000):
        grad = A @ yv - bb
        xn = torch.clamp(yv - grad / L, min=0.0)
        tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        yv = xn + ((t - 1.0) / tn) * (xn - x)
        x = xn; t = tn
    tsolve = time.time() - tsolve
    e_est = x.clamp(min=0)
    print(f"solve {tsolve:.1f}s, L {L:.3e}, objective "
          f"{0.5*float((x*(A@x)).sum())-float((bb*x).sum()):.3e}", flush=True)

    est = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ck.items()}
    est["sh"] = ((e_est - 0.5) / C0).float().unsqueeze(1)
    meta = dict(ck.get("meta") or {})
    meta.update({"source": "fixed image-only geometry; DC estimated from stratified "
                           "training-background rays (all lamp pixels, 1/16 of the rest per 64x64 block)",
                 "n_views": len(views), "n_rays": int(n_rays), "n_lamp_rays": int(n_lamp),
                 "stride": STRIDE, "block": BLOCK,
                 "ridge": float(ridge), "fista_iters": 20000,
                 "geometry_source": os.path.abspath(SHELL_GEOM)})
    est["meta"] = meta
    torch.save(est, SHELL_OUT)
    rep = {"n_views": len(views), "n_rays": int(n_rays), "lamp_rays": int(n_lamp),
           "timing_s": {"observations": t_obs, "weights": t_w, "solve": tsolve,
                        "total": t_obs + t_w + tsolve},
           "ridge": float(ridge), "L": L,
           "observed_fraction": float((cnt > 0).float().mean()),
           "view_count": {"median": float(view_cnt.float().median()),
                          "p10": float(torch.quantile(view_cnt.float(), 0.1)),
                          "p90": float(torch.quantile(view_cnt.float(), 0.9))},
           "e_stats": {"median": [float(q) for q in e_est.median(0).values],
                       "p90": [float(q) for q in torch.quantile(e_est, 0.9, dim=0)],
                       "max": [float(q) for q in e_est.max(0).values]},
           "shell_out": os.path.abspath(SHELL_OUT)}
    json.dump(rep, open(os.path.join(OUT, "estimate.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1))
    print("wrote", SHELL_OUT)


if __name__ == "__main__":
    main()
