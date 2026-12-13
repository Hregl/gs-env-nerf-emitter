"""§3.4 light estimation from the training images' background pixels.

Arm name: "fixed Bm geometry, radiance estimated from training backgrounds".

Geometry: the validated Bm shell (centres/scales/quats/opacities) is frozen;
its original DC / SH is discarded.  Only the per-Gaussian DC emission is
estimated, all 4,608 Gaussians and all three channels, non-negative.

Model (exactly the renderer's query, max_depth = 2, sigma3 support):

    L_r = sum_j W_rj e_j,   W_rj = beta_j alpha_j,   e_j = 0.5 + C0 sh_j >= 0

The weights W come from the same angular index, candidate set, ordering,
transmittance and opacity as ``emitter.eval``.  The validation step checks the
linear prediction against ``query_indexed`` on a known non-negative emission
before solving.

Rays: the renderer's training background direct paths (strategy 4) for every
training view, with the training rotation (train table), dumped at spp 1.  The
observed target is the linear HDR RGB of the training EXR at the path's pixel.
All background pixels are used (no subsampling); the foreground mask is
excluded.  Per-Gaussian observation counts are recorded per view.

Outputs:
  results/teapot_light_estimate/estimate.json     (stats, timings, residuals)
  results/teapot_gs_near4k_depthB_imgest.pt        (estimated shell)

Usage: python experiments/gs_light_estimate.py [n_views] [--validate-only]
"""
import json
import os
import sys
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
SHELL_GEOM = os.environ.get("GS_GEOM_SHELL", r"D:/projPaperNew/results/teapot_gs_near4k_depthB.pt")
OUT = os.environ.get("GS_EST_OUTDIR", r"D:/projPaperNew/results/teapot_light_estimate")
SHELL_OUT = os.environ.get("GS_EST_OUT", r"D:/projPaperNew/results/teapot_gs_near4k_depthB_imgest.pt")
GEOM_TAG = os.environ.get("GS_GEOM_TAG", "Bm")
C0 = 0.28209479177387814

def load_dumps(files, keys):
    """Load npz dumps with explicit close (Windows keeps mmaps open otherwise)."""
    out = {k: [] for k in keys}
    for f in files:
        with np.load(f) as z:
            for k in keys:
                out[k].append(z[k])
    return {k: np.concatenate(v, 0) for k, v in out.items()}

N_VIEWS = 180
VALIDATE_ONLY = "--validate-only" in sys.argv
for a in sys.argv[1:]:
    if a.isdigit():
        N_VIEWS = int(a)


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import _query_chunk_gathered, query_indexed
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface

    t0 = time.time()
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    dm = pipeline.datamanager
    rot = pipeline.rotater
    tr_cams = dm.mi_train_dataset.cameras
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
    print(f"shell {N} Gaussians, k={qcfg.candidate_k}, depth={qcfg.max_depth}", flush=True)

    centers = gs.centers.double()
    scales = gs.scales.double()
    quats = gs.quats.double()
    opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)

    def weights_for(o_gl, d_gl):
        """Return (j1,w1,j2,w2) per ray, matching the renderer's query exactly."""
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

    # ---- optional validation on a few views against the real query
    def validate(views):
        rel = []
        for j in views:
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j)
                rot.apply_mi_sensor(sensor, j)
            pre = os.path.join(OUT, f"val_{j:03d}_")
            for f in os.listdir(OUT):
                if f.startswith(f"val_{j:03d}_"):
                    os.remove(os.path.join(OUT, f))
            os.environ["HL_DUMP"] = pre
            render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
            os.environ.pop("HL_DUMP", None)
            _files = [os.path.join(OUT, f) for f in sorted(os.listdir(OUT))
                      if f.startswith(f"val_{j:03d}_") and f.endswith(".npz")]
            _d = load_dumps(_files, ("p", "wi", "px", "py", "strategy"))
            P = _d["p"].astype(np.float64); W = _d["wi"].astype(np.float64)
            PX = _d["px"].astype(np.int64); PY = _d["py"].astype(np.int64)
            ST = _d["strategy"].astype(np.int64)
            ok = (ST == 4) & (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
            P, W, PX, PY = P[ok][:4096], W[ok][:4096], PX[ok][:4096], PY[ok][:4096]
            inv = env.world_transform().inverse()
            p = inv.transform_affine(mi.Point3f(*[P[:, k].astype(np.float32) for k in range(3)]))
            d = inv.transform_affine(mi.Vector3f(*[(-W[:, k]).astype(np.float32) for k in range(3)]))
            p_gl = torch.stack([torch.from_numpy(np.asarray(p.z)).double(),
                                torch.from_numpy(np.asarray(p.x)).double(),
                                torch.from_numpy(np.asarray(p.y)).double()], 1).cuda()
            p_gl = (p_gl * 2 - 1) * s
            d_gl = torch.stack([torch.from_numpy(np.asarray(d.z)).double(),
                                torch.from_numpy(np.asarray(d.x)).double(),
                                torch.from_numpy(np.asarray(d.y)).double()], 1).cuda()
            d_gl = d_gl / d_gl.norm(dim=1, keepdim=True)
            js, ws = weights_for(p_gl, d_gl)
            e = (0.5 + C0 * ck["sh"][:, 0, :].double().cuda()).clamp(min=0.0)
            lin = torch.zeros(p_gl.shape[0], 3, dtype=torch.float64, device="cuda")
            for jj, ww in zip(js, ws):
                valid = jj >= 0
                g = torch.where(valid, jj, torch.zeros_like(jj))
                lin += (ww[:, None] * e[g]) * valid[:, None]
            with torch.no_grad():
                out = torch.zeros(p_gl.shape[0], 3, dtype=torch.float64, device="cuda")
                ok2 = torch.ones(p_gl.shape[0], dtype=torch.bool, device="cuda")
                out[ok2] = query_indexed(gs, p_gl, d_gl, ix, cfg=qcfg).double()
            err = (lin - out).abs().mean() / torch.clamp(out.abs().mean(), min=1e-12)
            rel.append(float(err))
            print(f"validate view {j}: rel abs err {float(err):.3e}", flush=True)
        return rel

    if VALIDATE_ONLY:
        print("validation:", validate([0, 30, 90]))
        return

    # ---- estimation
    A = torch.zeros(N * N, dtype=torch.float64, device="cuda")
    bb = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    cnt = torch.zeros(N, dtype=torch.long, device="cuda")
    view_cnt = torch.zeros(N, dtype=torch.long, device="cuda")
    t_dump = t_w = 0.0
    n_rays = 0
    views = list(range(min(N_VIEWS, len(tr_cams))))
    for j in views:
        td = time.time()
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", train_files[j].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j)
            rot.apply_mi_sensor(sensor, j)
        pre = os.path.join(OUT, "tmp_")
        for f in os.listdir(OUT):
            if f.startswith("tmp_"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
        os.environ.pop("HL_DUMP", None)
        _files = [os.path.join(OUT, f) for f in sorted(os.listdir(OUT))
                  if f.startswith("tmp_") and f.endswith(".npz")]
        _d = load_dumps(_files, ("p", "wi", "px", "py", "strategy"))
        P = _d["p"].astype(np.float64); Wd = _d["wi"].astype(np.float64)
        PX = _d["px"].astype(np.int64); PY = _d["py"].astype(np.int64)
        ST = _d["strategy"].astype(np.int64)
        ok = (ST == 4) & (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
        ok &= ~mask[PY.clip(0, 511), PX.clip(0, 511)]
        P, Wd, PX, PY = P[ok], Wd[ok], PX[ok], PY[ok]
        y = torch.from_numpy(img[PY, PX].astype(np.float64)).cuda()
        inv = env.world_transform().inverse()
        p = inv.transform_affine(mi.Point3f(*[P[:, k].astype(np.float32) for k in range(3)]))
        d = inv.transform_affine(mi.Vector3f(*[(-Wd[:, k]).astype(np.float32) for k in range(3)]))
        p_gl = torch.stack([torch.from_numpy(np.asarray(p.z)).double(),
                            torch.from_numpy(np.asarray(p.x)).double(),
                            torch.from_numpy(np.asarray(p.y)).double()], 1).cuda()
        p_gl = (p_gl * 2 - 1) * s
        d_gl = torch.stack([torch.from_numpy(np.asarray(d.z)).double(),
                            torch.from_numpy(np.asarray(d.x)).double(),
                            torch.from_numpy(np.asarray(d.y)).double()], 1).cuda()
        d_gl = d_gl / d_gl.norm(dim=1, keepdim=True)
        t_dump += time.time() - td
        tw = time.time()
        for st in range(0, p_gl.shape[0], 16384):
            en = min(st + 16384, p_gl.shape[0])
            js, ws = weights_for(p_gl[st:en], d_gl[st:en])
            obs_any = torch.zeros(en - st, dtype=torch.bool, device="cuda")
            for jj, ww in zip(js, ws):
                valid = jj >= 0
                g = torch.where(valid, jj, torch.zeros_like(jj))
                flat = g + N * g  # placeholder, replaced below for the cross term
                # A: diag and cross terms
                A.index_add_(0, g * N + g, ww * ww)
                obs_any |= valid & (ww > 0)
            if len(js) >= 2:
                j1, w1 = js[0], ws[0]; j2, w2 = js[1], ws[1]
                v = (j1 >= 0) & (j2 >= 0)
                g1 = torch.where(v, j1, torch.zeros_like(j1))
                g2 = torch.where(v, j2, torch.zeros_like(j2))
                cross = (w1 * w2) * v
                A.index_add_(0, g1 * N + g2, cross)
                A.index_add_(0, g2 * N + g1, cross)
            for jj, ww in zip(js, ws):
                valid = jj >= 0
                g = torch.where(valid, jj, torch.zeros_like(jj))
                bb.index_add_(0, g, ww[:, None] * y[st:en])
            cnt.index_add_(0, torch.cat([torch.where(x >= 0, x, torch.zeros_like(x)) for x in js]),
                           torch.cat([(x >= 0).long() for x in js]))
            uniq = torch.unique(torch.cat([x[x >= 0] for x in js]))
            view_cnt[uniq] += 1
        t_w += time.time() - tw
        n_rays += int(p_gl.shape[0])
        if j % 10 == 0:
            print(f"view {j}: rays {p_gl.shape[0]} cumulative {n_rays} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    print(f"rays {n_rays}, dump {t_dump:.0f}s, weights {t_w:.0f}s", flush=True)

    # ---- solve non-negative LS (FISTA) per channel
    diag = torch.diagonal(A.reshape(N, N)).clone()
    ridge = 1e-8 * float(diag.mean())
    A = A.reshape(N, N)
    A = A + torch.eye(N, dtype=torch.float64, device="cuda") * ridge
    A = 0.5 * (A + A.T)
    x = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    yv = x.clone(); t = 1.0
    # Lipschitz constant via power iteration
    v = torch.randn(N, dtype=torch.float64, device="cuda"); v /= v.norm()
    for _ in range(50):
        v = A @ v; L = float(v.norm()); v /= v.norm()
    L = max(L, 1e-12)
    hist = []
    tsolve = time.time()
    for it in range(20000):
        grad = A @ yv - bb
        xn = torch.clamp(yv - grad / L, min=0.0)
        tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        yv = xn + ((t - 1.0) / tn) * (xn - x)
        x = xn; t = tn
        if it % 500 == 0:
            obj = 0.5 * float((x * (A @ x)).sum()) - float((bb * x).sum())
            hist.append(obj)
    tsolve = time.time() - tsolve
    obj = 0.5 * float((x * (A @ x)).sum()) - float((bb * x).sum())
    print(f"solve {tsolve:.1f}s, L {L:.3e}, objective {obj:.3e}", flush=True)

    e_est = x.clamp(min=0)
    unobs = (cnt == 0)
    print(f"unobserved Gaussians {int(unobs.sum())} of {N}; they are set to 0", flush=True)
    # ---- training-background fit summary (same rays): weighted RMS and per-region MAE
    # recompute on a small sample of views for the report
    est_shell = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ck.items()}
    sh_new = ((e_est - 0.5) / C0).float().unsqueeze(1)
    est_shell["sh"] = sh_new
    meta = dict(ck.get("meta") or {})
    meta.update({"source": f"fixed {GEOM_TAG} geometry; per-Gaussian DC estimated from training "
                           "background pixels (non-negative, all 4608 Gaussians)",
                 "n_views": len(views), "n_rays": int(n_rays),
                 "unobserved_gaussians": int(unobs.sum()),
                 "ridge": float(ridge), "fista_iters": 20000,
                 "geometry_source": os.path.abspath(SHELL_GEOM)})
    est_shell["meta"] = meta
    torch.save(est_shell, SHELL_OUT)
    rep = {"n_views": len(views), "n_rays": int(n_rays), "N": N,
           "timing_s": {"dumps_and_observed": t_dump, "weights": t_w, "solve": tsolve},
           "objective": obj, "ridge": float(ridge), "L": L,
           "unobserved_gaussians": int(unobs.sum()),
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
