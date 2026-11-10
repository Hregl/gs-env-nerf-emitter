"""Phase 2 B: move only the chandelier bright source from the far shell
(radius 10 GL) to its recovered depth (0.7597 GL), keeping the angular
distribution, colour, opacity and the rest of the environment.

Steps
  1. Re-fit the chandelier position on the *training* frames only (the 20
     eval frames are excluded; 7 of the Phase-1 inliers were eval frames).
  2. Build the bright core from the training frames' background pixels:
     each bright pixel is back-projected to the closest approach to P; its
     direction from the object centre, radiance and solid angle are binned on
     a local tangent grid.
  3. Build two environments: background shell + core at radius 10 (far) and
     background shell + core at |P|_GL (near, scales x |P|_GL/10).
  4. Check the centre-view equivalence (centroid, angular width, integrated
     radiance) before any surface shading.
  5. Fixed v3 SDF/albedo shading: far/near x centre/surface, 20 eval frames,
     per-rotation breakdown, bright/dark/shoulder regions, seed and NS checks.

Run from D:/projPaperNew:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=... python experiments/head_phase2b_lamp.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew")

import head_depth_phase1 as H
import experiments.head_env as HE

DATA = H.DATA
W = H.W
HH = H.H
F = H.F
EVAL_FRAMES = [9, 19, 29, 39, 49, 59, 69, 79, 89, 99,
               109, 119, 129, 139, 149, 159, 169, 179, 189, 198]
SHELL_R_GL = 10.0
SCENE_SCALE = 0.3333
SH_C0 = 0.28209479177387814
SCALE_FACTOR = 0.6
CORE_SCALE_FACTOR = 0.46   # calibrated so the centre-view
# source flux matches the observed bright-pixel power (1.99 vs 1.95)
OPACITY = 0.95
CORE_TAU = 5.0
BIN_DEG = 1.0
OUT = r"D:/projPaperNew/results/head_phase2b_lamp.json"
SHELL = r"D:/projPaperNew/results/head_env_192.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_fit(Ms, rots):
    """Chandelier position from training frames only."""
    views = []
    for i in range(len(Ms)):
        if i in set(EVAL_FRAMES):
            continue
        st = H.bright_stats(i)
        if st is None or st["n"] < H.MIN_BRIGHT:
            continue
        x0, x1, y0, y1 = st["bbox"]
        if x0 <= 1 or y0 <= 1 or x1 >= W - 2 or y1 >= HH - 2:
            continue
        st["i"] = i
        st["ang_radius"] = H.angular_radius(st, Ms[i])
        views.append(st)
    cents = [(s["u"], s["v"]) for s in views]
    Mv = [Ms[s["i"]] for s in views]
    fit = H.triangulate(Mv, cents)
    err = H.reproj_errors(Mv, fit.x, cents)
    inl = err < 5.0
    idx = [j for j in range(len(views)) if inl[j]]
    fit = H.triangulate([Mv[j] for j in idx], [cents[j] for j in idx])
    P = fit.x
    err = H.reproj_errors([Mv[j] for j in idx], P, [cents[j] for j in idx])
    # half-split on the training inliers
    a = [j for k, j in enumerate(idx) if k % 2 == 0]
    b = [j for k, j in enumerate(idx) if k % 2 == 1]
    ea = H.reproj_errors([Mv[j] for j in b],
                         H.triangulate([Mv[j] for j in a], [cents[j] for j in a]).x,
                         [cents[j] for j in b])
    eb = H.reproj_errors([Mv[j] for j in a],
                         H.triangulate([Mv[j] for j in b], [cents[j] for j in b]).x,
                         [cents[j] for j in a])
    return {"P": P.tolist(), "radius": float(np.linalg.norm(P)),
            "n_inliers": len(idx), "n_views": len(views),
            "reproj_median_px": float(np.median(err)),
            "reproj_max_px": float(err.max()),
            "held_half_px": [float(np.median(ea)), float(np.median(eb))],
            "frames": [int(views[j]["i"]) for j in idx]}


def build_core(Ms, rots, P, bin_deg=3.0, keep_thr=0.5, stride=8, cone_deg=30.0):
    """Bright core from the training frames' background pixels.

    All background pixels (bright and dark) at `stride` are projected onto the
    object-centred directions (closest approach to P) and binned on a local
    tangent grid.  The per-bin radiance is the solid-angle-weighted mean over
    *all* pixels in the bin, so the bin radiance x bin area reproduces the
    observed flux (the earlier bright-only mean x full-bin area over-counted
    the source energy).  Only bins above `keep_thr` (the source) are kept; the
    rest of the environment stays in the shell.
    """
    meta = HE.load_meta()
    frames = meta["frames"]
    u_true = P / np.linalg.norm(P)
    up = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(up, u_true)
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(np.array([1.0, 0.0, 0.0]), u_true)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u_true, e1)
    br = math.radians(bin_deg)
    acc = {}
    n_pix = 0
    frames_used = []
    for i in range(len(Ms)):
        if i in set(EVAL_FRAMES):
            continue
        o, d, r = HE.load_view(meta, frames[i], stride)
        if len(d) == 0:
            continue
        C = o[0]
        tstar = d @ (P - C)
        P3 = C + tstar[:, None] * d
        r3 = np.linalg.norm(P3, axis=1)
        u = P3 / np.maximum(r3, 1e-9)[:, None]
        cosang = u @ u_true
        keep = cosang > math.cos(math.radians(cone_deg))
        if keep.sum() == 0:
            continue
        u = u[keep]; r = r[keep]; dk = d[keep]; tk = tstar[keep]; r3k = r3[keep]
        om = (tk / F) ** 2 * np.abs((dk * u).sum(1)) / np.maximum(r3k, 1e-9) ** 2
        tx = (u @ e1) / np.maximum(u @ u_true, 1e-6)
        ty = (u @ e2) / np.maximum(u @ u_true, 1e-6)
        ia = np.floor(tx / br).astype(int)
        ib = np.floor(ty / br).astype(int)
        for k in range(len(ia)):
            key = (int(ia[k]), int(ib[k]))
            a = acc.setdefault(key, {"rgb": np.zeros(3), "om": 0.0, "n": 0})
            a["rgb"] += r[k] * om[k]
            a["om"] += om[k]
            a["n"] += 1
        n_pix += int(keep.sum())
        frames_used.append(i)
    bins = []
    for (a, b), s in acc.items():
        if s["om"] <= 0:
            continue
        txc = (a + 0.5) * br; tyc = (b + 0.5) * br
        uc = u_true + txc * e1 + tyc * e2
        uc /= np.linalg.norm(uc)
        rgb = s["rgb"] / s["om"]
        bins.append({"u": uc, "rgb": rgb, "omega": br * br,
                     "n": s["n"], "covered": s["om"] / (br * br)})
    src = [z for z in bins if z["rgb"].mean() > keep_thr]
    src.sort(key=lambda z: -z["rgb"].mean())
    total_flux = float(sum(z["rgb"].mean() * z["omega"] for z in src))
    return {"bins": src, "u0": u_true.tolist(), "bin_deg": bin_deg,
            "n_pixels": n_pix,
            "n_bins": len(src), "total_flux": total_flux,
            "n_frames": len(frames_used),
            "angular_p90_deg": float(np.degrees(np.percentile(
                np.arccos(np.clip(np.stack([z["u"] for z in src]) @ u_true, -1, 1)),
                90))) if src else 0.0}


def core_env(bins, radius, bin_deg=3.0):
    n = len(bins)
    centers = np.stack([b["u"] * radius for b in bins]).astype(np.float64)
    scale = CORE_SCALE_FACTOR * radius * math.radians(bin_deg)
    scales = np.full((n, 3), scale, np.float64)
    quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1))
    opac = np.full((n,), OPACITY, np.float64)
    rgb = np.stack([b["rgb"] for b in bins])
    sh = ((rgb - 0.5) / SH_C0).reshape(n, 1, 3)
    return centers, scales, quats, opac, sh


def load_shell():
    ck = torch.load(SHELL, weights_only=False)
    return {k: ck[k] for k in ("centers", "scales", "quats", "opacities", "sh")}


def shell_radiance(shell):
    return (shell["sh"][:, 0, :].numpy() * SH_C0 + 0.5).mean(-1)


def background_shell(shell, u_true, max_deg=45.0):
    """Shell with the smeared source bins (L>1 within max_deg of u_true)
    replaced by the dim prior."""
    L = shell_radiance(shell)
    C = shell["centers"].numpy()
    d = C / np.linalg.norm(C, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(d @ u_true, -1, 1)))
    src = ang < max_deg
    prior = np.percentile(L, 5.0)
    keep = ~torch.tensor(src)
    out = {k: shell[k][keep].clone() for k in
           ("centers", "scales", "quats", "opacities", "sh")}
    return out, int(src.sum()), float(prior), L


def merge(env_a, env_b):
    return {k: torch.cat([env_a[k], env_b[k]], 0)
            for k in ("centers", "scales", "quats", "opacities", "sh")}


def to_gs(env, device=None):
    from gs_env import GaussianEnv
    device = DEVICE if device is None else device
    return GaussianEnv(*(env[k].to(device).double() for k in
                         ("centers", "scales", "quats", "opacities", "sh")))


def center_check(gs, dirs, cfg):
    from gs_env import query
    d = torch.tensor(dirs, dtype=torch.float64, device=DEVICE)
    o = torch.zeros_like(d)
    L = query(gs, o, d, cfg=cfg).cpu().numpy()
    # solid-angle weighting: uniform over the local grid is fine for the
    # centroid/width; use the per-bin directions as samples
    lum = L.mean(-1)
    w = lum
    c = (dirs * w[:, None]).sum(0)
    c /= np.linalg.norm(c)
    ang = np.degrees(np.arccos(np.clip(dirs @ c, -1, 1)))
    return {"L": L, "centroid": c.tolist(),
            "p90_deg": float(np.percentile(ang, 90)),
            "max_deg": float(ang.max()),
            "L_mean": float(lum.mean()), "L_max": float(lum.max()),
            "L_p90": float(np.percentile(lum, 90))}


def main():
    from gs_env import QueryConfig
    cfg = QueryConfig(max_depth=16, support="sigma3")

    Ms, rots = H.load_frames()
    fit = train_fit(Ms, rots)
    P = np.array(fit["P"])
    r_gl = fit["radius"] * SCENE_SCALE
    u_true = P / np.linalg.norm(P)
    print("train-only fit", json.dumps({k: fit[k] for k in
          ("radius", "n_inliers", "n_views", "reproj_median_px",
           "reproj_max_px", "held_half_px")}), flush=True)
    print(f"P={np.round(P,4)} r_gl={r_gl:.4f} u={np.round(u_true,4)}", flush=True)

    core = build_core(Ms, rots, P)
    print(f"core: {core['n_bins']} bins, {core['n_pixels']} pixels, "
          f"{core['n_frames']} frames, p90 {core['angular_p90_deg']:.2f} deg, "
          f"flux {core['total_flux']:.2f}", flush=True)

    shell = load_shell()
    bg, n_src, prior, L = background_shell(shell, u_true, max_deg=25.0)
    print(f"background shell: removed {n_src} source bins, prior {prior:.4f}", flush=True)

    far_c = core_env(core["bins"], SHELL_R_GL, core["bin_deg"])
    near_c = core_env(core["bins"], r_gl, core["bin_deg"])
    far = merge(bg, {"centers": torch.tensor(far_c[0]), "scales": torch.tensor(far_c[1]),
                     "quats": torch.tensor(far_c[2]), "opacities": torch.tensor(far_c[3]),
                     "sh": torch.tensor(far_c[4])})
    near = merge(bg, {"centers": torch.tensor(near_c[0]), "scales": torch.tensor(near_c[1]),
                      "quats": torch.tensor(near_c[2]), "opacities": torch.tensor(near_c[3]),
                      "sh": torch.tensor(near_c[4])})
    old = shell
    envs = {"old": old, "far": far, "near": near}

    # centre-view check over the core's directions
    dirs = np.stack([b["u"] for b in core["bins"]])
    # add a dense local grid around u_true for the width measurement
    up = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(up, u_true); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u_true, e1)
    g = np.linspace(-0.40, 0.40, 101)  # radians, +/-17 deg
    gx, gy = np.meshgrid(g, g)
    grid = u_true[None] + gx.ravel()[:, None] * e1[None] + gy.ravel()[:, None] * e2[None]
    grid /= np.linalg.norm(grid, axis=1, keepdims=True)
    centre = {}
    for name, e in envs.items():
        gs = to_gs(e)
        chk = center_check(gs, grid, cfg)
        centre[name] = chk
        print(f"centre {name}: centroid {np.round(chk['centroid'],4)} "
              f"p90 {chk['p90_deg']:.2f} max {chk['max_deg']:.2f} "
              f"L mean {chk['L_mean']:.3f} max {chk['L_max']:.1f} p90 {chk['L_p90']:.2f}",
              flush=True)

    out = {"fit": fit, "r_gl": r_gl, "u_true": u_true.tolist(),
           "core": {"n_bins": core["n_bins"], "n_pixels": core["n_pixels"],
                    "n_frames": core["n_frames"],
                    "angular_p90_deg": core["angular_p90_deg"],
                    "total_flux": core["total_flux"]},
           "background": {"removed_bins": n_src, "prior": prior},
           "centre": {k: {kk: vv for kk, vv in v.items() if kk != "L"}
                      for k, v in centre.items()}}
    import os as _os
    if _os.environ.get("SHADE", "1") == "1":
        fs = _os.environ.get("FRAMES")
        fsub = [int(x) for x in fs.split(",")] if fs else None
        sh = shade(envs, u_true, cfg, RES=int(_os.environ.get("RES", 48)),
                   NS=int(_os.environ.get("NS", 8)),
                   seed=int(_os.environ.get("SEED", 0)), frame_subset=fsub)
        import json as _json
        suffix = _os.environ.get("SUFFIX", "")
        with open(OUT.replace(".json", f"_shade{suffix}.json"), "w") as fh:
            _json.dump(sh, fh, indent=2)
        for k, v in sh["agg"].items():
            print(f"{k}: psnr {v['psnr']:.2f} median {v['psnr_median']:.2f} "
                  f"by_rot {({r: round(x,2) for r,x in v['by_rotation'].items()})} "
                  f"bright|d| {v['bright_lin_abs']:.4f} dark|d| {v['dark_lin_abs']:.4f} "
                  f"shoulder|d| {v['shoulder_lin_abs']:.4f}",
                  flush=True)
        out["shade_summary"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_frame"}
                                for k, v in sh["agg"].items()}

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", OUT)


# ---------------------------------------------------------------------------
# Fixed-target shading (v3 SDF + albedo)
# ---------------------------------------------------------------------------
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
V3_CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/config.yml"
M_MI2GL = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32)


def _perm_zxy(v):
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def shade(envs, u_true, cfg, RES=48, NS=8, seed=0, frame_subset=None):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from scipy import ndimage
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import query

    config, pipeline, ckpt, step = eval_setup(Path(V3_CFG), test_mode="test")
    sdf_shape = pipeline.sdf_object
    cameras = pipeline.datamanager.eval_dataset.cameras
    ev_out = pipeline.datamanager.eval_dataset._dataparser_outputs
    rot_meta = ev_out.metadata.get("rotations")
    ev_images = [Path(x) for x in ev_out.image_filenames]
    if ev_out.mask_filenames is not None:
        ev_masks = [Path(x) for x in ev_out.mask_filenames]
    else:
        ev_masks = [Path(DATA) / "masks" / (p.stem + ".png") for p in ev_images]
    ck_full = torch.load(ckpt, map_location="cpu", weights_only=False)
    alb_vol = ck_full["pipeline"]["diffuse-bsdf.reflectance.volume.data"].numpy()
    s = pipeline.scene_scale

    gss = {name: to_gs(e) for name, e in envs.items()}
    xs = (np.arange(RES, dtype=np.float32) + 0.5) / RES
    gx, gy = np.meshgrid(xs, xs)
    pos = np.stack([gx.ravel(), gy.ravel()], -1).astype(np.float32)
    pix_u = np.clip((pos[:, 0] * W).astype(int), 0, W - 1)
    pix_v = np.clip((pos[:, 1] * W).astype(int), 0, W - 1)

    frames = list(range(len(cameras))) if frame_subset is None else frame_subset
    rows = []
    for idx in frames:
        sensor = pipeline.get_mi_sensor(cameras, idx, filter_type="box")
        pos_s = mi.Point2f(pos[:, 0], pos[:, 1])
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s,
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        t_hit = np.asarray(pi.t)
        valid = np.isfinite(t_hit)
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        n = np.asarray(si.n).reshape(-1, 3)
        p = np.asarray(si.p).reshape(-1, 3)
        qa = np.clip(p[valid] * 256.0 - 0.5, 0, 255)
        alb = np.stack([ndimage.map_coordinates(alb_vol[..., c], qa.T, order=1,
                                                mode="nearest") for c in range(3)], -1)
        rng = np.random.default_rng(seed)
        u1 = rng.random((int(valid.sum()), NS)).astype(np.float32)
        u2 = rng.random((int(valid.sum()), NS)).astype(np.float32)
        r = np.sqrt(u1); a = 2 * np.pi * u2
        loc = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - u1)], -1)
        nn = n[valid]
        up = np.where(np.abs(nn[:, 2:3]) < 0.999, np.array([0., 0., 1.]), np.array([1., 0., 0.]))
        t = np.cross(up, nn); t /= np.linalg.norm(t, axis=-1, keepdims=True)
        b = np.cross(nn, t)
        wi = (loc[..., 0:1] * t[:, None] + loc[..., 1:2] * b[:, None]
              + loc[..., 2:3] * nn[:, None]).reshape(-1, 3).astype(np.float32)
        pp = np.repeat(p[valid], NS, axis=0)
        so = pp + 0.01 * np.repeat(nn, NS, axis=0)
        sray = mi.Ray3f(mi.Point3f(*[so[:, i] for i in range(3)]),
                        mi.Vector3f(*[wi[:, i] for i in range(3)]))
        occl = np.isfinite(np.asarray(sdf_shape.ray_intersect_preliminary(sray).t))
        vis = (~occl).reshape(-1, NS).astype(np.float32)
        nq = len(wi)

        # GL coordinates of the surface points and directions (emitter convention)
        p_gl_v = _perm_zxy((p[valid] * 2 - 1) * s).astype(np.float32)
        p_gl = np.repeat(p_gl_v, NS, axis=0)
        d_gl = _perm_zxy(wi).astype(np.float32)
        alb_np = alb.reshape(-1, 3).astype(np.float64)
        n_gl = _perm_zxy(nn).astype(np.float64)
        cos_light = n_gl @ u_true

        img = cv2.imread(str(ev_images[idx]), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
        mask = cv2.imread(str(ev_masks[idx]), cv2.IMREAD_UNCHANGED)[..., 0] > 128
        obs = img[pix_v, pix_u]
        fg = mask[pix_v, pix_u]

        # per-vertex regions (valid rays only)
        bright_v = cos_light > 0.1
        dark_v = cos_light < -0.1
        shoulder_v = p_gl_v[:, 2] < -0.05
        row = {"frame": int(idx),
               "rotation": int(rot_meta[idx]) if rot_meta is not None else -1,
               "fg_pixels": int(fg.sum()), "hit": int(valid.sum()),
               "regions": {"bright": int(bright_v.sum()), "dark": int(dark_v.sum()),
                           "shoulder": int(shoulder_v.sum())},
               "z_pcts": [float(np.percentile(p_gl[:, 2], q)) for q in (10, 25, 50, 75, 90)]}
        for name, gs in gss.items():
            for origin in ("center", "surface"):
                o = np.zeros_like(p_gl) if origin == "center" else p_gl
                L = query(gs, torch.tensor(o, dtype=torch.float64, device=DEVICE),
                          torch.tensor(d_gl, dtype=torch.float64, device=DEVICE),
                          cfg=cfg).cpu().numpy()
                E = (L.reshape(-1, NS, 3) * vis[..., None]).mean(1) * alb_np
                pred = np.zeros((len(pos), 3))
                pred[valid] = E
                x = pred[fg]; y = obs[fg]
                tx = x / (1 + x); ty = y / (1 + y)
                mse = float(((tx - ty) ** 2).mean())
                # linear HDR absolute errors on the vertex regions
                lin = np.abs(E - obs[valid]).mean(-1) if valid.any() else np.zeros(0)
                reg = {}
                for rname, m in (("bright", bright_v), ("dark", dark_v),
                                 ("shoulder", shoulder_v)):
                    reg[rname] = {"n": int(m.sum()),
                                  "lin_abs": float(lin[m].mean()) if m.any() else None}
                row[f"{name}_{origin}"] = {
                    "psnr": 10 * math.log10(1 / max(mse, 1e-12)),
                    "pred_over_obs": float(x.mean() / max(y.mean(), 1e-9)),
                    "regions": reg}
        rows.append(row)
        print("frame", idx, "rot", row["rotation"], flush=True)

    agg = {}
    for name in gss:
        for origin in ("center", "surface"):
            key = f"{name}_{origin}"
            ps = [r[key]["psnr"] for r in rows]
            agg[key] = {"psnr": float(np.mean(ps)),
                        "psnr_median": float(np.median(ps)),
                        "per_frame": [float(x) for x in ps]}
            for rname in ("bright", "dark", "shoulder"):
                vals = [r[key]["regions"][rname]["lin_abs"] for r in rows
                        if r[key]["regions"][rname]["lin_abs"] is not None]
                ns = [r[key]["regions"][rname]["n"] for r in rows]
                agg[key][f"{rname}_lin_abs"] = float(np.mean(vals)) if vals else None
                agg[key][f"{rname}_n"] = int(np.mean(ns)) if ns else 0
    # per rotation
    by_rot = {}
    for r in rows:
        by_rot.setdefault(r["rotation"], []).append(r)
    for name in gss:
        for origin in ("center", "surface"):
            key = f"{name}_{origin}"
            by_rot_ps = {rot: float(np.mean([r[key]["psnr"] for r in rs]))
                         for rot, rs in by_rot.items()}
            agg[key]["by_rotation"] = by_rot_ps
    return {"rows": rows, "agg": agg}


if __name__ == "__main__":
    main()
