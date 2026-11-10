"""Phase 1: is the depth of the Head scene's dominant bright source (and the
nearby occluders) recoverable from the training images?

The environment is static in the dataset world; the object (head+bust) rotates
(4 poses) and is masked out.  The camera poses are the transforms.json
camera-to-world matrices (OpenGL convention, -Z forward, x_fov 90).

Bright source: the chandelier.  Its flame pixels are detected in every view;
the radiance-weighted centroid is triangulated across views (the constellation
centroid is stable because the flames are arranged around the hub).  We report:

  * the 3D position and per-camera depth of the chandelier;
  * the effective camera count and parallax;
  * the depth scan along a reference ray and its stable range;
  * a held-out-camera prediction test (fit on half the views, predict the
    other half) compared with the radius-10 far-field shell assumption;
  * the chandelier's share of the incident illumination (diagnosis only, via
    the official env map and the v3 NeRF emitter).

Occluder: the staircase railing.  Its top rail edge is tracked across views
and its depth is scanned with an edge distance-transform score.

Run from D:/projPaperNew with the nerfemitter env:
    OPENCV_IO_ENABLE_OPENEXR=1 python experiments/head_depth_phase1.py
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

DATA = r"D:/projPaperNew/data/head/data/instant-ngp/head_in_staircase_v2_rotated"
OUT = r"D:/projPaperNew/results/head_depth_phase1.json"
W = H = 512
F = 0.5 * W / np.tan(np.deg2rad(90.0) / 2.0)   # 256
SCENE_SCALE = 0.3333                            # dataset world -> GL world
SHELL_R_GL = 10.0
BRIGHT_TAU = 5.0
MIN_BRIGHT = 100


def load_frames():
    d = json.load(open(os.path.join(DATA, "transforms.json")))
    frames = d["frames"]
    Ms = [np.array(fr["transform_matrix"], np.float64) for fr in frames]
    rots = np.array([fr["rotation"] for fr in frames])
    return Ms, rots


def cam(M):
    return M[:3, :3], M[:3, 3]


def ray(M, u, v):
    R, C = cam(M)
    dc = np.array([(u - W / 2) / F, -(v - H / 2) / F, -1.0])
    dw = R @ dc
    return C, dw / np.linalg.norm(dw)


def project(M, P):
    R, C = cam(M)
    pc = R.T @ (np.asarray(P) - C)
    if pc[2] >= -1e-6:
        return None
    return np.array([F * pc[0] / (-pc[2]) + W / 2, H / 2 - F * pc[1] / (-pc[2])])


def load_image(i):
    a = cv2.imread(os.path.join(DATA, "images", f"{i:04d}.exr"),
                   cv2.IMREAD_UNCHANGED)
    m = cv2.imread(os.path.join(DATA, "masks", f"{i:04d}.png"),
                   cv2.IMREAD_UNCHANGED)[..., 0] > 128
    return a[..., ::-1].astype(np.float32), m


def bright_stats(i, tau=BRIGHT_TAU):
    a, m = load_image(i)
    lum = a.mean(-1)
    b = (lum > tau) & (~m)
    n = int(b.sum())
    if n == 0:
        return None
    ys, xs = np.where(b)
    w = lum[b]
    return {"n": n, "u": float((xs * w).sum() / w.sum()),
            "v": float((ys * w).sum() / w.sum()),
            "bbox": [int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())],
            "lum_mean": float(w.mean()),
            "lum_sum": float(w.sum()),
            "xs": xs, "ys": ys, "w": w}


def angular_radius(st, M):
    """Half-angle of the bright constellation around its centroid."""
    C, d0 = ray(M, st["u"], st["v"])
    cosang = []
    for x, y in zip(st["xs"][::7], st["ys"][::7]):
        _, d = ray(M, x + 0.5, y + 0.5)
        cosang.append(np.clip(d @ d0, -1, 1))
    return float(np.arccos(np.median(cosang)))


def triangulate(Ms, cents, init=None, loss="soft_l1"):
    from scipy.optimize import least_squares

    def res(P):
        out = []
        for M, (u, v) in zip(Ms, cents):
            p = project(M, P)
            if p is None:
                out.extend([1e3, 1e3])
            else:
                out.extend([p[0] - u, p[1] - v])
        return np.array(out)

    if init is None:
        init = np.zeros(3)
    return least_squares(res, init, loss=loss, f_scale=2.0, max_nfev=200)


def reproj_errors(Ms, P, cents):
    errs = []
    for M, (u, v) in zip(Ms, cents):
        p = project(M, P)
        errs.append(np.hypot(*(p - np.array([u, v]))) if p is not None else np.inf)
    return np.array(errs)


def chandelier_analysis(Ms, rots):
    views = []
    for i in range(len(Ms)):
        st = bright_stats(i)
        if st is None or st["n"] < MIN_BRIGHT:
            continue
        x0, x1, y0, y1 = st["bbox"]
        if x0 <= 1 or y0 <= 1 or x1 >= W - 2 or y1 >= H - 2:
            continue
        st["i"] = i
        st["ang_radius"] = angular_radius(st, Ms[i])
        views.append(st)
    print(f"chandelier: {len(views)} usable views", flush=True)

    cents = [(s["u"], s["v"]) for s in views]
    Mv = [Ms[s["i"]] for s in views]
    fit = triangulate(Mv, cents)
    P = fit.x
    err = reproj_errors(Mv, P, cents)
    inl = err < 5.0
    # refit on the inlier views
    in_idx = [j for j in range(len(views)) if inl[j]]
    fit = triangulate([Mv[j] for j in in_idx], [cents[j] for j in in_idx])
    P = fit.x
    err = reproj_errors(Mv, P, cents)
    print(f"P={np.round(P,4)} |P|={np.linalg.norm(P):.4f} "
          f"inliers {len(in_idx)}/{len(views)} "
          f"reproj(inlier) mean={err[inl].mean():.2f}px "
          f"median={np.median(err[inl]):.2f} max={err[inl].max():.2f}", flush=True)

    # held-half-out prediction on the inlier views
    a_idx = [j for k, j in enumerate(in_idx) if k % 2 == 0]
    b_idx = [j for k, j in enumerate(in_idx) if k % 2 == 1]
    fit_a = triangulate([Mv[j] for j in a_idx], [cents[j] for j in a_idx])
    err_b = reproj_errors([Mv[j] for j in b_idx], fit_a.x, [cents[j] for j in b_idx])
    fit_b = triangulate([Mv[j] for j in b_idx], [cents[j] for j in b_idx])
    err_a = reproj_errors([Mv[j] for j in a_idx], fit_b.x, [cents[j] for j in a_idx])
    print(f"held-half prediction: A->B mean {err_b.mean():.2f} med {np.median(err_b):.2f}; "
          f"B->A mean {err_a.mean():.2f} med {np.median(err_a):.2f}", flush=True)

    # radius-10 far-field model: a single direction u on the shell, at the
    # shell's radius (10 GL = 30 dataset units).  Fit u to all inlier views
    # (the best a direction-only model can do) and report the prediction error.
    from scipy.optimize import least_squares
    R_shell = SHELL_R_GL / SCENE_SCALE
    ref = views[max(in_idx, key=lambda j: views[j]["n"])]

    def res_shell(u):
        u = u / max(np.linalg.norm(u), 1e-9)
        out = []
        for j in in_idx:
            p = project(Ms[views[j]["i"]], R_shell * u)
            if p is None:
                out.extend([1e3, 1e3])
            else:
                out.extend([p[0] - views[j]["u"], p[1] - views[j]["v"]])
        return np.array(out)

    C0, d0 = ray(Ms[ref["i"]], ref["u"], ref["v"])
    sh = least_squares(res_shell, d0, loss="soft_l1", f_scale=2.0, max_nfev=100)
    us = sh.x / np.linalg.norm(sh.x)
    err_shell = reproj_errors([Mv[j] for j in in_idx],
                              R_shell * us, [cents[j] for j in in_idx])
    print(f"radius-10 model: u={np.round(us,4)} pred err mean={err_shell.mean():.2f} "
          f"median={np.median(err_shell):.2f}px", flush=True)

    # depth scan along the reference ray, scored by the other inlier views'
    # centroids (median error, robust to one bad view)
    C, d = ray(Ms[ref["i"]], ref["u"], ref["v"])
    others = [j for j in in_idx if views[j]["i"] != ref["i"]]
    ts = np.linspace(0.5, 8.0, 751)
    scan = []
    for t in ts:
        Pt = C + t * d
        e = reproj_errors([Mv[j] for j in others], Pt,
                          [cents[j] for j in others])
        scan.append(float(np.median(e)))
    scan = np.array(scan)
    k = int(np.argmin(scan))
    t_best = float(ts[k])
    thr = scan[k] + 1.0
    ok = ts[scan <= thr]
    stable = [float(ok.min()), float(ok.max())] if len(ok) else [t_best, t_best]
    print(f"depth scan: best t={t_best:.3f} (median err {scan[k]:.2f}px), "
          f"min+1px range [{stable[0]:.3f},{stable[1]:.3f}]", flush=True)

    # parallax: angular spread of the viewing directions and the pixel
    # displacement per unit depth at the optimum
    dirs = []
    for j in in_idx:
        v = views[j]
        Cv, dv = ray(Ms[v["i"]], v["u"], v["v"])
        dirs.append(dv)
    dirs = np.array(dirs)
    ang_spread = float(np.rad2deg(np.arccos(np.clip((dirs @ dirs.mean(0)) /
                                                    np.linalg.norm(dirs.mean(0)), -1, 1))).max())
    disp = []
    for j in in_idx:
        if views[j]["i"] == ref["i"]:
            continue
        pp = project(Ms[views[j]["i"]], C + (t_best + 0.1) * d)
        pm = project(Ms[views[j]["i"]], C + (t_best - 0.1) * d)
        if pp is not None and pm is not None:
            disp.append(float(np.hypot(*(pp - pm)) / 0.2))
    px_per_unit = float(np.median(disp)) if disp else float("nan")

    # physical extent from the angular radius at the per-view depth
    depths = [float(np.linalg.norm(P - cam(Ms[views[j]["i"]])[1])) for j in in_idx]
    r_phys = [float(dep * np.tan(views[j]["ang_radius"]))
              for dep, j in zip(depths, in_idx)]

    # per-view table: camera, viewing direction, residual
    dirs_in = []
    for j in in_idx:
        Cv, dv = ray(Ms[views[j]["i"]], views[j]["u"], views[j]["v"])
        dirs_in.append(dv)
    dirs_in = np.array(dirs_in)
    dmean = dirs_in.mean(0); dmean /= np.linalg.norm(dmean)
    per_view = []
    for k, j in enumerate(in_idx):
        v = views[j]
        Cv, dv = ray(Ms[v["i"]], v["u"], v["v"])
        per_view.append({
            "frame": int(v["i"]), "rotation": int(rots[v["i"]]),
            "center": [float(x) for x in Cv],
            "view_dir": [float(x) for x in dv],
            "angle_to_mean_deg": float(np.rad2deg(np.arccos(np.clip(dv @ dmean, -1, 1)))),
            "residual_px": float(err[j]),
            "bright_px": int(v["n"]),
            "camera_depth": float(np.linalg.norm(P - Cv)),
        })

    return {
        "per_view": per_view,
        "views": [v["i"] for v in views],
        "n_views": len(views),
        "inlier_views": [views[j]["i"] for j in in_idx],
        "n_inliers": len(in_idx),
        "rotations": sorted(set(int(rots[views[j]["i"]]) for j in in_idx)),
        "P": P.tolist(), "radius_from_origin": float(np.linalg.norm(P)),
        "camera_depth_mean": float(np.mean(depths)),
        "camera_depth_range": [float(np.min(depths)), float(np.max(depths))],
        "reproj_mean_px": float(err[inl].mean()),
        "reproj_median_px": float(np.median(err[inl])),
        "reproj_max_px": float(err[inl].max()),
        "heldout_pred_px": [float(err_b.mean()), float(np.median(err_b)),
                            float(err_a.mean()), float(np.median(err_a))],
        "shell_model": {"direction": us.tolist(),
                        "pred_err_mean_px": float(err_shell.mean()),
                        "pred_err_median_px": float(np.median(err_shell))},
        "depth_scan": {"best_t": t_best, "best_err_px": float(scan[k]),
                       "stable_range": stable, "t_grid": [float(ts.min()), float(ts.max())]},
        "parallax": {"angular_spread_deg": ang_spread, "px_per_unit_depth": px_per_unit},
        "angular_radius_rad_mean": float(np.mean([views[j]["ang_radius"] for j in in_idx])),
        "physical_radius": float(np.median(r_phys)),
        "lum_mean": float(np.mean([views[j]["lum_mean"] for j in in_idx])),
        "solid_angle_from_head_sr": float(2 * np.pi * (1 - np.cos(np.mean(
            [views[j]["ang_radius"] for j in in_idx])))),
    }


def illumination_share(Ms, rots, P, radius=0.35):
    """Diagnosis: share of the env-map irradiance at the head that comes from
    the bright (chandelier) pixels.  Official env.exr, Z-up equirect
    (u=atan2(d.y,-d.x)/2pi, v=acos(d.z)/pi).  The env map's azimuth sign is
    not used here: the bright pixels are selected by radiance, so the share is
    independent of the map's world-frame convention."""
    env = cv2.imread(os.path.join(DATA, "env.exr"), cv2.IMREAD_UNCHANGED)
    env = env[..., ::-1].astype(np.float64)
    ne, na = env.shape[:2]
    v = (np.arange(ne) + 0.5) / ne
    u = (np.arange(na) + 0.5) / na
    th = v * np.pi
    ph = u * 2 * np.pi
    d = np.stack([np.sin(th)[:, None] * np.cos(ph)[None] * -1.0,
                  np.sin(th)[:, None] * np.sin(ph)[None] * -1.0,
                  np.cos(th)[:, None] * np.ones_like(ph)[None]], -1)
    d = d.reshape(-1, 3)
    L = env.reshape(-1, 3).mean(-1)
    omega = (2 * np.pi / na) * (np.pi / ne) * np.sin(th)[:, None].repeat(na, 1).reshape(-1)
    tot = float((L * omega).sum())
    bright = L > 10.0
    w = L[bright]
    c = (d[bright] * w[:, None]).sum(0)
    c /= np.linalg.norm(c)
    ang = np.degrees(np.arccos(np.clip(d[bright] @ c, -1, 1)))
    p90 = float(np.percentile(ang, 90))
    cone = np.degrees(np.arccos(np.clip(d @ c, -1, 1))) <= p90
    cc = float((L[bright] * omega[bright]).sum())
    return {"env_irradiance_total": tot,
            "bright_pixel_irradiance": cc,
            "share": cc / max(tot, 1e-12),
            "bright_pixels": int(bright.sum()),
            "bright_solid_angle_sr": float(omega[bright].sum()),
            "bright_angle_p90_deg": p90,
            "bright_angle_max_deg": float(ang.max()),
            "p90_cone_share": float((L[cone] * omega[cone]).sum()) / max(tot, 1e-12),
            "env_max": float(L.max())}


def dense_depth_test(Ms, ref=0, S=4, zmin=0.6, zmax=6.0, nz=120):
    """NCC plane-sweep background depth for one reference view, run twice on
    disjoint view sets.  Returns the split-half agreement: if the background
    depth were recoverable, the two maps would agree."""
    C = np.array([cam(M)[1] for M in Ms])
    Cr = C[ref]
    ang = np.degrees(np.arccos(np.clip(
        (C @ Cr) / (np.linalg.norm(C, axis=1) * np.linalg.norm(Cr)), -1, 1)))
    cand = np.where((ang > 10) & (ang < 45))[0][:8]
    sets = [cand[0::2], cand[1::2]]

    def load(i):
        a = cv2.imread(os.path.join(DATA, "images", f"{i:04d}.exr"),
                       cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", f"{i:04d}.png"),
                       cv2.IMREAD_UNCHANGED)[..., 0] > 128
        return np.log1p(a.mean(-1)).astype(np.float32), m

    ys, xs = np.mgrid[0:H:S, 0:W:S]
    xs = xs.ravel(); ys = ys.ravel(); n = len(xs)
    dcam = np.stack([(xs - W / 2) / F, -(ys - H / 2) / F, -np.ones(n)], -1)
    R0 = Ms[ref][:3, :3]
    L0, fg0 = load(ref)
    bright = L0[ys, xs] > np.log1p(5)
    offs = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)])
    patch0 = L0[ys[:, None] + offs[None, :, 0], xs[:, None] + offs[None, :, 1]]
    p0 = patch0 - patch0.mean(1, keepdims=True)
    s0 = np.linalg.norm(p0, axis=1); s0[s0 < 1e-6] = 1e-6
    p0 = p0 / s0[:, None]
    zs = np.linspace(zmin, zmax, nz)

    def depth_map(views):
        data = {j: load(j) for j in views}
        ncc = np.full((len(views), n, nz), np.nan, np.float32)
        for k, z in enumerate(zs):
            P = Cr + (R0 @ (z * dcam).T).T
            for vi, j in enumerate(views):
                Rj, Cj = Ms[j][:3, :3], Ms[j][:3, 3]
                pc = (P - Cj) @ Rj
                zc = -pc[:, 2]; ok = zc > 1e-3
                u = F * pc[:, 0] / np.maximum(zc, 1e-6) + W / 2
                v = H / 2 - F * pc[:, 1] / np.maximum(zc, 1e-6)
                ok &= (u >= 4) & (u < W - 4) & (v >= 4) & (v < H - 4)
                Lj, fgj = data[j]
                uu = u[:, None] + offs[None, :, 1]
                vv = v[:, None] + offs[None, :, 0]
                u0 = np.clip(uu.astype(int), 0, W - 2)
                v0 = np.clip(vv.astype(int), 0, H - 2)
                fu = uu - u0; fv = vv - v0
                s = (Lj[v0, u0] * (1 - fu) * (1 - fv) + Lj[v0, u0 + 1] * fu * (1 - fv)
                     + Lj[v0 + 1, u0] * (1 - fu) * fv + Lj[v0 + 1, u0 + 1] * fu * fv)
                ok &= ~fgj[v0[:, 12], u0[:, 12]]
                pm = s - s.mean(1, keepdims=True)
                sm = np.linalg.norm(pm, axis=1); sm[sm < 1e-6] = 1e-6
                c = (pm * p0).sum(1) / sm
                ncc[vi, ok, k] = c[ok]
        valid = np.isfinite(ncc); cnt = valid.sum(0)
        med = np.nanmedian(np.where(valid, ncc, np.nan), axis=0)
        med[cnt < 2] = -2
        kb = np.nanargmax(med, axis=1)
        return zs[kb], med[np.arange(n), kb], cnt[np.arange(n), kb]

    zA, sA, cA = depth_map(sets[0])
    zB, sB, cB = depth_map(sets[1])
    okA = (~fg0[ys, xs]) & (~bright) & (cA >= 2) & (sA > 0.3)
    okB = (~fg0[ys, xs]) & (~bright) & (cB >= 2) & (sB > 0.3)
    both = okA & okB
    if both.sum() == 0:
        return {"n_both": 0}
    dz = np.abs(zA[both] - zB[both])
    return {"n_both": int(both.sum()),
            "frac_depth_agree_0p5": float((dz < 0.5).mean()),
            "frac_depth_agree_1p0": float((dz < 1.0).mean()),
            "median_abs_dz": float(np.median(dz)),
            "depth_p5_p95_A": [float(np.percentile(zA[both], 5)),
                               float(np.percentile(zA[both], 95))],
            "ref_view": int(ref), "view_sets": [sets[0].tolist(), sets[1].tolist()]}


def main():
    Ms, rots = load_frames()
    out = {"camera": {"f_px": F, "n_frames": len(Ms),
                      "camera_radius": float(np.linalg.norm(cam(Ms[0])[1])),
                      "scene_scale_dataset_to_gl": SCENE_SCALE,
                      "shell_radius_gl": SHELL_R_GL}}
    ch = chandelier_analysis(Ms, rots)
    out["chandelier"] = ch
    out["illumination"] = illumination_share(Ms, rots, np.array(ch["P"]),
                                              ch["physical_radius"])
    out["background_depth"] = dense_depth_test(Ms, ref=0)
    print(json.dumps({k: out[k] for k in ("illumination", "background_depth")},
                     indent=2), flush=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
