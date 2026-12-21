"""§5.16R Hotdog multi-lamp geometry build (train images/masks only).

Reproduces the §4.40 detection/threshold/triangulation/reprojection/merge/strict
rule on Hotdog training views, then uses Hotdog_5_16/bedroom516.proposals and
geometry(points, hits) for the 4608-point shell/local partition.  No test
image/mask, no NeRF output, no Head/Teapot light geometry is used.
"""
from __future__ import annotations
import argparse, itertools, json, os, sys, time
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import hotdog_common516r as C

TOL_PX = 15.0
MIN_SUPPORT = 4
MIN_FRAC = 0.30
BRIGHT = 20.0
STRICT_SUPPORT = 8
STRICT_ERR = 8.0
N = 4608
RADIUS = 1.5
MIN_HITS = 3
BLOCK = 64
STRIDE = 16


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta),
                     np.cos(phi)], 1)


def setup_pipeline(u0_dir, step=1999):
    C.setup_runtime()
    import torch, yaml
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.scripts import train as _train  # noqa: F401
    import hotdog_guard516r as G
    G.install("train")
    u0_dir = Path(u0_dir).resolve()
    cfg_path = u0_dir / "config.yml"
    cfg = yaml.load(cfg_path.read_text(encoding="utf8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = u0_dir / "nerfstudio_models"
    cfg.load_step = int(step)
    cfg.pipeline.datamanager.eval_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.eval_num_times_to_repeat_images = 0
    cfg.pipeline.datamanager.train_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.train_num_times_to_repeat_images = 0
    cfg.pipeline.datamanager.dataparser.load_mask = False
    cfg.pipeline.datamanager.dataparser.test_data = None
    cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    from nerfstudio.utils.eval_utils import eval_setup
    config, pipeline, ckpt_path, loaded_step = eval_setup(None, _config=cfg,
                                                          test_mode="test")
    if int(loaded_step) != int(step):
        raise RuntimeError(("u0 load step", loaded_step, step))
    return config, pipeline, Path(ckpt_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--u0-dir", default=str(C.CALIB_ROOT / "u0" / "sdf-nerfacto" / "v1"))
    ap.add_argument("--out-dir", default=str(C.GEOM_DIR))
    args = ap.parse_args()
    C.GEOM_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    config, pipeline, ckpt = setup_pipeline(args.u0_dir)
    plan_sha = C.sha256_file(C.R / "plan516r.json")
    dm = pipeline.datamanager
    import cv2
    rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stems = [f[:-4] for f in files]
    if len(stems) != 180 or sorted(stems) != C.TRAIN:
        raise RuntimeError(("train split", len(stems)))
    cams = dm.mi_train_dataset.cameras
    c2w = cams.camera_to_worlds.detach().cpu().numpy()
    if c2w.shape[0] != 180:
        raise RuntimeError(("camera count", c2w.shape))
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(c2w))]
    uniq_rots = sorted(set(rots))
    print(f"[geom] cams {len(c2w)} rotations {uniq_rots} files0 {files[0]}", flush=True)

    # ---- training image/mask reads only ----
    lums, masks = {}, {}
    mask_usage = []
    for j in range(len(cams)):
        name = files[j]
        stem = stems[j]
        if stem not in C.TRAIN:
            raise RuntimeError(("non-training image", stem))
        im = cv2.imread(str(C.DATA / "images" / name), cv2.IMREAD_UNCHANGED)
        mk = cv2.imread(str(C.DATA / "masks" / (stem + ".png")), cv2.IMREAD_UNCHANGED)
        if im is None or mk is None:
            raise RuntimeError(("missing training image/mask", name, stem))
        if im.shape[:2] != (512, 512) or mk.shape[:2] != (512, 512):
            raise RuntimeError(("resolution", name, im.shape, mk.shape))
        if mk.ndim == 3:
            mk = mk[:, :, 0]
        lums[j] = im[:, :, ::-1].astype(np.float64).mean(-1)
        masks[j] = mk > 128
        mask_usage.append({"stem": stem, "use": "geometry lamp detection background mask"})

    def ray_of(j, u, v):
        M = c2w[j]
        cam = np.array([(u - 256.0) / 256.0, -(v - 256.0) / 256.0, -1.0])
        d = M[:3, :3] @ cam
        return M[:3, 3], d / np.linalg.norm(d)

    def proj(M, X):
        pc = (X - M[:3, 3]) @ M[:3, :3]
        if pc[2] >= -1e-6:
            return None
        return 256.0 * pc[0] / (-pc[2]) + 256.0, -256.0 * pc[1] / (-pc[2]) + 256.0

    # component detection (original thresholds)
    bulbs = []
    views_with = {r: 0 for r in uniq_rots}
    comps_per_group = {r: 0 for r in uniq_rots}
    for j in range(len(cams)):
        lum = lums[j]
        b = ((lum > 60) & (~masks[j])).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(b, 8)
        got = 0
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 15 or lum[lab == i].max() < 75:
                continue
            if x <= 2 or y <= 2 or x + w >= 510 or y + h >= 510:
                continue
            ys, xs = np.nonzero(lab == i)
            bulbs.append({"j": j, "rot": rots[j], "cx": float(xs.mean()),
                          "cy": float(ys.mean()), "area": int(a),
                          "peak": float(lum[ys, xs].max())})
            got += 1
        if got:
            views_with[rots[j]] += 1
            comps_per_group[rots[j]] += got
    for b in bulbs:
        b["C"], b["d"] = ray_of(b["j"], b["cx"], b["cy"])
    print(f"[geom] bulbs {len(bulbs)} frames_with {len({b['j'] for b in bulbs})}", flush=True)

    def intersect(a, b):
        o1, d1, o2, d2 = a["C"], a["d"], b["C"], b["d"]
        w0 = o1 - o2
        B = d1 @ d2; D = d1 @ w0; E = d2 @ w0
        den = 1.0 - B * B
        if abs(den) < 1e-9:
            return None
        s = (B * E - D) / den; t = (E - B * D) / den
        if s < 0.05 or t < 0.05:
            return None
        p1, p2 = o1 + s * d1, o2 + t * d2
        return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))

    depth = {"groups": {}, "n_components": len(bulbs),
             "n_frames_with_components": len({b["j"] for b in bulbs})}
    for r in uniq_rots:
        group = [j for j in range(len(cams)) if rots[j] == r]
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
                pr = proj(c2w[j], cen)
                if pr is None or not (0 <= pr[0] < 512 and 0 <= pr[1] < 512):
                    continue
                xi, yi = int(round(pr[0])), int(round(pr[1]))
                if not (0 <= xi < 512 and 0 <= yi < 512):
                    continue
                if masks[j][yi, xi]:
                    continue
                valid += 1
                cand = [b for b in sub if b["j"] == j]
                e = min([np.hypot(b["cx"] - pr[0], b["cy"] - pr[1]) for b in cand],
                        default=np.inf)
                errs.append(e)
                if e < TOL_PX and float(lums[j][yi, xi]) > BRIGHT:
                    support += 1
            if valid and support >= MIN_SUPPORT and support / valid >= MIN_FRAC:
                accepted.append({"center": [float(x) for x in cen], "n_pairs": int(num),
                                 "valid_frames": int(valid), "support": int(support),
                                 "support_frac": float(support / valid),
                                 "median_reproj_px": float(np.median(errs)) if errs else None})
        depth["groups"][str(r)] = {"n_frames": len(group), "n_components": len(sub),
                                    "n_tight_pairs": int(len(pts)),
                                    "n_clusters": len(clusters), "accepted": accepted}
    # merge + strict filter
    pts = []
    for g, gi in depth["groups"].items():
        for r in gi["accepted"]:
            pts.append((np.array(r["center"]), r["support"], r["median_reproj_px"], float(g)))
    pts.sort(key=lambda t: -t[1])
    merged = []
    for P, s, e, g in pts:
        for m in merged:
            if np.linalg.norm(m["P"] - P) < 0.05:
                m["members"].append((P, s, e, g))
                m["P"] = np.mean([x[0] for x in m["members"]], 0)
                m["support"] = max(m["support"], s)
                m["err"] = min(m["err"], e)
                m["groups"].add(g)
                break
        else:
            merged.append({"P": P, "members": [(P, s, e, g)], "support": s,
                           "err": e, "groups": {g}})
    strict = [m for m in merged if m["support"] >= STRICT_SUPPORT and m["err"] is not None
              and m["err"] <= STRICT_ERR and len(m["groups"]) >= 2]
    rows = []
    for m in strict:
        P = m["P"]; support = 0; errs = []; rays = []
        for j in range(len(cams)):
            pr = proj(c2w[j], P)
            if pr is None or not (0 <= pr[0] < 512 and 0 <= pr[1] < 512):
                continue
            xi, yi = int(round(pr[0])), int(round(pr[1]))
            if not (0 <= xi < 512 and 0 <= yi < 512):
                continue
            if masks[j][yi, xi]:
                continue
            cand = [b for b in bulbs if b["j"] == j]
            e = min([np.hypot(b["cx"] - pr[0], b["cy"] - pr[1]) for b in cand],
                    default=np.inf)
            errs.append(e)
            if e < TOL_PX and float(lums[j][yi, xi]) > BRIGHT:
                support += 1
                v = P - c2w[j, :3, 3]; rays.append(v / np.linalg.norm(v))
        ang = 0.0
        for a, b in itertools.combinations(rays, 2):
            ang = max(ang, float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))))
        rows.append({"center": [float(x) for x in P], "support_all": support,
                     "support_groups": len(m["groups"]),
                     "median_reproj_px": float(np.median(errs)) if errs else None,
                     "max_intersection_deg": ang})
    rep = {"plan_sha256": plan_sha, "scene": "hotdog-diffuse_in_bedroom_v2_rotated",
           "fit_seed": 42, "u0_config": str(Path(args.u0_dir) / "config.yml"),
           "u0_checkpoint": str(ckpt),
           "u0_checkpoint_sha256": C.sha256_file(ckpt),
           "n_train": len(cams), "n_rot_groups": len(uniq_rots),
           "rotations": {str(r): rots.count(r) for r in uniq_rots},
           "thresholds": {"tol_px": TOL_PX, "min_support": MIN_SUPPORT,
                          "min_frac": MIN_FRAC, "bright": BRIGHT,
                          "strict_support": STRICT_SUPPORT, "strict_err": STRICT_ERR,
                          "min_hits": MIN_HITS, "block": BLOCK, "stride": STRIDE},
           "t_utc_start": C.now_utc(), "mask_usage": mask_usage,
           "depth": {"n_components": depth["n_components"],
                     "n_frames_with_components": depth["n_frames_with_components"],
                     "per_group": {g: {"n_frames": v["n_frames"],
                                        "n_components": v["n_components"],
                                        "views_with_components": views_with[float(g)],
                                        "accepted": len(v["accepted"])}
                                   for g, v in depth["groups"].items()},
                     "n_merged": len(merged), "n_strict": len(strict)},
           "strict": rows}
    # ---- Hotdog 4608 grid / hit counts / partition ----
    if not strict:
        rep["valid"] = False
        rep["reason"] = "no strict lamp candidates under locked rule"
        C.dump(rep, out_dir / "geometry_meta.json")
        raise SystemExit("no strict lamp candidates; local light modelling failed")
    P = np.stack([m["P"] for m in strict])
    grid = fib_sphere(N)
    # project each strict star through the grid directions exactly as §4.40:
    # X = grid * depth(nearest strict emitter direction); hit counts from training lamps
    depths = np.linalg.norm(P, axis=1)
    dirs = np.stack([m["P"] / np.linalg.norm(m["P"]) for m in strict], 0)
    dot = grid @ dirs.T
    near = np.argmax(dot, 1)
    gdepth = depths[near]
    X = grid * gdepth[:, None]
    lamp = [((~masks[j]) & (lums[j] > 20.0)) for j in range(len(cams))]
    hit = np.zeros(N, np.int64)
    for j in range(len(cams)):
        R = c2w[j, :3, :3]; Cc = c2w[j, :3, 3]
        pc = (X - Cc) @ R
        front = pc[:, 2] < -1e-9
        u = 256.0 * pc[:, 0] / np.where(front, -pc[:, 2], 1.0) + 256.0
        v = -256.0 * pc[:, 1] / np.where(front, -pc[:, 2], 1.0) + 256.0
        inimg = front & (u >= 0) & (u < 512) & (v >= 0) & (v < 512)
        ui = np.clip(np.round(u).astype(int), 0, 511)
        vi = np.clip(np.round(v).astype(int), 0, 511)
        hit += inimg & lamp[j][vi, ui]
    sel = np.nonzero(hit >= MIN_HITS)[0]
    # use Hotdog CPU reference proposals/geometry unmodified
    from bedroom516 import geometry as bedroom_geometry, proposals, grid as ref_grid, WIDTH
    ref_grid_np = ref_grid()
    if not np.array_equal(ref_grid_np, grid):
        raise RuntimeError("fib grid mismatch with bedroom516 reference")
    geom = bedroom_geometry(P, hit)
    # attach canonical metadata; preserve float32 arrays exactly from reference
    centers = np.asarray(geom["centers"], np.float32)
    scales = np.asarray(geom["scales"], np.float32)
    quats = np.asarray(geom["quats"], np.float32)
    opacities = np.asarray(geom["opacities"], np.float32)
    ns = int(geom["n_shell"]); nl = int(geom["n_local"])
    if "centers" in geom:
        if not np.array_equal(geom["global_to_grid"][:ns], np.flatnonzero(hit < MIN_HITS)):
            raise RuntimeError("global_to_grid prefix != far ids")
    # reprojection quality of selected X in training views
    dists = []
    for j in range(len(cams)):
        R = c2w[j, :3, :3]; Cc = c2w[j, :3, 3]
        pc = (X[sel] - Cc) @ R
        front = pc[:, 2] < -1e-9
        u = 256.0 * pc[:, 0] / np.where(front, -pc[:, 2], 1.0) + 256.0
        v = -256.0 * pc[:, 1] / np.where(front, -pc[:, 2], 1.0) + 256.0
        inimg = front & (u >= 0) & (u < 512) & (v >= 0) & (v < 512)
        if not inimg.any() or not lamp[j].any():
            continue
        dt = cv2.distanceTransform((~lamp[j]).astype(np.uint8), cv2.DIST_L2, 5)
        ui = np.clip(np.round(u[inimg]).astype(int), 0, 511)
        vi = np.clip(np.round(v[inimg]).astype(int), 0, 511)
        dists.append(dt[vi, ui])
    dists = np.concatenate(dists) if dists else np.zeros(0)
    rep["geometry"] = {
        "n_selected": int(len(sel)), "hit_max": int(hit.max()),
        "hit_hist": {str(k): int((hit == k).sum()) for k in sorted(set(hit.tolist()))},
        "reproj_median_px": float(np.median(dists)) if len(dists) else None,
        "reproj_p90_px": float(np.percentile(dists, 90)) if len(dists) else None,
        "n_shell": ns, "n_local": nl,
        "shell_ids_grid_first_last": [int(geom["global_to_grid"][0]),
                                      int(geom["global_to_grid"][ns - 1])],
        "local_grid_ids_first10": [int(x) for x in geom["global_to_grid"][ns:ns + 10]],
        "local_grid_ids_all": [int(x) for x in geom["global_to_grid"][ns:]],
        "axes": np.asarray(geom["axes"], np.float64).tolist(),
        "width": float(WIDTH),
        "valid": bool(len(sel) > 0 and nl > 0),
        "proposals_sha256": C.sha256_arr(np.asarray(proposals(P), np.float64)),
        "global_to_grid": np.asarray(geom["global_to_grid"], np.int64).tolist(),
        "grid_to_global": np.asarray(geom["grid_to_global"], np.int64).tolist(),
        "selected_grid_ids": sel.astype(np.int64).tolist(),
        "hit_counts": hit.astype(np.int64).tolist(),
    }
    rep["valid"] = bool(len(sel) > 0 and nl > 0 and ns >= 2 and ns + nl == N)
    rep["t_utc_end"] = C.now_utc()
    if not rep["valid"]:
        C.dump(rep, out_dir / "geometry_meta.json")
        raise SystemExit("invalid Hotdog local/shell partition; local light modelling failed")
    import torch
    torch.save({
        "centers": torch.from_numpy(centers), "scales": torch.from_numpy(scales),
        "quats": torch.from_numpy(quats), "opacities": torch.from_numpy(opacities),
        "global_to_grid": torch.from_numpy(np.asarray(geom["global_to_grid"], np.int64)),
        "grid_to_global": torch.from_numpy(np.asarray(geom["grid_to_global"], np.int64)),
        "shell_mask": torch.from_numpy(np.asarray(geom["shell_mask"], bool)),
        "axes": torch.from_numpy(np.asarray(geom["axes"], np.float64)),
        "n_shell": torch.tensor(ns, dtype=torch.int64),
        "n_local": torch.tensor(nl, dtype=torch.int64),
        "width": torch.tensor(float(WIDTH), dtype=torch.float64),
    }, str(out_dir / "geometry.pt"))
    rep["geometry_pt_sha256"] = C.sha256_file(out_dir / "geometry.pt")
    rep["strict_points_sha256"] = C.sha256_arr(P.astype(np.float64))
    rep["hits_sha256"] = C.sha256_arr(hit.astype(np.int64))
    C.dump(rep, out_dir / "geometry_meta.json")
    print(f"[geom] DONE n_shell={ns} n_local={nl} strict={len(strict)} "
          f"hit_max={int(hit.max())} median_reproj={rep['geometry']['reproj_median_px']}", flush=True)


if __name__ == "__main__":
    main()
