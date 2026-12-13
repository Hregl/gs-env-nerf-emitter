"""§4.40: run the Teapot lamp-localisation + geometry rule unchanged on Head.

Only dataset/config paths change.  Detection, thresholds, grouping, ray
intersection, clustering, held-out reprojection and the 4,608-point/radius-1.5
selection are the Teapot originals.  Uses the 180 training views only (the
dataparser test split is every 10th image and is not read).
"""
import itertools, json, os, sys, time
import cv2, numpy as np, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA_ROOT = REPO + "/data/instant-ngp"
OUT = r"D:/projPaperNew/results/cross_scene_lamp_40"
TOL_PX = 15.0
MIN_SUPPORT = 4
MIN_FRAC = 0.30
BRIGHT = 20.0
STRICT_SUPPORT = 8
STRICT_ERR = 8.0
N = 4608
RADIUS = 1.5
MIN_HITS = 3
SCENES = {
    "teapot": {
        "data": DATA_ROOT + "/teapot-unirough-0.2_in_bedroom_v2_rotated",
        "cfg": REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml",
    },
    "head": {
        "data": DATA_ROOT + "/head_in_staircase_v2_rotated",
        "cfg": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml",
    },
}


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], 1)


def run_scene(scene):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    info = SCENES[scene]
    DATA, CFG = info["data"], info["cfg"]
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    if getattr(cfg, "load_dir", None) is None:
        cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    cams = dm.mi_train_dataset.cameras
    rot = pipeline.rotater
    c2w = cams.camera_to_worlds.numpy()
    train_files = [os.path.basename(str(x))
                   for x in dm.train_dataset._dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(cams))]
    rep = {"scene": scene, "n_train": len(cams), "rotations": {str(r): rots.count(r) for r in sorted(set(rots))}}
    lums, masks = {}, {}
    for j in range(len(cams)):
        name = train_files[j]
        im = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)
        mk = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                        cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        lums[j] = im[:, :, ::-1].astype(np.float64).mean(-1)
        masks[j] = mk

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
    views_with = {r: 0 for r in sorted(set(rots))}
    comps_per_group = {r: 0 for r in sorted(set(rots))}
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
            bulbs.append({"j": j, "rot": rots[j], "cx": float(xs.mean()), "cy": float(ys.mean()),
                          "area": int(a), "peak": float(lum[ys, xs].max())})
            got += 1
        if got:
            views_with[rots[j]] += 1
            comps_per_group[rots[j]] += got
    for b in bulbs:
        b["C"], b["d"] = ray_of(b["j"], b["cx"], b["cy"])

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
    for r in sorted(set(rots)):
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
                e = min([np.hypot(b["cx"] - pr[0], b["cy"] - pr[1]) for b in cand], default=np.inf)
                errs.append(e)
                if e < TOL_PX and float(lums[j][yi, xi]) > BRIGHT:
                    support += 1
            if valid and support >= MIN_SUPPORT and support / valid >= MIN_FRAC:
                accepted.append({"center": [float(x) for x in cen], "n_pairs": int(num),
                                 "valid_frames": int(valid), "support": int(support),
                                 "support_frac": float(support / valid),
                                 "median_reproj_px": float(np.median(errs)) if errs else None})
        depth["groups"][str(int(r))] = {"n_frames": len(group), "n_components": len(sub),
                                        "n_tight_pairs": int(len(pts)), "n_clusters": len(clusters),
                                        "accepted": accepted}
    # merge + strict filter (geometry rule)
    pts = []
    for g, gi in depth["groups"].items():
        for r in gi["accepted"]:
            pts.append((np.array(r["center"]), r["support"], r["median_reproj_px"], float(g)))
    pts.sort(key=lambda t: -t[1])
    merged = []
    for P, s, e, g in pts:
        for m in merged:
            if np.linalg.norm(m["P"] - P) < 0.05:
                m["members"].append((P, s, e, g)); m["P"] = np.mean([x[0] for x in m["members"]], 0)
                m["support"] = max(m["support"], s); m["err"] = min(m["err"], e); m["groups"].add(g)
                break
        else:
            merged.append({"P": P, "members": [(P, s, e, g)], "support": s, "err": e, "groups": {g}})
    strict = [m for m in merged if m["support"] >= STRICT_SUPPORT and m["err"] is not None
              and m["err"] <= STRICT_ERR and len(m["groups"]) >= 2]
    rep["depth"] = {"n_components": depth["n_components"],
                    "n_frames_with_components": depth["n_frames_with_components"],
                    "per_group": {g: {"n_frames": v["n_frames"], "n_components": v["n_components"],
                                      "views_with_components": views_with[float(g)],
                                      "accepted": len(v["accepted"])}
                                  for g, v in depth["groups"].items()},
                    "n_merged": len(merged), "n_strict": len(strict)}
    # recompute support / angle over all 180 training views for the strict emitters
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
            e = min([np.hypot(b["cx"] - pr[0], b["cy"] - pr[1]) for b in cand], default=np.inf)
            errs.append(e)
            if e < TOL_PX and float(lums[j][yi, xi]) > BRIGHT:
                support += 1
                v = P - c2w[j, :3, 3]; rays.append(v / np.linalg.norm(v))
        ang = 0.0
        for a, b in itertools.combinations(rays, 2):
            ang = max(ang, float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))))
        rows.append({"center": [float(x) for x in P], "support_all": support,
                     "support_groups": len(m["groups"]), "median_reproj_px": float(np.median(errs)) if errs else None,
                     "max_intersection_deg": ang})
    rep["strict"] = rows
    # geometry selection with the original grid/radius
    if strict:
        P = np.stack([m["P"] for m in strict]); depths = np.linalg.norm(P, axis=1)
        dirs = fib_sphere(N); dot = dirs @ (P / depths[:, None]).T
        near = np.argmax(dot, 1); gdepth = depths[near]
        X = dirs * gdepth[:, None]
        lamp = [((~masks[j]) & (lums[j] > 20.0)) for j in range(len(cams))]
        hit = np.zeros(N, np.int64)
        for j in range(len(cams)):
            R, C = c2w[j, :3, :3], c2w[j, :3, 3]
            pc = (X - C) @ R
            front = pc[:, 2] < -1e-9
            u = 256.0 * pc[:, 0] / np.where(front, -pc[:, 2], 1.0) + 256.0
            v = -256.0 * pc[:, 1] / np.where(front, -pc[:, 2], 1.0) + 256.0
            inimg = front & (u >= 0) & (u < 512) & (v >= 0) & (v < 512)
            ui = np.clip(np.round(u).astype(int), 0, 511)
            vi = np.clip(np.round(v).astype(int), 0, 511)
            hit += inimg & lamp[j][vi, ui]
        sel = np.nonzero(hit >= MIN_HITS)[0]
        dists = []
        for j in range(len(cams)):
            R, C = c2w[j, :3, :3], c2w[j, :3, 3]
            pc = (X[sel] - C) @ R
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
        rep["geometry"] = {"n_selected": int(len(sel)), "hit_max": int(hit.max()),
                           "hit_hist": {str(k): int((hit == k).sum()) for k in sorted(set(hit.tolist()))},
                           "reproj_median_px": float(np.median(dists)) if len(dists) else None,
                           "reproj_p90_px": float(np.percentile(dists, 90)) if len(dists) else None,
                           "valid": bool(len(sel) > 0)}
    else:
        rep["geometry"] = {"n_selected": 0, "valid": False,
                           "reason": "no strict emitter candidates; the original rule has no depth to place near Gaussians"}
    json.dump(rep, open(os.path.join(OUT, f"{scene}.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for s in sys.argv[1:] or ["teapot", "head"]:
        print("=====", s, flush=True)
        run_scene(s)
