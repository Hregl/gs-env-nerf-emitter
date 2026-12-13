"""§3.1 depth check: can background emitters be localised at measured depths?

Protocol requested for light B: only Gaussians with multi-view parallax support
AND a held-out-view reprojection check may be moved to a measured depth; record
the localisable count, depth range, reprojection error and build wall clock, or
record that no reliable depth exists.

The training images' background is the bedroom scene, so depth information exists
in principle.  This script measures it two ways and writes a single table:

1. plane sweep.  For a pair of training views (same light-rotation group) every
   background pixel of the reference is swept along its ray; the photometric
   correlation against the second view is recorded versus depth, and compared
   with the same-direction (infinite-depth) correlation.  A finite-depth peak is
   the first piece of evidence that the background is not at infinity.
2. explicit emitter localisation.  Bright components (>60, peak >= 75) of the
   background - the ceiling lamp - are detected in every training frame.  All
   cross-view ray pairs inside a rotation group are intersected; tight
   intersections (miss < 0.03 scene units) are clustered.  Each cluster centre
   is then validated on held-out frames of the same group: it must reproject to
   within TOL_PX of a detected bright component on frames where it is not
   occluded by the teapot.  A cluster is accepted only with >= MIN_SUPPORT
   validated frames and >= MIN_FRAC of the frames in which it projects.

Correct image bookkeeping: the dataparser's train file list skips the test
frames (every 10th image), so frame j is read from train_files[j], not from the
sorted directory listing.  The rotation table is indexed by the same train index.

Usage: python experiments/background_depth_localize.py
"""
import itertools
import json
import os
import time

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
OUT = r"D:/projPaperNew/results/background_depth"
TOL_PX = 15.0
MIN_SUPPORT = 4
MIN_FRAC = 0.30
BRIGHT = 20.0


def main():
    t0 = time.time()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    os.makedirs(OUT, exist_ok=True)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    cams = dm.mi_train_dataset.cameras
    rot = pipeline.rotater
    c2w = cams.camera_to_worlds.numpy()
    train_files = [os.path.basename(str(x))
                   for x in dm.train_dataset._dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(cams))]
    print(f"train frames {len(cams)}, files {len(train_files)}, rotations "
          f"{ {r: rots.count(r) for r in sorted(set(rots))} }, load {time.time()-t0:.1f}s", flush=True)

    # ---- observations (correct train-file mapping)
    t_load = time.time()
    lums, masks = {}, {}
    for j in range(len(cams)):
        name = train_files[j]
        im = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)
        mk = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                        cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        lums[j] = np.log1p(im[:, :, ::-1].astype(np.float64).mean(-1))
        masks[j] = mk
    print(f"loaded {len(lums)} frames {time.time()-t_load:.1f}s", flush=True)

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

    # ---- 1) plane sweep on same-group pairs with a large baseline
    sweep_pairs = [(0, 4), (14, 24), (24, 34), (14, 34), (50, 80), (90, 120), (140, 170)]
    sweep = {}
    for ja, jb in sweep_pairs:
        if ja >= len(cams) or jb >= len(cams):
            continue
        if rots[ja] != rots[jb]:
            continue
        la, ma = lums[ja], masks[ja]; lb, mb = lums[jb], masks[jb]
        rng = np.random.default_rng(0)
        ys, xs = np.nonzero(~ma)
        sel = rng.choice(len(xs), 4000, replace=False)
        xs, ys = xs[sel], ys[sel]
        va = la[ys, xs]; keep = va > 1e-3
        xs, ys, va = xs[keep], ys[keep], va[keep]
        cam = np.stack([(xs - 256.0) / 256.0, -(ys - 256.0) / 256.0,
                        -np.ones_like(xs, dtype=float)], 1)
        d = cam @ c2w[ja, :3, :3].T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = c2w[ja, :3, 3]
        zs = np.concatenate([np.linspace(0.15, 2.0, 75), np.linspace(2.2, 6.0, 20)])
        cors = []
        for z in zs:
            X = o + z * d
            pc = (X - c2w[jb, :3, 3]) @ c2w[jb, :3, :3]
            u = 256.0 * pc[:, 0] / (-pc[:, 2]) + 256.0
            v = -256.0 * pc[:, 1] / (-pc[:, 2]) + 256.0
            xi = np.round(u).astype(int); yi = np.round(v).astype(int)
            ok = (pc[:, 2] < 0) & (xi >= 0) & (yi >= 0) & (xi < 512) & (yi < 512)
            vb = np.zeros(len(va)); vb[ok] = lb[yi[ok], xi[ok]]
            mm = np.ones(len(va)); mm[ok] = mb[yi[ok], xi[ok]]
            good = ok & (mm < 0.5)
            cors.append(float(np.corrcoef(va[good], vb[good])[0, 1]) if good.sum() >= 100 else np.nan)
        cors = np.array(cors)
        zinf = 50.0
        X = o + zinf * d
        pc = (X - c2w[jb, :3, 3]) @ c2w[jb, :3, :3]
        u = 256.0 * pc[:, 0] / (-pc[:, 2]) + 256.0; v = -256.0 * pc[:, 1] / (-pc[:, 2]) + 256.0
        xi = np.round(u).astype(int); yi = np.round(v).astype(int)
        ok = (pc[:, 2] < 0) & (xi >= 0) & (yi >= 0) & (xi < 512) & (yi < 512)
        vb = np.zeros(len(va)); vb[ok] = lb[yi[ok], xi[ok]]
        cinf = float(np.corrcoef(va[ok], vb[ok])[0, 1]) if ok.sum() >= 100 else float("nan")
        bi = int(np.nanargmax(cors))
        sweep[f"{ja}-{jb}"] = {"rot": rots[ja], "zs": zs.tolist(),
                               "corr": [None if np.isnan(c) else float(c) for c in cors],
                               "best_z": float(zs[bi]), "best_corr": float(cors[bi]),
                               "corr_inf": cinf}
        print(f"plane sweep ({ja},{jb}) rot {rots[ja]:.0f}: best z {zs[bi]:.2f} corr "
              f"{cors[bi]:.3f} vs infinity {cinf:.3f}", flush=True)

    # ---- 2) explicit emitter localisation with held-out reprojection validation
    t_det = time.time()
    bulbs = []
    for j in range(len(cams)):
        lum = np.expm1(lums[j])
        b = ((lum > 60) & (~masks[j])).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(b, 8)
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
    print(f"bright components {len(bulbs)} over {len({b['j'] for b in bulbs})} frames "
          f"{time.time()-t_det:.1f}s", flush=True)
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

    depth = {"tolerance_px": TOL_PX, "min_support": MIN_SUPPORT, "min_frac": MIN_FRAC,
             "groups": {}, "n_components": len(bulbs),
             "n_frames_with_components": len({b["j"] for b in bulbs}),
             "timing_s": {"detection": float(time.time() - t_det)}}
    t_loc = time.time()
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
                members = [i]; used[i] = True
                changed = True
                while changed:
                    changed = False
                    cen = np.mean(pts[members], 0)
                    for k in range(len(pts)):
                        if not used[k] and np.linalg.norm(pts[k] - cen) < 0.06:
                            members.append(k); used[k] = True; changed = True
                clusters.append((np.mean(pts[members], 0), len(members)))
        accepted, rejected = [], []
        for cen, num in sorted(clusters, key=lambda c: -c[1]):
            valid = 0; support = 0; errs = []
            for j in group:
                pr = proj(c2w[j], cen)
                if pr is None or not (0 <= pr[0] < 512 and 0 <= pr[1] < 512):
                    continue
                xi = int(round(pr[0])); yi = int(round(pr[1]))
                if not (0 <= xi < 512 and 0 <= yi < 512):
                    continue
                if masks[j][yi, xi]:
                    continue
                valid += 1
                cand = [b for b in sub if b["j"] == j]
                e = min([np.hypot(b["cx"] - pr[0], b["cy"] - pr[1]) for b in cand],
                        default=np.inf)
                errs.append(e)
                lumv = float(np.expm1(lums[j])[yi, xi])
                if e < TOL_PX and lumv > BRIGHT:
                    support += 1
            if valid == 0:
                continue
            rec = {"center": [float(x) for x in cen], "n_pairs": int(num),
                   "distance_from_teapot": float(np.linalg.norm(cen)),
                   "valid_frames": int(valid), "support": int(support),
                   "support_frac": float(support / valid),
                   "median_reproj_px": float(np.median(errs)) if errs else None}
            (accepted if (support >= MIN_SUPPORT and support / valid >= MIN_FRAC)
             else rejected).append(rec)
        depth["groups"][str(int(r))] = {
            "n_frames": len(group), "n_components": len(sub),
            "n_tight_pairs": int(len(pts)), "n_clusters": len(clusters),
            "accepted": accepted, "top_rejected": rejected[:5]}
        print(f"rot {int(r):3d}: {len(sub)} comps, {len(pts)} tight pairs, {len(clusters)} clusters, "
              f"accepted {len(accepted)}; best support "
              f"{accepted[0]['support'] if accepted else (rejected[0]['support'] if rejected else 0)}",
              flush=True)
    depth["timing_s"]["localisation"] = float(time.time() - t_loc)
    depth["n_accepted"] = int(sum(len(g["accepted"]) for g in depth["groups"].values()))
    depth["conclusion"] = ("no background component passes the held-out reprojection check"
                           if depth["n_accepted"] == 0 else
                           "localised components pass the held-out reprojection check")
    json.dump({"plane_sweep": sweep, "depth_check": depth},
              open(os.path.join(OUT, "depth_check.json"), "w"), indent=2)
    print(f"\naccepted total {depth['n_accepted']}; {depth['conclusion']}")
    print(f"total wall clock {time.time()-t0:.1f}s")
    print("wrote", os.path.join(OUT, "depth_check.json"))


if __name__ == "__main__":
    main()
