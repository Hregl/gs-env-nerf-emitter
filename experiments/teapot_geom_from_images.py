"""§3.5 geometry entirely from the training images (no env.exr, no old Bm).

Starting from a predetermined 4,608-position shell grid (Fibonacci sphere,
radius 1.5 GL), the lamp Gaussians are selected and placed using only:
  * the 180 training images + masks (bright background pixels, > 20),
  * the seven 3-D lamp points localised from those images (§3.1; stored in
    results/background_depth/depth_check.json, strict emitters),
  * the training cameras.
No GT environment map, no previous Bm shell, no original 16 indices and no
matching coefficients are read.

Selection rule (pre-registered): for a grid direction d, take the nearest
validated lamp point's direction and depth, place the Gaussian at d * depth,
project it into every training view, and count the views in which the projected
pixel is an observed bright background lamp pixel.  A Gaussian is moved if that
count >= 3.  Its scale is d/1.5 times the grid's base angular size.

Outputs
  results/teapot_geom_from_images.pt        geometry (radiance zeros)
  results/teapot_geom_from_images_gt.pt     same geometry, GT-map radiance
  results/teapot_geom_from_images/report.json

Usage: python experiments/teapot_geom_from_images.py
"""
import hashlib
import json
import math
import os
import time

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
DEPTH = r"D:/projPaperNew/results/background_depth/depth_check.json"
OUT = r"D:/projPaperNew/results/teapot_geom_from_images"
GEOM = r"D:/projPaperNew/results/teapot_geom_from_images.pt"
GEOM_GT = r"D:/projPaperNew/results/teapot_geom_from_images_gt.pt"
RADIUS = 1.5
N = 4608
MIN_HITS = 3
SH_C0 = 0.28209479177387814


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta),
                     np.cos(phi)], 1)


def sample_env(env, d):
    u = (np.arctan2(d[:, 1], -d[:, 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d[:, 2], -1.0, 1.0)) / np.pi
    eh, ew = env.shape[:2]
    px = np.clip((u * ew).astype(int), 0, ew - 1)
    py = np.clip((v * eh).astype(int), 0, eh - 1)
    return env[py, px]


def main():
    t0 = time.time()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    os.makedirs(OUT, exist_ok=True)

    points = json.load(open(DEPTH))["depth_check"]["groups"]
    emitters = []
    for g, info in points.items():
        for r in info["accepted"]:
            P = np.array(r["center"], dtype=float)
            emitters.append((P, r["support"], r["median_reproj_px"], float(g)))
    # the seven strict emitters: support >= 8, median reproj <= 8 px, >= 2 groups
    merged = []
    emitters.sort(key=lambda t: -t[1])
    for P, s, e, g in emitters:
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
    strict = [m for m in merged if m["support"] >= 8 and m["err"] <= 8 and len(m["groups"]) >= 2]
    P = np.stack([m["P"] for m in strict])
    depths = np.linalg.norm(P, axis=1)
    pdirs = P / depths[:, None]
    print(f"validated lamp points {len(strict)}: depths {depths.min():.3f}-{depths.max():.3f}", flush=True)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = CKPTS; cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    cams = dm.mi_train_dataset.cameras
    c2w = cams.camera_to_worlds.numpy()
    train_files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]

    # ---- observed lamp masks
    tl = time.time()
    lamp = []
    for j, name in enumerate(train_files):
        im = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        lamp.append((~m) & (im.mean(-1) > 20.0))
    print(f"loaded {len(lamp)} training images ({time.time()-tl:.1f}s)", flush=True)

    dirs = fib_sphere(N)
    # nearest point direction / depth per grid Gaussian
    dot = dirs @ pdirs.T
    near = np.argmax(dot, 1)
    gdepth = depths[near]
    X = dirs * gdepth[:, None]

    # ---- projection into every training view; count observed-lamp hits
    tp = time.time()
    hit = np.zeros(N, np.int64)
    valid_img = np.zeros(N, np.int64)
    dist_sum = np.zeros(N); dist_n = np.zeros(N)
    for j in range(len(cams)):
        R, C = c2w[j, :3, :3], c2w[j, :3, 3]
        pc = (X - C) @ R
        front = pc[:, 2] < -1e-9
        u = 256.0 * pc[:, 0] / np.where(front, -pc[:, 2], 1.0) + 256.0
        v = -256.0 * pc[:, 1] / np.where(front, -pc[:, 2], 1.0) + 256.0
        inimg = front & (u >= 0) & (u < 512) & (v >= 0) & (v < 512)
        ui = np.clip(np.round(u).astype(int), 0, 511)
        vi = np.clip(np.round(v).astype(int), 0, 511)
        hit_j = inimg & lamp[j][vi, ui]
        hit += hit_j
        valid_img += inimg
    print(f"projection {time.time()-tp:.1f}s", flush=True)

    sel = np.nonzero(hit >= MIN_HITS)[0]
    print(f"selected {len(sel)} Gaussians (hit>= {MIN_HITS}); "
          f"hit histogram " + str({k: int((hit == k).sum()) for k in sorted(set(hit.tolist()))}) +
          f" max {int(hit.max())}", flush=True)

    # ---- reprojection quality of the selected Gaussians: distance to the nearest
    # observed lamp pixel in every training view where they project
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
    reproj = {"median_px": float(np.median(dists)) if len(dists) else None,
              "p90_px": float(np.percentile(dists, 90)) if len(dists) else None,
              "frac_within_5px": float((dists <= 5).mean()) if len(dists) else None}

    # ---- geometry
    base_scale = RADIUS * math.tan(math.sqrt(4 * math.pi / N) / 2) * 1.1
    centers = torch.tensor(dirs * RADIUS, dtype=torch.float32)
    scales = torch.full((N, 3), base_scale, dtype=torch.float32)
    quats = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32).repeat(N, 1)
    opac = torch.full((N,), 0.95, dtype=torch.float32)
    sh = torch.zeros((N, 1, 3), dtype=torch.float32)
    dsel = gdepth[sel]
    centers[sel] = torch.tensor(dirs[sel] * dsel[:, None], dtype=torch.float32)
    scales[sel] = torch.tensor(np.repeat((base_scale * dsel / RADIUS)[:, None], 3, axis=1),
                               dtype=torch.float32)
    meta = {"source": "shell grid + training-image lamp observations only "
                       "(no env.exr, no previous Bm, no old indices/coefficients)",
            "grid": "fib_sphere(4608) x 1.5, base scale %.6f" % base_scale,
            "n_selected": int(len(sel)), "min_hits": MIN_HITS,
            "selection": "projected into every training view; hit if the pixel is an "
                         "observed bright background lamp pixel (>20)",
            "hit_histogram": {str(k): int((hit == k).sum()) for k in sorted(set(hit.tolist()))},
            "selected_hit_counts": [int(x) for x in hit[sel]],
            "depths": [float(x) for x in dsel],
            "reprojection": reproj,
            "radius": RADIUS, "n": N, "scale": base_scale}
    geom = {"centers": centers, "scales": scales, "quats": quats,
            "opacities": opac, "sh": sh, "meta": meta}
    torch.save(geom, GEOM)
    h = hashlib.sha256()
    for k in ("centers", "scales", "quats", "opacities"):
        h.update(geom[k].numpy().tobytes())
    meta["geometry_sha256"] = h.hexdigest()
    geom["meta"] = meta
    torch.save(geom, GEOM)
    print("geometry hash", meta["geometry_sha256"][:16], "->", GEOM, flush=True)

    # ---- control: same geometry, GT-map radiance at the Gaussian directions
    env = cv2.imread(os.path.join(DATA, "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    L = sample_env(env, dirs)
    sh_gt = torch.tensor((L - 0.5) / SH_C0 / 0.95, dtype=torch.float32).unsqueeze(1)
    gt = {"centers": centers.clone(), "scales": scales.clone(), "quats": quats.clone(),
          "opacities": opac.clone(), "sh": sh_gt, "meta": dict(meta)}
    gt["meta"].update({"radiance": "GT env.exr sampled at the Gaussian directions",
                       "control_only": True})
    torch.save(gt, GEOM_GT)
    print("wrote", GEOM_GT, flush=True)

    rep = dict(meta)
    rep["timing_s"] = {"images": time.time() - tl, "projection": time.time() - tp,
                       "total": time.time() - t0}
    rep["n_grid"] = N
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("n_selected", "hit_histogram", "reprojection",
                                          "geometry_sha256", "timing_s")}, indent=1))


if __name__ == "__main__":
    main()
