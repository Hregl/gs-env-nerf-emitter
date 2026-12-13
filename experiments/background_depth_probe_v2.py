"""§3.1 depth probe, v2: do the background windows sit at the map directions?

Reference directions are taken from the dataset's env.exr itself (bright window
blobs -> equirect uv -> direction).  Every training frame's background blobs are
converted to the canonical camera-frame direction; if the background is an
environment at infinity, each detection must coincide with a map window
direction.  A finite depth d would displace the direction by ~baseline/d (the
camera baseline is ~0.69 scene units, so d=1.5 gives ~25 deg).  The measured
distance to the nearest map window therefore decides the question directly.
"""
import glob
import json
import os

import cv2
import numpy as np
import torch
import yaml

DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
OUT = r"D:/projPaperNew/results/background_depth"


def uv_to_dir(u, v):
    phi = 2 * np.pi * u
    th = np.pi * v
    return np.array([np.sin(th) * np.sin(phi), np.cos(th), -np.sin(th) * np.cos(phi)])


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    os.makedirs(OUT, exist_ok=True)

    env = cv2.imread(DATA + "/env.exr", cv2.IMREAD_UNCHANGED)
    env = env[:, :, ::-1].astype(np.float64)
    lum = env.mean(-1)
    eb = (lum > 20).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(eb, 8)
    wins = sorted([(int(st[i, 4]), cen[i][0], cen[i][1]) for i in range(1, n)
                   if st[i, 4] >= 50], reverse=True)[:2]
    H, W = lum.shape
    map_dirs = []
    for area, u, v in wins:
        # pixel center -> uv (image rows top-down as the authors' lookup)
        uu = (u + 0.5) / W
        vv = (v + 0.5) / H
        d = uv_to_dir(uu, vv)
        map_dirs.append({"area": area, "u": float(uu), "v": float(vv),
                         "az_deg": float(360 * uu), "el_deg": float(90 - 180 * vv),
                         "dir": d.tolist()})
    map_dirs = map_dirs[:2]
    print("map windows:", json.dumps([{k: (round(v, 3) if isinstance(v, float) else v)
                                       for k, v in m.items() if k != 'dir'} for m in map_dirs]))

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    cams = dm.mi_train_dataset.cameras
    files = sorted(glob.glob(DATA + "/images/*.exr"))
    Md = np.array([m["dir"] for m in map_dirs])

    rows = []
    for j in range(len(cams)):
        idx = int(dm.cached_train[j]["image_idx"])
        im = cv2.imread(files[idx], cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        im = im[:, :, ::-1].astype(np.float64)
        m = cv2.imread(f"{DATA}/masks/{idx:04d}.png", cv2.IMREAD_UNCHANGED)[..., 0] > 128
        lum_i = im.mean(-1)
        b = ((lum_i > 10) & (~m)).astype(np.uint8)
        n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(b, 8)
        blobs = sorted([(int(st2[i, 4]), cen2[i][0], cen2[i][1]) for i in range(1, n2)
                        if st2[i, 4] >= 20], reverse=True)[:2]
        if not blobs:
            continue
        rb = cams.generate_rays(torch.tensor([j]))
        dirs = np.asarray(rb.directions).reshape(512, 512, 3).astype(np.float64)
        for area, u, v in blobs:
            uu = int(np.clip(u, 0, 511)); vv = int(np.clip(v, 0, 511))
            d = dirs[vv, uu]; d /= max(np.linalg.norm(d), 1e-12)
            dots = np.clip(Md @ d, -1, 1)
            best = int(np.argmax(dots))
            ang = float(np.degrees(np.arccos(dots[best])))
            rows.append({"frame": idx, "area": area, "map": best, "dist_deg": ang})

    dist = np.array([r["dist_deg"] for r in rows])
    per_map = {k: np.array([r["dist_deg"] for r in rows if r["map"] == k]) for k in (0, 1)}
    print(f"image blobs: {len(rows)} over {len({r['frame'] for r in rows})} frames")
    for k, v in per_map.items():
        if len(v):
            print(f"  map window {k}: n={len(v)} dist to map direction "
                  f"median {np.median(v):.3f} deg, p90 {np.percentile(v,90):.3f}, max {v.max():.3f}")
    baseline = 0.687  # median camera separation measured by v1
    res = {"map_windows": [{k: v for k, v in m.items()} for m in map_dirs],
           "n_blobs": len(rows), "n_frames": len({r['frame'] for r in rows}),
           "dist_deg": {"median": float(np.median(dist)), "p90": float(np.percentile(dist, 90)),
                        "max": float(dist.max())},
           "per_map": {str(k): {"n": int(len(v)),
                                "median_deg": float(np.median(v)) if len(v) else None,
                                "p90_deg": float(np.percentile(v, 90)) if len(v) else None,
                                "max_deg": float(v.max()) if len(v) else None}
                       for k, v in per_map.items()},
           "camera_baseline_median": baseline,
           "parallax_if_depth_1p5_deg": float(np.degrees(np.arctan(baseline / 1.5))),
           "implied_depth_lower_bound": float(baseline / np.tan(np.radians(max(np.median(dist), 1e-3)))),
           "localisable_gaussians": 0}
    # finite-depth support requires distances much larger than centroid noise;
    # a match within a degree of the map direction means depth >> baseline
    res["finite_depth_supported"] = bool(np.median(dist) > 2.0)
    print("median distance to map direction", round(res["dist_deg"]["median"], 3), "deg;",
          "parallax expected at depth 1.5:", round(res["parallax_if_depth_1p5_deg"], 2), "deg;",
          "implied depth lower bound", round(res["implied_depth_lower_bound"], 1),
          "; finite depth supported:", res["finite_depth_supported"])
    json.dump(res, open(os.path.join(OUT, "depth_probe_v2.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "depth_probe_v2.json"))


if __name__ == "__main__":
    main()
