"""§4.33: correct the six supplementary views' framing; acceptance before any refit.

The shared lightval_scene.look_at is intentionally left untouched: the 180
training images and the previous downward six were rendered with it, so
changing it would silently re-pair old images with new poses.  The six new
views use Mitsuba's own look_at, are written to a new directory, and are
validated from the actual sensor rays before and after rendering.
"""
import os, json, math, sys, hashlib
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]),
       "posR": CENTER + np.array([0.5, 0, 0]), "posN": np.array([0.35, -0.35, 1.2])}
from lightval_floor_value import exr, lum, patch_of


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cellkey(pid, ph):
    return f"{int(pid)}:{int(math.floor((ph[0] + 2) / 0.5))}:{int(math.floor((ph[1] + 2) / 0.5))}"


def sample(sensor, stride):
    yy, xx = np.mgrid[0:512:stride, 0:512:stride]
    yy = yy.ravel(); xx = xx.ravel()
    pos = mi.Point2f(((xx + .5) / 512).astype(np.float32), ((yy + .5) / 512).astype(np.float32))
    rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
    return yy, xx, rays


import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/experiments")
import sensors.spherical_sensor  # noqa
from lightval_scene import scene_dict, look_at


def main():
    hashes = {}
    for rel in ("cameras.json", "extra_views.json", "gs_light_P.pt", "gs_light_Q.pt"):
        hashes[rel] = sha256(os.path.join(OUT, rel))
    for sub, n in (("images", 180), ("images_extra", 6)):
        for k in range(n):
            rel = f"{sub}/{k:04d}.exr"
            hashes[rel] = sha256(os.path.join(OUT, rel))
    for rel in (r"D:/projPaperNew/experiments/lightval_scene.py",
                r"D:/projPaperNew/experiments/lightval_fit_ceiling.py"):
        hashes[rel] = sha256(rel)
    comb = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    rep = {"freeze": {"combined_sha256": comb, "files": hashes}}

    def check_old_view(k, pose, tgt):
        img = exr(os.path.join(OUT, "images_extra", f"{k:04d}.exr"))
        sc = mi.load_dict(scene_dict(look_at(np.array(pose), tgt)))
        sensor = sc.sensors()[0]
        yy, xx, rays = sample(sensor, 8)
        si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        elev = np.degrees(np.arcsin(np.clip(np.asarray(rays.d).reshape(-1, 3)[:, 2], -1, 1)))
        return {"elev": [float(elev.min()), float(elev.max())], "ceiling_rays": int((vis & ((pid == 20) | (pid == 22))).sum()),
                "patches": {int(a): int(b) for a, b in zip(*np.unique(pid[vis], return_counts=True))},
                "img_mean": float(lum(img).mean()), "img_max": float(lum(img).max())}

    # ---- 1. reproduce the old downward six and the original 180 ray set
    info = json.load(open(os.path.join(OUT, "extra_views.json")))
    tgt = np.array(info["target"])
    old = json.load(open(os.path.join(OUT, "ceiling_rays_32.json")))
    rep["old_repro"] = {}
    for k, pose in enumerate(info["poses"]):
        got = check_old_view(k, pose, tgt)
        want = old["views"][k]
        ok = (got["ceiling_rays"] == want["ceiling_rays"] and {str(a): b for a, b in got["patches"].items()} == want["patches"]
              and abs(got["img_mean"] - want["img_mean_lum"]) < 1e-6)
        rep["old_repro"][f"extra{k}"] = {"got": got, "reproduced": bool(ok)}
        print("old extra", k, "reproduced", ok, got, flush=True)
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    orig8 = {"rays": 0, "ceiling_rays": 0, "cells": {}}
    orig4 = {"sampled": 0, "ceiling_hits": 0, "views_with": 0, "max_one_view": 0}
    for j in range(180):
        sc = mi.load_dict(scene_dict(look_at(cams[j], CENTER)))
        sensor = sc.sensors()[0]
        for stride, acc in ((8, orig8), (4, orig4)):
            yy, xx, rays = sample(sensor, stride)
            si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
            ph = np.asarray(si.p).reshape(-1, 3)
            vis = np.asarray(si.is_valid())
            pid = patch_of(ph)
            m = vis & ((pid == 20) | (pid == 22))
            n = int(m.sum())
            if stride == 8:
                acc["rays"] += len(ph); acc["ceiling_rays"] += n
                for r in np.nonzero(m)[0]:
                    c = cellkey(pid[r], ph[r]); acc["cells"][str(c)] = acc["cells"].get(str(c), 0) + 1
            else:
                acc["sampled"] += len(ph); acc["ceiling_hits"] += n
                if n:
                    acc["views_with"] += 1
                    acc["max_one_view"] = max(acc["max_one_view"], n)
        if j % 30 == 0:
            print("orig view", j, flush=True)
    orig8["n_cells"] = len(orig8["cells"])
    rep["original_180"] = {"fit_grid_stride8": {k: v for k, v in orig8.items() if k != "cells"},
                           "cells": orig8["cells"], "scan_stride4": orig4}
    print("original 180: fit grid", {k: v for k, v in orig8.items() if k != "cells"},
          "stride4", orig4, flush=True)

    # ---- 2. new up-looking transform, pre-render direction validation
    updir = os.path.join(OUT, "images_extra_up")
    os.makedirs(updir, exist_ok=True)
    rep["pre_render"] = {}
    new_cells_all = {}
    new_scenes = {}
    for k, pose in enumerate(info["poses"]):
        T = mi.ScalarTransform4f.look_at(origin=[float(c) for c in pose],
                                         target=[float(c) for c in tgt], up=[0., 0., 1.])
        sc = mi.load_dict(scene_dict(T))
        new_scenes[k] = sc
        sensor = sc.sensors()[0]
        r, _ = sensor.sample_ray(0., 0., mi.Point2f(0.5, 0.5), mi.Point2f(0.5, 0.5))
        d = np.asarray(r.d).reshape(-1, 3)[0].astype(np.float64)
        want = (tgt - pose); want /= np.linalg.norm(want)
        ang = math.degrees(math.acos(np.clip(float(d @ want), -1, 1)))
        si = sc.ray_intersect(mi.Ray3f(r.o, r.d))
        centhit = np.asarray(si.p).reshape(-1, 3)[0]
        corners = []
        for u, v in ((0.001, 0.001), (0.999, 0.001), (0.001, 0.999), (0.999, 0.999)):
            rc, _ = sensor.sample_ray(0., 0., mi.Point2f(u, v), mi.Point2f(0.5, 0.5))
            sic = sc.ray_intersect(mi.Ray3f(rc.o, rc.d))
            dc = np.asarray(rc.d).reshape(-1, 3)[0]
            corners.append({"uv": [u, v], "elev_deg": float(np.degrees(math.asin(np.clip(dc[2], -1, 1)))),
                            "hit": np.asarray(sic.p).reshape(-1, 3)[0].tolist()})
        yy, xx, rays = sample(sensor, 8)
        si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        m = vis & ((pid == 20) | (pid == 22))
        cells = {}
        for rr in np.nonzero(m)[0]:
            c = cellkey(pid[rr], ph[rr]); cells[c] = cells.get(c, 0) + 1
        for c, n in cells.items():
            new_cells_all[c] = new_cells_all.get(c, 0) + n
        rep["pre_render"][f"up{k}"] = {"centre_angle_deg": ang, "centre_hit": centhit.tolist(),
                                       "corners": corners, "ceiling_rays_fit": int(m.sum()),
                                       "n20": int((pid[m] == 20).sum()), "n22": int((pid[m] == 22).sum()),
                                       "n_cells": len(cells), "cells": cells}
        print("up", k, "centre angle", round(ang, 6), "fit-grid ceiling rays", int(m.sum()),
              "cells", len(cells), flush=True)
    # ---- 3. render at the original exposure / resolution / spp
    for k, pose in enumerate(info["poses"]):
        img = np.asarray(mi.render(new_scenes[k], spp=64)[..., :3], dtype=np.float32)
        cv2.imwrite(os.path.join(updir, f"{k:04d}.exr"), img[..., ::-1])
        print("rendered up", k, "mean", float(img.mean()), "max", float(img.max()), flush=True)
    # ---- 4. post-render pixel validation on the fitter's exact grid
    rep["post_render"] = {}
    for k, pose in enumerate(info["poses"]):
        sc = new_scenes[k]
        sensor = sc.sensors()[0]
        img = exr(os.path.join(updir, f"{k:04d}.exr"))
        yy, xx, rays = sample(sensor, 8)
        si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        m = vis & ((pid == 20) | (pid == 22))
        ids = np.nonzero(m)[0]
        rgb = img[yy[ids], xx[ids]]
        cells = {}
        for rr in ids:
            c = cellkey(pid[rr], ph[rr]); cells[c] = cells.get(c, 0) + 1
        pix = []
        for ii in ids[:10]:
            row, col = int(yy[ii] // 8), int(xx[ii] // 8)
            pix.append({"y": int(yy[ii]), "x": int(xx[ii]), "ray_id_in_frame": row * 64 + col,
                        "rgb": rgb[list(ids).index(ii)].tolist()})
        ent = {"ceiling_rays_fit": int(len(ids)), "n20": int((pid[ids] == 20).sum()),
               "n22": int((pid[ids] == 22).sum()), "n_cells": len(cells), "cells": cells,
               "rgb_mean": rgb.mean(0).tolist(), "rgb_min": rgb.min(0).tolist(), "rgb_max": rgb.max(0).tolist(),
               "lum_mean": float(lum(rgb).mean()) if len(rgb) else None,
               "pixel_samples": pix}
        rep["post_render"][f"up{k}"] = ent
        # overlay PNG for inspection
        tm = np.clip(img, 0, None); tm = tm / (1 + tm); tm = (tm ** (1 / 2.2) * 255).astype(np.uint8)
        ov = tm.copy()
        for rr in ids:
            y0, x0 = int(yy[rr]), int(xx[rr])
            col = (0, 255, 0) if pid[rr] == 20 else (255, 0, 0)
            ov[max(0, y0 - 2):y0 + 3, max(0, x0 - 2):x0 + 3] = col
        cv2.imwrite(os.path.join(updir, f"overlay_{k}.png"), ov[..., ::-1])
        print("post up", k, json.dumps({kk: vv for kk, vv in ent.items() if kk not in ("cells", "pixel_samples")},
                                       default=float), flush=True)
    # ---- 5. held-out ceiling cells and shared coverage
    Wm, Hm = 256, 128
    sens = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
                         "film": {"type": "hdrfilm", "width": Wm, "height": Hm,
                                  "pixel_format": "rgb", "rfilter": {"type": "box"}},
                         "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    pospix = mi.Point2f(((xx.ravel() + .5) / Wm).astype(np.float32), ((yy.ravel() + .5) / Hm).astype(np.float32))
    rm, _ = sens.sample_ray(0., 0., pospix, mi.Point2f(0.5, 0.5))
    dm = np.asarray(rm.d).reshape(-1, 3).astype(np.float64)
    sc_room = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(CENTER.tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    held = {}
    for name, p in POS.items():
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        ceil = vis & ((pid == 20) | (pid == 22))
        held[name] = set(cellkey(pid[r], ph[r]) for r in np.nonzero(ceil)[0])
    newset = set(new_cells_all)
    rep["coverage"] = {"new_cells_total": len(newset),
                       "new_cells_20": len([c for c in newset if c.startswith("20:")]),
                       "new_cells_22": len([c for c in newset if c.startswith("22:")]),
                       "per_position": {}}
    for name in POS:
        h = held[name]
        sh = newset & h
        rep["coverage"]["per_position"][name] = {
            "held_cells": len(h), "shared": len(sh),
            "shared_20": len([c for c in sh if c.startswith("20:")]),
            "shared_22": len([c for c in sh if c.startswith("22:")]),
            "held_covered_frac": len(sh) / max(len(h), 1)}
    # ---- 6. acceptance
    pre = rep["pre_render"]
    acc = {
        "centre_aim_max_deg": max(v["centre_angle_deg"] for v in pre.values()),
        "all_frames_ceiling_rays": all(v["ceiling_rays_fit"] > 0 for v in pre.values()),
        "combined_cells_20": rep["coverage"]["new_cells_20"],
        "combined_cells_22": rep["coverage"]["new_cells_22"],
        "each_position_both_quadrants": all(
            v["shared_20"] > 0 and v["shared_22"] > 0 for v in rep["coverage"]["per_position"].values())}
    acc["PASS"] = bool(acc["centre_aim_max_deg"] < 0.01 and acc["all_frames_ceiling_rays"]
                       and acc["combined_cells_20"] >= 3 and acc["combined_cells_22"] >= 3
                       and acc["each_position_both_quadrants"])
    rep["acceptance"] = acc
    json.dump(rep, open(os.path.join(OUT, "up_views_33.json"), "w"), indent=2, default=float)
    print("acceptance", json.dumps(acc, indent=1), flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
