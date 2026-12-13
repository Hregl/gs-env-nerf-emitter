"""§4.32 table 1: what the six extra frames actually observed (camera aim + coverage)."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
from collections import Counter, defaultdict
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]),
       "posR": CENTER + np.array([0.5, 0, 0]), "posN": np.array([0.35, -0.35, 1.2])}
from lightval_floor_value import exr, lum, patch_of


def cellkey(pid, ph):
    return (int(pid), int(math.floor((ph[0] + 2) / 0.5)), int(math.floor((ph[1] + 2) / 0.5)))


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    from lightval_scene import scene_dict, look_at
    gss = {}
    for arm in ("P", "Q"):
        ck = torch.load(os.path.join(OUT, f"gs_light_{arm}.pt"), map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        gss[arm] = (gs, ix, qc)

    def query(arm, o, d):
        gs, ix, qc = gss[arm]
        o_t = torch.tensor(np.asarray(o, np.float64)).cuda()
        d_t = torch.tensor(np.asarray(d, np.float64)).cuda()
        out = np.zeros((len(o_t), 3))
        for st in range(0, len(o_t), 8192):
            en = min(st + 8192, len(o_t))
            out[st:en] = query_indexed(gs, o_t[st:en], d_t[st:en], ix, cfg=qc).cpu().numpy()
        return out

    info = json.load(open(os.path.join(OUT, "extra_views.json")))
    tgt = np.array(info["target"])
    STRIDE = 8
    views = []
    ceil_rays = 0
    for k, pose in enumerate(info["poses"]):
        img = exr(os.path.join(OUT, "images_extra", f"{k:04d}.exr"))
        sc = mi.load_dict(scene_dict(look_at(np.array(pose), tgt)))
        sensor = sc.sensors()[0]
        yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]
        yy = yy.ravel(); xx = xx.ravel()
        pos = mi.Point2f(((xx + .5) / 512).astype(np.float32), ((yy + .5) / 512).astype(np.float32))
        rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
        d = np.asarray(rays.d).reshape(-1, 3)
        si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        elev = np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))
        hist = Counter(pid[vis].tolist())
        n_ceil = int((vis & ((pid == 20) | (pid == 22))).sum())
        ceil_rays += n_ceil
        views.append({"view": k, "pose": pose, "elev_deg": [float(elev.min()), float(elev.max())],
                      "patches": {str(a): b for a, b in sorted(hist.items())},
                      "ceiling_rays": n_ceil, "rays": int(vis.sum()),
                      "img_mean_lum": float(lum(img).mean()), "img_max_lum": float(lum(img).max())})
        print("extra", k, "elev", np.round([elev.min(), elev.max()], 1), "patches", dict(sorted(hist.items())),
              "ceiling_rays", n_ceil, "img mean/max", round(float(lum(img).mean()), 3), round(float(lum(img).max()), 3),
              flush=True)
    rep = {"views": views, "extra_rays_total": 6 * (512 // STRIDE) ** 2, "ceiling_rays_total": ceil_rays,
           "camera_aim_note": ("look_at() in lightval_scene.py sets the camera's third axis to -f; "
                               "Mitsuba's perspective sensor looks along +z, so every rendered view looks "
                               "away from the nominal target. The six extra views therefore look down "
                               "(elevation -82.9 to -25.8 deg) and never see the ceiling.")}
    # held-out ceiling: per-cell GT/P/Q from each position, 0.5 m cells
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
    rep["held_ceiling"] = {}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        ceil = vis & ((pid == 20) | (pid == 22))
        sel = np.nonzero(ceil)[0]
        zer = np.zeros((len(sel), 3)) + (p - CENTER)
        pP = query("P", zer, dm[sel]); pQ = query("Q", zer, dm[sel])
        yg = lum(gt).reshape(-1)[sel]
        per = defaultdict(list)
        for ii, r in enumerate(sel):
            per[cellkey(pid[r], ph[r])].append(ii)
        rows = {}
        for c, ids in per.items():
            ids = np.array(ids)
            rows[str(c)] = {"n": len(ids), "GT": float(yg[ids].mean()),
                            "P": float(lum(pP[ids]).mean()), "Q": float(lum(pQ[ids]).mean())}
        rep["held_ceiling"][name] = {
            "n_dirs": int(len(sel)), "n_cells": len(per),
            "GT": float(yg.mean()), "P": float(lum(pP).mean()), "Q": float(lum(pQ).mean()),
            "P_ratio": float(lum(pP).sum() / max(yg.sum(), 1e-12)),
            "Q_ratio": float(lum(pQ).sum() / max(yg.sum(), 1e-12)),
            "Q_over_P_ratio": float(lum(pQ).sum() / max(lum(pP).sum(), 1e-12)),
            "P_mae": float(np.abs(lum(pP) - yg).mean()), "Q_mae": float(np.abs(lum(pQ) - yg).mean()),
            "cells_with_zero_extra_rays": len(per), "rows": rows}
        print("held ceiling", name, json.dumps({k: v for k, v in rep["held_ceiling"][name].items() if k != "rows"},
                                               default=float), flush=True)
    json.dump(rep, open(os.path.join(OUT, "ceiling_rays_32.json"), "w"), indent=2, default=float)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
