"""§4.29: ceiling value/coverage and the lower-hemisphere check."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
from lightval_floor_value import exr, lum, patch_of  # reuse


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

    ck = torch.load(os.path.join(OUT, "gs_light_P.pt"), map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    Wm, Hm = 256, 128
    sens = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
                         "film": {"type": "hdrfilm", "width": Wm, "height": Hm,
                                  "pixel_format": "rgb", "rfilter": {"type": "box"}},
                         "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    pos = mi.Point2f(((xx.ravel() + 0.5) / Wm).astype(np.float32),
                     ((yy.ravel() + 0.5) / Hm).astype(np.float32))
    rm, _ = sens.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
    dm = np.asarray(rm.d).reshape(-1, 3).astype(np.float64)
    wom = np.sin(np.pi * ((yy.ravel() + 0.5) / Hm)).astype(np.float64) * (4 * np.pi / (Wm * Hm))
    vv = np.array([0.5, 0.3, 0.81])
    vv /= np.linalg.norm(vv)
    up = np.array([0, 0, 1.])
    r = np.cross(vv, up)
    r /= np.linalg.norm(r)
    u2 = np.cross(vv, r)
    nrm = []
    for a in np.linspace(-1, 1, 24):
        for b in np.linspace(-1, 1, 24):
            if a * a + b * b > 1:
                continue
            n = np.array([a, b, math.sqrt(max(1 - a * a - b * b, 0))])
            nw = n[0] * r + n[1] * u2 + n[2] * vv
            if nw @ vv > 0.05:
                nrm.append(nw)
    nrm = np.array(nrm)
    bsdf = mi.load_dict({"type": "principled",
                         "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                         "roughness": 0.3})
    ctx = mi.BSDFContext()
    sc_room = mi.load_dict(scene_dict(look_at(POS["pos0"], CENTER), spherical={
        "type": "spherical", "to_world": mi.ScalarTransform4f.translate(POS["pos0"].tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))

    def sphere(mp):
        img = np.zeros((len(nrm), 3))
        for i, n in enumerate(nrm):
            si = mi.SurfaceInteraction3f()
            si.p = mi.Point3f(0, 0, 0)
            si.n = mi.Vector3f(*[float(c) for c in n])
            si.sh_frame = mi.Frame3f(si.n)
            si.wi = mi.Vector3f(*[float(c) for c in vv])
            for st in range(0, len(dm), 8192):
                en = min(st + 8192, len(dm))
                f = np.asarray(bsdf.eval(ctx, si,
                                         mi.Vector3f(*[dm[st:en, c] for c in range(3)]))).reshape(-1, 3)
                img[i] += (f * mp.reshape(-1, 3)[st:en] * wom[st:en, None]).sum(0)
        return img

    rep = {"positions": {}}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        o = torch.tensor(np.repeat((p - CENTER)[None, :], len(dm), 0)).double().cuda()
        P = query_indexed(gs, o, torch.tensor(dm).double().cuda(), ix, cfg=qc).cpu().numpy().reshape(Hm, Wm, 3)
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        ceil = (pid == 20) | (pid == 22)
        floor = (pid == 16) | (pid == 18)
        hc = P.copy().reshape(-1, 3)
        hc[ceil] = gt.reshape(-1, 3)[ceil]
        hc = hc.reshape(Hm, Wm, 3)
        hf = P.copy().reshape(-1, 3)
        hf[floor] = gt.reshape(-1, 3)[floor]
        hf = hf.reshape(Hm, Wm, 3)
        SP, SG, SC, SF = sphere(P), sphere(gt), sphere(hc), sphere(hf)
        yg = lum(SG)
        hi = yg >= np.quantile(yg, 0.8)
        rep["positions"][name] = {
            "resid_full": float(np.abs(SP - SG).mean()),
            "resid_ceil_gt": float(np.abs(SC - SG).mean()),
            "ceil_reduction": float(1 - np.abs(SC - SG).mean() / np.abs(SP - SG).mean()),
            "resid_full_hi": float(np.abs(SP - SG)[hi].mean()),
            "resid_ceil_gt_hi": float(np.abs(SC - SG)[hi].mean()),
            "floor_max_abs_pixel_change": float(np.abs(SF - SP).max()),
            "floor_mean_abs_pixel_change": float(np.abs(SF - SP).mean()),
            "ceil_dirs": int(ceil.sum()), "floor_dirs": int(floor.sum())}
        print(name, rep["positions"][name], flush=True)
    # synthetic bright spot below the horizon: v=(0,0,1), n=(sqrt3/2,0,1/2)
    v2 = np.array([0., 0., 1.])
    n2 = np.array([math.sqrt(3) / 2, 0., 0.5])
    mir = 2 * (n2 @ v2) * n2 - v2  # expected mirror direction (sqrt3/2,0,-1/2)
    spot = (dm @ mir) > math.cos(math.radians(3))
    map2 = np.zeros_like(dm)
    map2[spot] = 1.0
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(0, 0, 0)
    si.n = mi.Vector3f(*[float(c) for c in n2])
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(*[float(c) for c in v2])
    f = np.asarray(bsdf.eval(ctx, si, mi.Vector3f(*[dm[:, c] for c in range(3)]))).reshape(-1, 3).mean(-1)
    I = float((f[:, None] * map2 * wom[:, None]).sum())
    rep["below_horizon_spot"] = {"mirror_dir": mir.tolist(), "n_spot_dirs": int(spot.sum()),
                                 "sphere_integral": I}
    print("spot", rep["below_horizon_spot"], flush=True)
    # coverage: full-ish resolution scan of the 180 training frames (stride 4)
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    tot = 0; views = 0; per = []; pos_ceiling = []
    for j in range(180):
        sc = mi.load_dict(scene_dict(look_at(cams[j], CENTER)))
        sensor = sc.sensors()[0]
        yy2, xx2 = np.mgrid[0:512:4, 0:512:4]
        yy2 = yy2.ravel()
        xx2 = xx2.ravel()
        pp = mi.Point2f(((xx2 + .5) / 512).astype(np.float32), ((yy2 + .5) / 512).astype(np.float32))
        rays, _ = sensor.sample_ray(0., 0., pp, mi.Point2f(0.5, 0.5))
        sih = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
        ph2 = np.asarray(sih.p).reshape(-1, 3)
        vis2 = np.asarray(sih.is_valid())
        pid2 = patch_of(ph2)
        m = vis2 & ((pid2 == 20) | (pid2 == 22))
        n = int(m.sum())
        if n:
            views += 1
            per.append(n)
            pos_ceiling.append(ph2[m][:, :2].mean(0))
        tot += n
    rep["ceiling_coverage"] = {"sampled_pixels_stride4": tot, "views_with_ceiling": views,
                               "max_pixels_one_view": max(per) if per else 0,
                               "mean_pixels_when_seen": float(np.mean(per)) if per else 0}
    print(rep["ceiling_coverage"], flush=True)
    json.dump(rep, open(os.path.join(OUT, "ceiling_check.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
