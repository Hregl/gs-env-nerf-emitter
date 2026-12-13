"""§4.31: native Mitsuba sphere renders from the archived incident maps (centre first)."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS_ALL = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]),
           "posR": CENTER + np.array([0.5, 0, 0]), "posN": np.array([0.35, -0.35, 1.2])}
from lightval_floor_value import exr, lum, patch_of


def write_exr(path, img):
    cv2.imwrite(path, np.ascontiguousarray(img[..., ::-1].astype(np.float32)))


def sphere_scene(ep, width=256, spp=256, bsdf=None):
    import mitsuba as mi
    return mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 2},
        "sensor": {"type": "perspective", "fov": 45.0,
                   "to_world": mi.ScalarTransform4f.look_at(origin=[0, 0, 3], target=[0, 0, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": width, "height": width,
                            "pixel_format": "rgb", "rfilter": {"type": "box"}},
                   "sampler": {"type": "independent", "sample_count": spp}},
        "env": {"type": "envmap", "filename": ep, "scale": 1.0},
        "sphere": {"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                   "bsdf": bsdf or {"type": "principled",
                                    "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                                    "roughness": 0.3}},
    })


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    from lightval_scene import scene_dict
    want = sys.argv[1:] or ["pos0"]
    POS = {k: POS_ALL[k] for k in want}
    ndir = os.path.join(OUT, "native")
    os.makedirs(ndir, exist_ok=True)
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
    sc_room = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(CENTER.tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    gsP = torch.load(os.path.join(OUT, "gs_light_P.pt"), map_location="cpu", weights_only=False)
    gsQ = torch.load(os.path.join(OUT, "gs_light_Q.pt"), map_location="cpu", weights_only=False)
    gss = {}
    for arm, ck in (("P", gsP), ("Q", gsQ)):
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        gss[arm] = (gs, ix, qc)

    def query(arm, p):
        gs, ix, qc = gss[arm]
        o = torch.tensor(np.repeat((p - CENTER)[None, :], len(dm), 0)).double().cuda()
        return query_indexed(gs, o, torch.tensor(dm).double().cuda(), ix, cfg=qc).cpu().numpy().reshape(Hm, Wm, 3)

    # ---- envmap orientation calibration: spot at a known world direction
    v2 = np.array([0., 0., 1.]); n2 = np.array([math.sqrt(3) / 2, 0., 0.5])
    mir = 2 * (n2 @ v2) * n2 - v2
    spotflat = np.zeros((len(dm), 3), np.float32)
    spotflat[(dm @ mir) > math.cos(math.radians(6))] = 20.0
    spotmap = spotflat.reshape(Hm, Wm, 3)
    calib = {"intended": mir.tolist()}
    for tag, mm in (("raw", spotmap), ("roll", np.roll(spotmap, Wm // 2, axis=1))):
        ep = os.path.join(ndir, f"calib_{tag}.exr")
        write_exr(ep, mm)
        sc = sphere_scene(ep)
        img = np.asarray(mi.render(sc, spp=256)[..., :3])
        py, px = np.unravel_index(np.argmax(lum(img)), img.shape[:2])
        sensor = sc.sensors()[0]
        r, _ = sensor.sample_ray(0., 0., mi.Point2f(((px + .5) / 256, (py + .5) / 256)),
                                 mi.Point2f(.5, .5))
        shp = sc.shapes()[0]
        si = shp.ray_intersect(mi.Ray3f(r.o, r.d))
        n = np.asarray(si.n).astype(np.float64).ravel()
        p = np.asarray(si.p).astype(np.float64).ravel()
        vv = -np.asarray(r.d, np.float64).ravel(); vv /= np.linalg.norm(vv)
        mo = 2 * (n @ vv) * n - vv
        ang = math.degrees(math.acos(np.clip(mo @ mir / np.linalg.norm(mo), -1, 1)))
        calib[tag] = {"pixel": [int(px), int(py)], "normal": n.tolist(),
                      "observed_mirror": mo.tolist(), "angle_err_deg": ang,
                      "max_lum": float(lum(img).max())}
        print("calib", tag, calib[tag], flush=True)
    use_roll = calib["roll"]["angle_err_deg"] <= calib["raw"]["angle_err_deg"]
    calib["used"] = "roll" if use_roll else "raw"
    print("using", calib["used"], flush=True)

    rep = {"calib": calib, "positions": {}}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        maps = {"GT": gt, "P": query("P", p), "Q": query("Q", p)}
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        pid = patch_of(ph)
        for tag, m in (("floorGT", (pid == 16) | (pid == 18)), ("ceilGT", (pid == 20) | (pid == 22))):
            h = maps["P"].copy().reshape(-1, 3)
            h[m] = gt.reshape(-1, 3)[m]
            maps[tag] = h.reshape(Hm, Wm, 3)
        rendered = {}
        for k, mp in maps.items():
            mp_w = np.roll(mp, Wm // 2, axis=1) if use_roll else mp
            ep = os.path.join(ndir, f"{name}_{k}.exr")
            write_exr(ep, mp_w)
            sc = sphere_scene(ep)
            rendered[k] = (np.asarray(mi.render(sc, spp=256, seed=0)[..., :3]),
                           np.asarray(mi.render(sc, spp=256, seed=1)[..., :3]))
        fx = 128 / math.tan(math.radians(22.5))
        rr = fx * 0.5 / math.sqrt(3 ** 2 - 0.5 ** 2)
        Y, X = np.mgrid[0:256, 0:256]
        mdisk = ((X - 128) ** 2 + (Y - 128) ** 2) <= rr ** 2
        yg = lum(rendered["GT"][0])
        hi = mdisk & (yg >= np.quantile(yg[mdisk], 0.8))
        ent = {"mask_px": int(mdisk.sum()),
               "seed_noise_gt": float(np.abs(rendered["GT"][0] - rendered["GT"][1])[mdisk].mean()),
               "gt_mean": float(yg[mdisk].mean()), "gt_hi_mean": float(yg[hi].mean())}
        for k in ("P", "Q", "floorGT", "ceilGT"):
            a = rendered[k][0]
            ent[k] = {"whole_mae": float(np.abs(lum(a) - yg)[mdisk].mean()),
                      "hi_mae": float(np.abs(lum(a) - yg)[hi].mean()),
                      "whole_ratio": float(lum(a)[mdisk].sum() / max(yg[mdisk].sum(), 1e-12)),
                      "hi_ratio": float(lum(a)[hi].sum() / max(yg[hi].sum(), 1e-12)),
                      "seed_noise": float(np.abs(lum(rendered[k][0]) - lum(rendered[k][1]))[mdisk].mean())}
        rep["positions"][name] = ent
        print(name, json.dumps(ent, indent=1), flush=True)
    # diffuse normalization check: albedo 0.5 under uniform radiance 0.5 -> 0.25
    uni = os.path.join(ndir, "uniform.exr")
    write_exr(uni, np.full((Hm, Wm, 3), 0.5, np.float32))
    sc = sphere_scene(uni, width=128, spp=256,
                      bsdf={"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}})
    a = np.asarray(mi.render(sc, spp=512)[..., :3])
    rep["diffuse_uniform"] = {"center_pixel": a[64, 64].tolist(), "expected": 0.25}
    print("diffuse check", rep["diffuse_uniform"], flush=True)
    tag = "_".join(want)
    json.dump(rep, open(os.path.join(OUT, f"native_sphere_{tag}.json"), "w"), indent=2)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
