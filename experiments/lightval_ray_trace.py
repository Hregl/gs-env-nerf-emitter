"""§4.23: trace a lamp-core ray from the scene hit to the training pixel."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3
STRIDE = 8
def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED); return im[..., :3][..., ::-1].astype(np.float32)
def main():
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from lightval_scene import scene_dict, look_at
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    # step 1: scan all frames at the stride-8 grid
    scan = []
    fx = 256.0 / math.tan(math.radians(55 / 2))
    for j in range(180):
        img = exr(os.path.join(OUT, "images", f"{j:04d}.exr")); lum = img.mean(-1)
        # classify the stride grid with the scene
        sc = mi.load_dict(scene_dict(look_at(cams[j], CENTER)))
        C = cams[j]; f = CENTER - C; f /= np.linalg.norm(f)
        up = np.array([0, 0, 1.]); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(f, r)
        yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]; yy = yy.ravel(); xx = xx.ravel()
        x = (xx + .5 - 256) / fx; y = (yy + .5 - 256) / fx
        d = x[:, None] * r[None, :] + y[:, None] * u[None, :] - f[None, :]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        rr = mi.Ray3f(mi.Point3f(*[np.full(len(d), C[k], np.float32) for k in range(3)]),
                      mi.Vector3f(*[d[:, k].astype(np.float32) for k in range(3)]))
        si = sc.ray_intersect(rr)
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        onlamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY) & (np.abs(ph[:, 2] - CZ) <= HZ)
        core = onlamp
        scan.append({"frame": j, "max": float(lum.max()), "n_gt5": int((lum > 5).sum()),
                     "n_core_sampled": int(core.sum()),
                     "core_median_lum": float(np.median(lum[yy[core], xx[core]])) if core.any() else None})
    json.dump(scan, open(os.path.join(OUT, "ray_trace_scan.json"), "w"), indent=2)
    print("frames with sampled core:", sum(1 for s in scan if s["n_core_sampled"] > 0),
          " max over all frames:", max(s["max"] for s in scan), flush=True)
    for s in scan[:5]: print(s, flush=True)
    # step 2/3: pick a frame with sampled core
    cand = [s for s in scan if s["n_core_sampled"] > 0]
    if not cand:
        print("NO FRAME WITH A VISIBLE LAMP CORE", flush=True)
        return
    s = cand[0]; j = s["frame"]; C = cams[j]
    sc = mi.load_dict(scene_dict(look_at(C, CENTER)))
    f = CENTER - C; f /= np.linalg.norm(f)
    up = np.array([0, 0, 1.]); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(f, r)
    yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]; yy = yy.ravel(); xx = xx.ravel()
    x = (xx + .5 - 256) / fx; y = (yy + .5 - 256) / fx
    d = x[:, None] * r[None, :] + y[:, None] * u[None, :] - f[None, :]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rr = mi.Ray3f(mi.Point3f(*[np.full(len(d), C[k], np.float32) for k in range(3)]),
                  mi.Vector3f(*[d[:, k].astype(np.float32) for k in range(3)]))
    si = sc.ray_intersect(rr)
    ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
    onlamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY) & (np.abs(ph[:, 2] - CZ) <= HZ)
    k = int(np.nonzero(onlamp)[0][0])
    px, py = int(xx[k]), int(yy[k])
    ray = mi.Ray3f(mi.Point3f(*[float(C[c]) for c in range(3)]), mi.Vector3f(*[float(d[k, c]) for c in range(3)]))
    si1 = sc.ray_intersect(ray)
    shape = si1.shape
    em = shape.emitter() if shape is not None else None
    Le = None
    if em is not None:
        try:
            si_e = si1.copy(); Le = np.asarray(em.eval(si_e, False))
        except Exception as exc:
            Le = repr(exc)
    img = exr(os.path.join(OUT, "images", f"{j:04d}.exr"))[py, px]
    img16 = mi.render(sc, spp=64)
    a16 = np.asarray(img16[..., :3])
    # spherical sensor at the same origin, find the pixel with the same direction
    Ws, Hs = 256, 128
    sph = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([float(C[0]), float(C[1]), float(C[2])]),
        "film": {"type": "hdrfilm", "width": Ws, "height": Hs, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 1}})
    yys, xxs = np.mgrid[0:Hs, 0:Ws]
    poss = mi.Point2f(((xxs.ravel() + .5) / Ws).astype(np.float32), ((yys.ravel() + .5) / Hs).astype(np.float32))
    rm, _ = sph.sample_ray(0., 0., poss, mi.Point2f(0.5, 0.5))
    dm = np.asarray(rm.d).reshape(-1, 3)
    ks = int(np.argmax(dm @ d[k]))
    sph_scene = mi.load_dict(scene_dict(look_at(C, CENTER), spherical=sph))
    smap = np.asarray(mi.render(sph_scene, spp=64)[..., :3])
    rep = {"frame": j, "pixel": [px, py], "ray_dir": d[k].tolist(),
           "first_shape": (type(shape).__name__ if shape is not None else None),
           "has_emitter": em is not None, "hit_p": (np.asarray(si1.p).reshape(-1, 3)[0].tolist() if bool(np.asarray(si1.is_valid()).any()) else None),
           "Le": (Le.tolist() if hasattr(Le, "tolist") else Le),
           "render64_pixel": a16[py, px].tolist(), "exr_pixel": img.tolist(),
           "spherical_pixel": [int(xxs.ravel()[ks]), int(yys.ravel()[ks])],
           "spherical_value": smap.reshape(-1, 3)[ks].tolist(),
           "neg_control_occluded": None}
    print(json.dumps(rep, indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "ray_trace.json"), "w"), indent=2)
    print("wrote", OUT)
if __name__ == "__main__":
    main()
