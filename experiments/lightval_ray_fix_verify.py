"""§4.24: verify the corrected training rays (sensor.sample_ray) against the rendered lamp mask."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2
OUT = r"D:/projPaperNew/results/lightval"; CENTER = np.array([0., 0., 1.2])
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3
def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED); return im[..., :3][..., ::-1].astype(np.float32)
def main():
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from lightval_scene import scene_dict, look_at
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    rep = {}
    for j in (9, 2, 25, 70):
        sc = mi.load_dict(scene_dict(look_at(cams[j], CENTER)))
        sensor = sc.sensors()[0]
        img = exr(os.path.join(OUT, "images", f"{j:04d}.exr")); lum = img.mean(-1)
        bright = lum > 5.0
        # sample a stride grid through the sensor itself
        yy, xx = np.mgrid[0:512:8, 0:512:8]; yy = yy.ravel(); xx = xx.ravel()
        pos = mi.Point2f(((xx + .5) / 512).astype(np.float32), ((yy + .5) / 512).astype(np.float32))
        rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
        rr = mi.Ray3f(rays.o, rays.d)
        si = sc.ray_intersect(rr)
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        onlamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY) & (np.abs(ph[:, 2] - CZ) <= HZ)
        pred = onlamp
        gt = bright[yy, xx]
        inter = int((pred & gt).sum()); uni = int((pred | gt).sum())
        rep[str(j)] = {"n_bright_sampled": int(gt.sum()), "n_lamp_ray": int(pred.sum()),
                       "n_intersection": inter, "iou": float(inter / max(uni, 1)),
                       "bright_median": float(np.median(lum[yy[gt], xx[gt]])) if gt.any() else None,
                       "lamp_ray_median": float(np.median(lum[yy[pred], xx[pred]])) if pred.any() else None}
        print(j, rep[str(j)], flush=True)
    json.dump(rep, open(os.path.join(OUT, "ray_fix_verify.json"), "w"), indent=2)
if __name__ == "__main__":
    main()
