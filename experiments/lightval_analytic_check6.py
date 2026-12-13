"""§4.31 check 2f: map eval over the hemisphere on a real si."""
import os, math, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    N = np.array([math.sqrt(3) / 2, 0.0, 0.5])
    P = 0.5 * N
    cam = np.array([0.0, 0.0, 3.0])
    raydir = (P - cam) / np.linalg.norm(P - cam)
    shape = mi.load_dict({"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                          "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}}})
    ray = mi.Ray3f(mi.Point3f(*[float(c) for c in cam]), mi.Vector3f(*[float(c) for c in raydir]))
    si = shape.ray_intersect(ray)
    si.wi = mi.Vector3f(*[float(c) for c in -raydir])
    bs = shape.bsdf()
    ctx = mi.BSDFContext()
    print("wi local", np.asarray(si.to_local(si.wi)).ravel())
    locs = []
    names = []
    for az in (0, 90, 180, 270):
        for el in (10, 30, 60, 80):
            a = math.radians(az); e = math.radians(el)
            locs.append([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
            names.append(f"az{az}_el{el}")
    locs = np.array(locs)
    world = np.array([np.asarray(si.to_world(mi.Vector3f(*[float(c) for c in l]))).ravel() for l in locs])
    f = np.asarray(bs.eval(ctx, si, mi.Vector3f(world[:, 0], world[:, 1], world[:, 2])))
    print("shape", f.shape)
    tab = {names[i]: f[i].tolist() for i in range(len(names))}
    # also eval through the scene's own integrator-visible BSDF vs standalone
    bs2 = mi.load_dict({"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}})
    f2 = np.asarray(bs2.eval(ctx, si, mi.Vector3f(world[:, 0], world[:, 1], world[:, 2])))
    tab2 = {names[i]: f2[i].tolist() for i in range(len(names))}
    print(json.dumps({"scene_bsdf": tab, "standalone_bsdf": tab2}, indent=1))


if __name__ == "__main__":
    main()
