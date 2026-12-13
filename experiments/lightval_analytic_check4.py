"""§4.31 check 2d: diffuse eval with canonical +z frame."""
import os, math, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    ctx = mi.BSDFContext()
    bs = mi.load_dict({"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}})
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(0, 0, 0)
    si.n = mi.Vector3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0, 0, 1)
    print("local wi", np.asarray(si.to_local(si.wi)).ravel())
    out = {}
    dirs = []
    names = []
    for th in (0, 30, 45, 60, 80, 90):
        t = math.radians(th)
        dirs.append([math.sin(t), 0, math.cos(t)])
        names.append(f"th{th}")
    dirs = np.array(dirs)
    f = np.asarray(bs.eval(ctx, si, mi.Vector3f(dirs[:, 0], dirs[:, 1], dirs[:, 2])))
    print("vector eval", f.shape)
    for i, nme in enumerate(names):
        out[nme] = f[i].tolist()
    for i in range(len(names)):
        f1 = np.asarray(bs.eval(ctx, si, mi.Vector3f(mi.Float([float(dirs[i, 0])]),
                                                     mi.Float([float(dirs[i, 1])]),
                                                     mi.Float([float(dirs[i, 2])]))))
        out[nme + "_arr1"] = np.asarray(f1).ravel().tolist()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
