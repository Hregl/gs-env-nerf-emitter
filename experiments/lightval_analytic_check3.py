"""§4.31 check 2c: scalar vs vector eval on the same si."""
import os, math, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    V = np.array([0.0, 0.0, 1.0])
    N = np.array([math.sqrt(3) / 2, 0.0, 0.5])
    MIR = 2 * (N @ V) * N - V
    ctx = mi.BSDFContext()
    bs = mi.load_dict({"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}})
    print("bsdf class", type(bs))
    out = {}
    # hand si, exactly as in the original analytic script
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(0, 0, 0)
    si.n = mi.Vector3f(*[float(c) for c in N])
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(*[float(c) for c in V])
    print("local_V", np.asarray(si.to_local(mi.Vector3f(*[float(c) for c in V]))).ravel())
    print("local_MIR", np.asarray(si.to_local(mi.Vector3f(*[float(c) for c in MIR]))).ravel())
    f1 = np.asarray(bs.eval(ctx, si, mi.Vector3f(*[float(c) for c in MIR]))).ravel()
    out["scalar"] = f1.tolist()
    dirs = np.stack([MIR, V, N], 0).astype(np.float32)
    f2 = np.asarray(bs.eval(ctx, si, mi.Vector3f(dirs[:, 0], dirs[:, 1], dirs[:, 2])))
    out["vector3"] = np.asarray(f2).tolist()
    f3 = np.asarray(bs.eval(ctx, si, mi.Vector3f(mi.Float([float(dirs[0, 0])]),
                                                 mi.Float([float(dirs[0, 1])]),
                                                 mi.Float([float(dirs[0, 2])]))))
    out["array1"] = np.asarray(f3).tolist()
    # eval via the sphere's own bsdf
    shape = mi.load_dict({"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                          "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}}})
    bs2 = shape.bsdf()
    f4 = np.asarray(bs2.eval(ctx, si, mi.Vector3f(mi.Float([float(dirs[0, 0])]),
                                                  mi.Float([float(dirs[0, 1])]),
                                                  mi.Float([float(dirs[0, 2])]))))
    out["scene_bsdf_array1"] = np.asarray(f4).tolist()
    f5 = np.asarray(bs2.eval(ctx, si, mi.Vector3f(*[float(c) for c in MIR]))).ravel()
    out["scene_bsdf_scalar"] = f5.tolist()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
