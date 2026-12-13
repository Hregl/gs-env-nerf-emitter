"""§4.31 check 2e: corrected analytic integral on a real sphere si."""
import os, math, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    V = np.array([0.0, 0.0, 1.0])
    N = np.array([math.sqrt(3) / 2, 0.0, 0.5])
    MIR = 2 * (N @ V) * N - V
    P = 0.5 * N
    cam = np.array([0.0, 0.0, 3.0])
    raydir = (P - cam) / np.linalg.norm(P - cam)
    wi = -raydir
    shape = mi.load_dict({"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                          "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}}})
    ray = mi.Ray3f(mi.Point3f(*[float(c) for c in cam]), mi.Vector3f(*[float(c) for c in raydir]))
    si = shape.ray_intersect(ray)
    si.wi = mi.Vector3f(*[float(c) for c in wi])
    bs = shape.bsdf()
    ctx = mi.BSDFContext()
    out = {"n": np.asarray(si.n).ravel().tolist(),
           "local_wi": np.asarray(si.to_local(si.wi)).ravel().tolist(),
           "local_MIR": np.asarray(si.to_local(mi.Vector3f(*[float(c) for c in MIR]))).ravel().tolist()}
    f_mir = np.asarray(bs.eval(ctx, si, mi.Vector3f(*[float(c) for c in MIR]))).ravel()
    out["eval_MIR"] = f_mir.tolist()
    W, H = 256, 128
    yy, xx = np.mgrid[0:H, 0:W]
    phi = 2 * np.pi * (xx + 0.5) / W
    th = np.pi * (yy + 0.5) / H
    d = np.stack([np.sin(phi) * np.sin(th), np.cos(th), -np.cos(phi) * np.sin(th)], -1).reshape(-1, 3)
    w_old = np.sin(th).reshape(-1) * (4 * np.pi) / (W * H)
    w_new = np.sin(th).reshape(-1) * (2 * np.pi * np.pi) / (W * H)
    acc_o = np.zeros(3); acc_n = np.zeros(3)
    for st in range(0, len(d), 8192):
        en = min(st + 8192, len(d))
        f = np.asarray(bs.eval(ctx, si, mi.Vector3f(*[d[st:en, c] for c in range(3)]))).reshape(-1, 3)
        acc_o += (f * 0.5 * w_old[st:en, None]).sum(0)
        acc_n += (f * 0.5 * w_new[st:en, None]).sum(0)
    out["uniform_old_w"] = acc_o.tolist()
    out["uniform_new_w"] = acc_n.tolist()
    out["ratio_expected"] = math.pi / 2
    out["spot_integral_new_w"] = float((np.asarray(bs.eval(
        ctx, si, mi.Vector3f(*[d[:, c] for c in range(3)]))).reshape(-1, 3)
        * np.where(d @ MIR > math.cos(math.radians(6)), 20.0, 0.0)[:, None]
        * w_new[:, None]).sum() / 3)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
