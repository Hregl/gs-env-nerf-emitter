"""§4.31 check 2b: why does eval return zero? compare hand-built vs real si, normalized wi."""
import os, math, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
OUT = r"D:/projPaperNew/results/lightval"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    V = np.array([0.0, 0.0, 1.0])
    N = np.array([math.sqrt(3) / 2, 0.0, 0.5])
    MIR = 2 * (N @ V) * N - V
    P = 0.5 * N
    cam = np.array([0.0, 0.0, 3.0])
    wi_unit = (P - cam); wi_unit /= np.linalg.norm(wi_unit)
    ctx = mi.BSDFContext()
    bs = mi.load_dict({"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}})
    pr = mi.load_dict({"type": "principled", "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                       "roughness": 0.3})
    shape = mi.load_dict({"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                          "bsdf": {"type": "diffuse"}})
    ray = mi.Ray3f(mi.Point3f(*[float(c) for c in cam]), mi.Vector3f(*[float(c) for c in wi_unit]))
    si = shape.ray_intersect(ray)
    out = {"wi_raw": np.asarray(si.wi).ravel().tolist(),
           "wi_unit": wi_unit.tolist(), "local_z_wi_raw": float(np.asarray(si.to_local(si.wi)).ravel()[2])}

    def probe(label, si_, wo):
        f = np.asarray(bs.eval(ctx, si_, mi.Vector3f(*[float(c) for c in wo]))).ravel()
        g = np.asarray(pr.eval(ctx, si_, mi.Vector3f(*[float(c) for c in wo]))).ravel()
        out[label] = {"diffuse": f.tolist(), "principled": g.tolist()}

    probe("real_raw_wi", si, MIR)
    si2 = shape.ray_intersect(ray)
    si2.wi = mi.Vector3f(*[float(c) for c in wi_unit])
    probe("real_unit_wi", si2, MIR)
    probe("real_unit_wi_localframe_mirror",
          si2, np.asarray(si2.sh_frame.to_world(mi.Vector3f(0, -math.sqrt(3) / 2, 0.5))).ravel())
    hand = mi.SurfaceInteraction3f()
    hand.p = mi.Point3f(*[float(c) for c in P])
    hand.n = mi.Vector3f(*[float(c) for c in N])
    hand.sh_frame = mi.Frame3f(hand.n)
    hand.wi = mi.Vector3f(*[float(c) for c in wi_unit])
    probe("hand_unit_wi", hand, MIR)
    # horizontal sweep of eval with the real+unit wi si
    sweep = {}
    for name, wo in (("mirror", MIR), ("mirror_off5", (MIR + 0.087 * np.array([0, 1, 0])) / np.linalg.norm(MIR + 0.087 * np.array([0, 1, 0]))),
                     ("normal", N), ("camera", wi_unit)):
        f = np.asarray(bs.eval(ctx, si2, mi.Vector3f(*[float(c) for c in wo]))).ravel()
        sweep[name] = float(f.mean())
    out["sweep_diffuse"] = sweep
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
