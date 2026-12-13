"""§4.31 check 2: analytic evaluator with an si from a real sphere intersection."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2
OUT = r"D:/projPaperNew/results/lightval"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(os.path.join(OUT, "validate"), exist_ok=True)
    V = np.array([0.0, 0.0, 1.0])
    N = np.array([math.sqrt(3) / 2, 0.0, 0.5])
    MIR = 2 * (N @ V) * N - V  # (sqrt3/2, 0, -1/2)
    P = 0.5 * N
    rep = {"V": V.tolist(), "N": N.tolist(), "MIR": MIR.tolist()}
    ctx = mi.BSDFContext()
    bsdf_pr = mi.load_dict({"type": "principled",
                            "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                            "roughness": 0.3})
    bsdf_df = mi.load_dict({"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}})
    shape = mi.load_dict({"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                          "bsdf": {"type": "diffuse"}})
    ray = mi.Ray3f(mi.Point3f(0, 0, 3), mi.Vector3f(*[float(c) for c in (P - np.array([0, 0, 3]))]))
    si = shape.ray_intersect(ray)
    n = np.asarray(si.n).astype(np.float64).ravel()
    p = np.asarray(si.p).astype(np.float64).ravel()
    wi_w = np.asarray(si.wi).astype(np.float64).ravel()
    lat = si.to_local(mi.Vector3f(*[float(c) for c in V]))
    lmir = si.to_local(mi.Vector3f(*[float(c) for c in MIR]))
    lwi = si.to_local(mi.Vector3f(*[float(c) for c in wi_w]))
    rep["real_si"] = {"p": p.tolist(), "n": n.tolist(), "n_err": float(np.linalg.norm(n - N)),
                      "wi_world": wi_w.tolist(),
                      "local_V": np.asarray(lat).ravel().tolist(),
                      "local_MIR": np.asarray(lmir).ravel().tolist(),
                      "local_wi": np.asarray(lwi).ravel().tolist(),
                      "z_V": float(np.asarray(lat).ravel()[2]),
                      "z_MIR": float(np.asarray(lmir).ravel()[2]),
                      "z_wi": float(np.asarray(lwi).ravel()[2])}
    f_pr = np.asarray(bsdf_pr.eval(ctx, si, mi.Vector3f(*[float(c) for c in MIR]))).ravel()
    f_df = np.asarray(bsdf_df.eval(ctx, si, mi.Vector3f(*[float(c) for c in MIR]))).ravel()
    rep["bsdf_at_mirror_real_si"] = {"principled": f_pr.tolist(), "diffuse": f_df.tolist()}
    rep["bsdf_at_mirror_real_si"]["principled_cos_removed"] = (f_pr / rep["real_si"]["z_MIR"]).tolist()
    # analytic integral on this si: uniform env 0.5 and a mirror spot
    W, H = 256, 128
    yy, xx = np.mgrid[0:H, 0:W]
    phi = 2 * np.pi * (xx + 0.5) / W
    th = np.pi * (yy + 0.5) / H
    d = np.stack([np.sin(phi) * np.sin(th), np.cos(th), -np.cos(phi) * np.sin(th)], -1).reshape(-1, 3)
    w = (np.sin(th).reshape(-1) * (4 * np.pi) / (W * H))
    dcosth = np.clip(d @ n, 0, None)  # cosine of wo w.r.t. the surface normal
    for tag, bs, L in (("uniform_principled", bsdf_pr, np.full(len(d), 0.5)),
                       ("uniform_diffuse", bsdf_df, np.full(len(d), 0.5)),
                       ("spot_principled", bsdf_pr, np.where(d @ MIR > math.cos(math.radians(6)), 20.0, 0.0))):
        acc = np.zeros(3)
        for st in range(0, len(d), 8192):
            en = min(st + 8192, len(d))
            f = np.asarray(bs.eval(ctx, si, mi.Vector3f(*[d[st:en, c] for c in range(3)]))).reshape(-1, 3)
            acc += (f * L[st:en, None] * w[st:en, None]).sum(0)
        rep[tag] = {"integral_rgb": acc.tolist(), "mean": float(acc.mean())}
    # reference native render of a diffuse sphere under uniform radiance 0.5
    uni = os.path.join(OUT, "validate", "env_uniform_05.exr")
    cv2.imwrite(uni, np.full((H, W, 3), 0.5, np.float32)[..., ::-1])
    scene = mi.load_dict({
        "type": "scene", "integrator": {"type": "path", "max_depth": 2},
        "sensor": {"type": "perspective", "fov": 45.0,
                   "to_world": mi.ScalarTransform4f.look_at(origin=[0, 0, 3], target=[0, 0, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": 256, "height": 256,
                            "pixel_format": "rgb", "rfilter": {"type": "box"}},
                   "sampler": {"type": "independent", "sample_count": 1024}},
        "env": {"type": "envmap", "filename": uni, "scale": 1.0},
        "sphere": {"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                   "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}}},
    })
    img = np.asarray(mi.render(scene, spp=1024)[..., :3])
    rep["native_diffuse_uniform_1024spp"] = {"mean_inside_disk": float(img[96:160, 96:160].mean()),
                                             "expected": 0.25}
    print(json.dumps(rep, indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "validate", "analytic_check.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
