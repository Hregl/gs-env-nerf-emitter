"""§4.28: BRDF-weighted per-patch contribution to the glossy-sphere error."""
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
    rep = {}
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
        dL = (lum(P) - lum(gt)).reshape(-1)
        contrib = np.zeros(32)
        for n in nrm:
            si_b = mi.SurfaceInteraction3f()
            si_b.p = mi.Point3f(0, 0, 0)
            si_b.n = mi.Vector3f(*[float(c) for c in n])
            si_b.sh_frame = mi.Frame3f(si_b.n)
            si_b.wi = mi.Vector3f(*[float(c) for c in vv])
            f = np.asarray(bsdf.eval(ctx, si_b,
                                     mi.Vector3f(*[dm[:, c] for c in range(3)]))).reshape(-1, 3).mean(-1)
            wgt = f * dL * wom
            for k in range(32):
                contrib[k] += float(wgt[(pid == k) & vis].sum())
        tot = contrib.sum()
        rep[name] = {"contrib": contrib.tolist(), "total_signed": float(tot),
                     "top": {int(k): float(contrib[k] / tot) for k in np.argsort(-np.abs(contrib))[:8]}}
        print(name, "total", round(tot, 5), "top", {k: round(v, 3) for k, v in rep[name]["top"].items()}, flush=True)
    json.dump(rep, open(os.path.join(OUT, "sphere_patch_brdf.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
