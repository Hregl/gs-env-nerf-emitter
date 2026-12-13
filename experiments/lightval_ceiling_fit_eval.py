"""§4.29: evaluate P vs Q (extra ceiling views) at the three positions and the new one."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]),
       "posR": CENTER + np.array([0.5, 0, 0]), "posN": np.array([0.35, -0.35, 1.2])}
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3
from lightval_floor_value import exr, lum, patch_of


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
    vv = np.array([0.5, 0.3, 0.81]); vv /= np.linalg.norm(vv)
    up = np.array([0, 0, 1.]); r = np.cross(vv, up); r /= np.linalg.norm(r); u2 = np.cross(vv, r)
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
    bsdf = mi.load_dict({"type": "principled", "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                         "roughness": 0.3})
    ctx = mi.BSDFContext()
    sc_room = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(CENTER.tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))

    def sphere(mp):
        img = np.zeros((len(nrm), 3))
        for i, n in enumerate(nrm):
            si = mi.SurfaceInteraction3f(); si.p = mi.Point3f(0, 0, 0)
            si.n = mi.Vector3f(*[float(c) for c in n]); si.sh_frame = mi.Frame3f(si.n)
            si.wi = mi.Vector3f(*[float(c) for c in vv])
            for st in range(0, len(dm), 8192):
                en = min(st + 8192, len(dm))
                f = np.asarray(bsdf.eval(ctx, si, mi.Vector3f(*[dm[st:en, c] for c in range(3)]))).reshape(-1, 3)
                img[i] += (f * mp.reshape(-1, 3)[st:en] * wom[st:en, None]).sum(0)
        return img

    rep = {}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        lamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY) & (np.abs(ph[:, 2] - CZ) <= HZ)
        lmap = lamp.reshape(Hm, Wm).astype(np.uint8)
        ring = ((cv2.dilate(lmap, np.ones((7, 7), np.uint8)) > 0) & (lmap == 0)).ravel()
        rest = (~lamp) & (~ring)
        ceil = ((pid == 20) | (pid == 22)) & vis
        yg = lum(gt).reshape(-1)
        SG = sphere(gt)
        ygs = lum(SG)
        ent = {}
        for arm in ("P", "Q"):
            ck = torch.load(os.path.join(OUT, f"gs_light_{arm}.pt"), map_location="cpu", weights_only=False)
            gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                               ("centers", "scales", "quats", "opacities", "sh")))
            ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
            qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                             candidate_k=min(ix.k_bin, max(64, ix.k_req)))
            o = torch.tensor(np.repeat((p - CENTER)[None, :], len(dm), 0)).double().cuda()
            P = query_indexed(gs, o, torch.tensor(dm).double().cuda(), ix, cfg=qc).cpu().numpy().reshape(Hm, Wm, 3)
            yp = lum(P).reshape(-1)
            SP = sphere(P)
            ent[arm] = {"lamp_in": float(yp[lamp].sum() / max(yg[lamp].sum(), 1e-9)),
                        "ring": float(yp[ring].sum() / max(yg[ring].sum(), 1e-9)),
                        "rest": float(yp[rest].sum() / max(yg[rest].sum(), 1e-9)),
                        "ceiling": float(yp[ceil].sum() / max(yg[ceil].sum(), 1e-9)),
                        "sphere_mae": float(np.abs(SP - SG).mean()),
                        "sphere_ratio": float(lum(SP).sum() / max(ygs.sum(), 1e-9))}
        rep[name] = ent
        print(name, json.dumps(ent, indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "ceiling_fit_eval.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
