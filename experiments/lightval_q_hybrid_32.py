"""§4.32 table 2: is Q's sphere gain from ceiling 20/22 or from the rest of the map?"""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posN": np.array([0.35, -0.35, 1.2])}
from lightval_floor_value import exr, lum, patch_of


def write_exr(path, img):
    cv2.imwrite(path, np.ascontiguousarray(img[..., ::-1].astype(np.float32)))


def sphere_scene(ep):
    import mitsuba as mi
    return mi.load_dict({
        "type": "scene", "integrator": {"type": "path", "max_depth": 2},
        "sensor": {"type": "perspective", "fov": 45.0,
                   "to_world": mi.ScalarTransform4f.look_at(origin=[0, 0, 3], target=[0, 0, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": 256, "height": 256,
                            "pixel_format": "rgb", "rfilter": {"type": "box"}},
                   "sampler": {"type": "independent", "sample_count": 256}},
        "env": {"type": "envmap", "filename": ep, "scale": 1.0},
        "sphere": {"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                   "bsdf": {"type": "principled", "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                            "roughness": 0.3}},
    })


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
    pos = mi.Point2f(((xx.ravel() + .5) / Wm).astype(np.float32), ((yy.ravel() + .5) / Hm).astype(np.float32))
    rm, _ = sens.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
    dm = np.asarray(rm.d).reshape(-1, 3).astype(np.float64)
    sc_room = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(CENTER.tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    gss = {}
    for arm in ("P", "Q"):
        ck = torch.load(os.path.join(OUT, f"gs_light_{arm}.pt"), map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        gss[arm] = (gs, ix, qc)

    def query(arm, p):
        gs, ix, qc = gss[arm]
        o = torch.tensor(np.repeat((p - CENTER)[None, :], len(dm), 0)).double().cuda()
        return query_indexed(gs, o, torch.tensor(dm).double().cuda(), ix, cfg=qc).cpu().numpy().reshape(Hm, Wm, 3)

    fx = 128 / math.tan(math.radians(22.5))
    rr = fx * 0.5 / math.sqrt(3 ** 2 - 0.5 ** 2)
    Y, X = np.mgrid[0:256, 0:256]
    mdisk = ((X - 128) ** 2 + (Y - 128) ** 2) <= rr ** 2
    rep = {"positions": {}}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        P = query("P", p); Q = query("Q", p)
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        pid = patch_of(ph)
        ceil = ((pid == 20) | (pid == 22))
        flatP = P.reshape(-1, 3); flatQ = Q.reshape(-1, 3)
        Hc = flatP.copy(); Hc[ceil] = flatQ[ceil]; Hc = Hc.reshape(Hm, Wm, 3)
        Hr = flatP.copy(); Hr[~ceil] = flatQ[~ceil]; Hr = Hr.reshape(Hm, Wm, 3)
        # map-space differences
        yP = lum(P); yQ = lum(Q); yG = lum(gt)
        ent = {"ceil_pixels": int(ceil.sum()),
               "map_ceiling_Q_over_P": float(yQ.reshape(-1)[ceil].sum() / max(yP.reshape(-1)[ceil].sum(), 1e-12)),
               "map_rest_Q_over_P": float(yQ.reshape(-1)[~ceil].sum() / max(yP.reshape(-1)[~ceil].sum(), 1e-12)),
               "map_ceiling_absdiff": float(np.abs(yQ - yP).reshape(-1)[ceil].mean()),
               "map_rest_absdiff": float(np.abs(yQ - yP).reshape(-1)[~ceil].mean())}
        maps = {"GT": gt, "P": P, "Q": Q, "Hceil": Hc, "Hrest": Hr}
        rendered = {}
        for k, mp in maps.items():
            ep = os.path.join(OUT, "native", f"qhyb_{name}_{k}.exr")
            write_exr(ep, mp)
            sc = sphere_scene(ep)
            rendered[k] = [np.asarray(mi.render(sc, spp=256, seed=s)[..., :3]) for s in (0, 1)]
        yg = lum(rendered["GT"][0])
        hi = mdisk & (yg >= np.quantile(yg[mdisk], 0.8))
        for s in (0, 1):
            ygt = lum(rendered["GT"][s])
            for k in ("P", "Q", "Hceil", "Hrest"):
                y = lum(rendered[k][s])
                ent[f"seed{s}_{k}"] = {"whole_mae": float(np.abs(y - ygt)[mdisk].mean()),
                                       "hi_mae": float(np.abs(y - ygt)[hi].mean())}
        for s in (0, 1):
            for k in ("Q", "Hceil", "Hrest"):
                ent[f"seed{s}_d_whole_{k}vP"] = ent[f"seed{s}_{k}"]["whole_mae"] - ent[f"seed{s}_P"]["whole_mae"]
                ent[f"seed{s}_d_hi_{k}vP"] = ent[f"seed{s}_{k}"]["hi_mae"] - ent[f"seed{s}_P"]["hi_mae"]
        rep["positions"][name] = ent
        print(name, json.dumps(ent, indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "q_hybrid_32.json"), "w"), indent=2)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
