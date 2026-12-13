"""§4.34 readout 3: native Mitsuba sphere for GT/P/Q/Q' at the four positions."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]),
       "posR": CENTER + np.array([0.5, 0, 0]), "posN": np.array([0.35, -0.35, 1.2])}
from lightval_floor_value import exr, lum


def write_exr(path, img):
    cv2.imwrite(path, np.ascontiguousarray(img[..., ::-1].astype(np.float32)))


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
    gss = {}
    for arm in ("P", "Q", "Qp"):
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

    def sphere_scene(ep):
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

    fx = 128 / math.tan(math.radians(22.5))
    rr = fx * 0.5 / math.sqrt(3 ** 2 - 0.5 ** 2)
    Y, X = np.mgrid[0:256, 0:256]
    mdisk = ((X - 128) ** 2 + (Y - 128) ** 2) <= rr ** 2
    rep = {"positions": {}}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        maps = {"GT": gt}
        for arm in ("P", "Q", "Qp"):
            maps[arm] = query(arm, p)
        rendered = {}
        for k, mp in maps.items():
            ep = os.path.join(OUT, "native", f"q34_{name}_{k}.exr")
            write_exr(ep, mp)
            sc = sphere_scene(ep)
            rendered[k] = [np.asarray(mi.render(sc, spp=256, seed=s)[..., :3]) for s in (0, 1)]
        yg0 = lum(rendered["GT"][0])
        hi = mdisk & (yg0 >= np.quantile(yg0[mdisk], 0.8))
        ent = {"seed_noise_gt": float(np.abs(lum(rendered["GT"][0]) - lum(rendered["GT"][1]))[mdisk].mean()),
               "gt_mean": float(yg0[mdisk].mean())}
        for s in (0, 1):
            ygt = lum(rendered["GT"][s])
            for k in ("P", "Q", "Qp"):
                y = lum(rendered[k][s])
                ent[f"seed{s}_{k}"] = {"whole_mae": float(np.abs(y - ygt)[mdisk].mean()),
                                       "hi_mae": float(np.abs(y - ygt)[hi].mean()),
                                       "whole_ratio": float(y[mdisk].sum() / ygt[mdisk].sum()),
                                       "hi_ratio": float(y[hi].sum() / ygt[hi].sum()),
                                       "seed_noise": float(np.abs(lum(rendered[k][0]) - lum(rendered[k][1]))[mdisk].mean())}
            for k in ("Q", "Qp"):
                ent[f"seed{s}_d_whole_{k}vP"] = ent[f"seed{s}_{k}"]["whole_mae"] - ent[f"seed{s}_P"]["whole_mae"]
                ent[f"seed{s}_d_hi_{k}vP"] = ent[f"seed{s}_{k}"]["hi_mae"] - ent[f"seed{s}_P"]["hi_mae"]
            ent[f"seed{s}_d_whole_QpvQ"] = ent[f"seed{s}_Qp"]["whole_mae"] - ent[f"seed{s}_Q"]["whole_mae"]
            ent[f"seed{s}_d_hi_QpvQ"] = ent[f"seed{s}_Qp"]["hi_mae"] - ent[f"seed{s}_Q"]["hi_mae"]
        rep["positions"][name] = ent
        print(name, json.dumps(ent, indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "native_qprime_34.json"), "w"), indent=2)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
