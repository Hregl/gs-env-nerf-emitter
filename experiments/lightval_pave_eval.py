"""§4.20 evaluation: paved lamp face (P) vs moved shell rows (B).

Coverage test: lamp rows' emission fixed at 25 -> core W mean and p10, edge W,
ring leakage just outside the lamp boundary, direct lamp error.
Fit test: the re-estimated emission on the same geometry -> lamp-region ratio,
outside ratio, glossy proxy.

Outputs: results/lightval/pave_eval.json
"""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch

OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
LAMP_X, HY, HZ, CZ, CZL = -1.98, 0.5, 0.5, 1.3, 0.1
C0 = 0.28209479177387814


def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def lum(x):
    return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722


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

    scene = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(POS["pos0"].tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    Wm, Hm = 256, 128
    sensor = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
        "film": {"type": "hdrfilm", "width": Wm, "height": Hm, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    pos2 = mi.Point2f(((xx.ravel() + 0.5) / Wm).astype(np.float32), ((yy.ravel() + 0.5) / Hm).astype(np.float32))
    rr, _ = sensor.sample_ray(0., 0., pos2, mi.Point2f(0.5, 0.5))
    dall = np.asarray(rr.d).reshape(-1, 3).astype(np.float64)

    def load(arm):
        ck = torch.load(os.path.join(OUT, f"gs_light_{arm}.pt"), map_location="cpu", weights_only=False)
        c0 = ck["centers"].numpy()
        rows = np.nonzero((np.abs(c0[:, 0] - LAMP_X) < 0.01) & (np.abs(c0[:, 1]) <= HY + 1e-3)
                          & (np.abs(c0[:, 2] - CZL) <= HZ + 1e-3))[0]
        return ck, rows

    def build(ck, e=None):
        sh = ck["sh"].double().clone()
        rows = np.nonzero((np.abs(ck["centers"].numpy()[:, 0] - LAMP_X) < 0.01)
                          & (np.abs(ck["centers"].numpy()[:, 1]) <= HY + 1e-3)
                          & (np.abs(ck["centers"].numpy()[:, 2] - CZL) <= HZ + 1e-3))[0]
        if e is not None:
            sh[rows] = (e - 0.5) / C0
        return GaussianEnv(ck["centers"].double().to("cuda"), ck["scales"].double().to("cuda"),
                           ck["quats"].double().to("cuda"), ck["opacities"].double().to("cuda"), sh.to("cuda"))

    def query(g, o, d):
        ix = AngularIndex(g, (0., 0., 0.), 2.2, 0.7, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        outs = []
        for st in range(0, len(o), 20000):
            en = min(st + 20000, len(o))
            outs.append(query_indexed(g, o[st:en], d[st:en], ix, cfg=qc).cpu().numpy())
        return np.concatenate(outs, 0)

    rep = {}
    for name, p in POS.items():
        gtm = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        ygt = lum(gtm).ravel()
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dall), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dall[:, k].astype(np.float32) for k in range(3)]))
        si = scene.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        lamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY + 1e-3) & (np.abs(ph[:, 2] - CZ) <= HZ + 1e-3)
        lmap = lamp.reshape(Hm, Wm).astype(np.uint8)
        core = cv2.erode(lmap, np.ones((5, 5), np.uint8)) > 0
        edge = (lmap > 0) & ~core
        ring = (cv2.dilate(lmap, np.ones((7, 7), np.uint8)) > 0) & (lmap == 0)
        sel = np.nonzero(lamp.ravel())[0]
        o = torch.tensor(np.repeat((p - CENTER)[None, :], len(sel), 0)).double().cuda()
        d = torch.tensor(dall[sel]).double().cuda()
        o_all = torch.tensor(np.repeat((p - CENTER)[None, :], len(dall), 0)).double().cuda()
        d_all = torch.tensor(dall).double().cuda()
        entry = {"lamp_frac": float(lamp.mean()), "ring_frac": float(ring.mean())}
        coref = core.ravel()[sel]; edgef = edge.ravel()[sel]
        for arm in ("B", "P"):
            ck, rows = load(arm)
            g25 = build(ck, 25.0); g0 = build(ck, 0.0); gf = build(ck, None)
            L25 = lum(query(g25, o, d)); L0 = lum(query(g0, o, d))
            W = (L25 - L0) / 25.0
            e = {"core_W_mean": float(W[coref].mean()), "core_W_p10": float(np.percentile(W[coref], 10)),
                 "edge_W_mean": float(W[edgef].mean()),
                 "pred25_core": float(L25[coref].mean()),
                 "gt_core": float(ygt[sel][coref].mean())}
            # direct lamp error over the lamp region
            e["lamp_mae_e25"] = float(np.abs(L25 - ygt[sel]).mean())
            # ring leakage with emission 25 (pixels just outside the lamp)
            Lring = lum(query(g25, o_all, d_all))
            ringf = ring.ravel()
            e["ring_ratio_e25"] = float(Lring[ringf].sum() / max(ygt[ringf].sum(), 1e-9))
            # fitted metrics
            Lf = lum(query(gf, o, d))
            e["lamp_in_ratio_fit"] = float(Lf.sum() / max(ygt[sel].sum(), 1e-9))
            Lfall = lum(query(gf, o_all, d_all))
            e["outside_ratio_fit"] = float(Lfall[~lamp.ravel()].sum() / max(ygt[~lamp.ravel()].sum(), 1e-9))
            e["ring_ratio_fit"] = float(Lfall[ringf].sum() / max(ygt[ringf].sum(), 1e-9))
            restm = (~lamp.ravel()) & (~ringf)
            e["rest_ratio_fit"] = float(Lfall[restm].sum() / max(ygt[restm].sum(), 1e-9))
            e["gloss_nx"] = None
            # glossy proxy for normal -x
            n = np.array([-1., 0., 0.]); v = np.array([0.5, 0.3, 0.81]); v /= np.linalg.norm(v)
            r = 2 * (n @ v) * n - v; r /= np.linalg.norm(r)
            cone = (dall @ r) > math.cos(math.radians(10))
            if cone.sum():
                Lg = (ygt[cone] * np.sin(np.pi * ((yy.ravel() + 0.5) / Hm))[cone]).sum()
                Lp = (Lfall[cone] * np.sin(np.pi * ((yy.ravel() + 0.5) / Hm))[cone]).sum()
                e["gloss_nx"] = float(Lp / Lg) if Lg > 1e-9 else None
            entry[arm] = e
        rep[name] = entry
        print(name, json.dumps(entry, indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "pave_eval.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
