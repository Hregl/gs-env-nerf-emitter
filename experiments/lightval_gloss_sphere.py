"""§4.25: glossy-sphere check from the incident maps (known roughness)."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"; CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED); return im[..., :3][..., ::-1].astype(np.float32)
def lum(x): return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722
def main():
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    import sensors.spherical_sensor  # noqa
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    W, H = 256, 128
    sens = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
        "film": {"type": "hdrfilm", "width": W, "height": H, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:H, 0:W]
    pos = mi.Point2f(((xx.ravel() + 0.5) / W).astype(np.float32), ((yy.ravel() + 0.5) / H).astype(np.float32))
    rays, _ = sens.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
    wi = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
    wom = np.sin(np.pi * ((yy.ravel() + 0.5) / H)).astype(np.float64) * (4 * np.pi / (W * H))
    bsdf = mi.load_dict({"type": "principled", "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                         "roughness": 0.3})
    ctx = mi.BSDFContext()
    v = np.array([0.5, 0.3, 0.81]); v /= np.linalg.norm(v)
    rep = {}
    for name, p in POS.items():
        gtm = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        maps = {"GT": gtm}
        for arm in ("B", "P"):
            ck = torch.load(os.path.join(OUT, f"gs_light_{arm}.pt"), map_location="cpu", weights_only=False)
            gs = GaussianEnv(*(ck[k].double().to("cuda") for k in ("centers", "scales", "quats", "opacities", "sh")))
            ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
            qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                             candidate_k=min(ix.k_bin, max(64, ix.k_req)))
            o = torch.tensor(np.repeat((p - CENTER)[None, :], len(wi), 0)).double().cuda()
            maps[arm] = query_indexed(gs, o, torch.tensor(wi).double().cuda(), ix, cfg=qc).cpu().numpy().reshape(H, W, 3)
        # sphere normal grid on the visible hemisphere
        us = np.linspace(-1, 1, 24)
        nrm = []
        for a in us:
            for b in us:
                if a * a + b * b > 1:
                    continue
                n = np.array([a, b, math.sqrt(max(1 - a * a - b * b, 0))])
                # rotate the disk to face the camera direction v
                up = np.array([0, 0, 1.]); r = np.cross(v, up); r /= np.linalg.norm(r); u2 = np.cross(v, r)
                nw = n[0] * r + n[1] * u2 + n[2] * v
                if nw @ v > 0.05:
                    nrm.append(nw)
        nrm = np.array(nrm)
        imgs = {}
        for tag, mp in maps.items():
            img = np.zeros((len(nrm), 3))
            for i, n in enumerate(nrm):
                si = mi.SurfaceInteraction3f(); si.p = mi.Point3f(0, 0, 0)
                si.n = mi.Vector3f(*[float(c) for c in n]); si.sh_frame = mi.Frame3f(si.n)
                si.wi = mi.Vector3f(*[float(c) for c in v])
                for st in range(0, len(wi), 8192):
                    en = min(st + 8192, len(wi))
                    f = np.asarray(bsdf.eval(ctx, si, mi.Vector3f(*[wi[st:en, c] for c in range(3)]))).reshape(-1, 3)
                    img[i] += (f * mp.reshape(-1, 3)[st:en] * wom[st:en, None]).sum(0)
            imgs[tag] = img
        yg = lum(imgs["GT"]); thr = np.quantile(yg, 0.8); hi = yg >= thr
        def centroid(y): return np.array([(nrm[hi, 0] * y[hi]).sum(), (nrm[hi, 1] * y[hi]).sum()]) / max(y[hi].sum(), 1e-12)
        cg = centroid(yg)
        ent = {"n_normals": int(len(nrm)), "gt_hi_integral": float(yg[hi].sum()),
               "gt_hi_mean": float(yg[hi].mean())}
        for arm in ("B", "P"):
            yp = lum(imgs[arm])
            ent[arm] = {"hi_ratio": float(yp[hi].sum() / max(yg[hi].sum(), 1e-12)),
                        "hi_centroid_err": float(np.linalg.norm(centroid(yp) - cg)),
                        "whole_mae": float(np.abs(yp - yg).mean()),
                        "whole_ratio": float(yp.sum() / max(yg.sum(), 1e-12))}
        rep[name] = ent
        print(name, json.dumps(ent, indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "gloss_sphere.json"), "w"), indent=2)
    print("wrote", OUT)
if __name__ == "__main__":
    main()
