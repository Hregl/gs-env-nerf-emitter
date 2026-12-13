"""§4.26 part 2: decompose the glossy-sphere error of P by direction masks."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"; CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3
def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED); return im[..., :3][..., ::-1].astype(np.float32)
def lum(x): return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722
def main():
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    from lightval_scene import scene_dict
    W, H = 256, 128
    sens = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
        "film": {"type": "hdrfilm", "width": W, "height": H, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:H, 0:W]
    pos = mi.Point2f(((xx.ravel() + 0.5) / W).astype(np.float32), ((yy.ravel() + 0.5) / H).astype(np.float32))
    rays, _ = sens.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
    wi = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
    wom = np.sin(np.pi * ((yy.ravel() + 0.5) / H)).astype(np.float64) * (4 * np.pi / (W * H))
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
    def sphere(mp):
        img = np.zeros((len(nrm), 3))
        for i, n in enumerate(nrm):
            si = mi.SurfaceInteraction3f(); si.p = mi.Point3f(0, 0, 0)
            si.n = mi.Vector3f(*[float(c) for c in n]); si.sh_frame = mi.Frame3f(si.n)
            si.wi = mi.Vector3f(*[float(c) for c in vv])
            for st in range(0, len(wi), 8192):
                en = min(st + 8192, len(wi))
                f = np.asarray(bsdf.eval(ctx, si, mi.Vector3f(*[wi[st:en, c] for c in range(3)]))).reshape(-1, 3)
                img[i] += (f * mp.reshape(-1, 3)[st:en] * wom[st:en, None]).sum(0)
        return img
    scene = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(POS["pos0"].tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    rep = {}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        ck = torch.load(os.path.join(OUT, "gs_light_P.pt"), map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        o = torch.tensor(np.repeat((p - CENTER)[None, :], len(wi), 0)).double().cuda()
        P = query_indexed(gs, o, torch.tensor(wi).double().cuda(), ix, cfg=qc).cpu().numpy().reshape(H, W, 3)
        # masks by the room geometry
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(wi), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[wi[:, k].astype(np.float32) for k in range(3)]))
        si = scene.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        lamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY) & (np.abs(ph[:, 2] - CZ) <= HZ)
        lmap = lamp.reshape(H, W).astype(np.uint8)
        ring = ((cv2.dilate(lmap, np.ones((7, 7), np.uint8)) > 0) & (lmap == 0)).ravel()
        lampf = lamp
        rest = (~lampf) & (~ring)
        masks = {"lamp": lampf, "ring": ring, "rest": rest}
        SP, SG = sphere(P), sphere(gt)
        d_full = SG - SP
        parts = {}
        acc = np.zeros_like(SP)
        hyb_spheres = {}
        for k, m in masks.items():
            hyb = P.copy().reshape(-1, 3); hyb[m] = gt.reshape(-1, 3)[m]; hyb = hyb.reshape(H, W, 3)
            SH = sphere(hyb)
            hyb_spheres[k] = SH
            parts[k] = SH - SP
            acc += parts[k]
        resid = float(np.abs(acc - d_full).max())
        yg = lum(SG); thr = np.quantile(yg, 0.8); hi = yg >= thr
        rep[name] = {"additivity_max": resid,
                     "d_full_mae": float(np.abs(d_full).mean()),
                     "part_change_mae": {k: float(np.abs(v).mean()) for k, v in parts.items()},
                     "part_change_in_gt_highlight": {k: float(np.abs(v[hi]).mean()) for k, v in parts.items()},
                     "p_whole_mae": float(np.abs(SP - SG).mean()),
                     "residual_after_rest_mae": float(np.abs(hyb_spheres["rest"] - SG).mean()),
                     "residual_after_lamp_mae": float(np.abs(hyb_spheres["lamp"] - SG).mean())}
        print(name, json.dumps(rep[name], indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "sphere_decompose.json"), "w"), indent=2)
    print("wrote", OUT)
if __name__ == "__main__":
    main()
