"""§4.28 step 1: value of the floor patches 16/18 and their training coverage."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}


def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def lum(x):
    return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722


def patch_of(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    pid = np.full(len(p), -1, np.int32)
    b1 = (np.abs(x - 1.25) <= 0.25) & (np.abs(y - 0.85) <= 0.55) & (z <= 1.35) & (z >= 0)
    b2 = (np.abs(x + 1.25) <= 0.30) & (np.abs(y + 0.8) <= 0.4) & (z <= 1.15) & (z >= 0)

    def quad(a, b, lo, hi):
        return ((a > (lo + hi) / 2).astype(np.int32) * 2 + (b > 1.4).astype(np.int32))

    for k, (cond, key) in enumerate([
            (np.abs(x + 2) < 0.02, "wxm"), (np.abs(x - 2) < 0.02, "wxp"),
            (np.abs(y + 2) < 0.02, "wym"), (np.abs(y - 2) < 0.02, "wyp"),
            (np.abs(z) < 0.02, "floor"), (np.abs(z - 2.8) < 0.02, "ceil")]):
        m = cond & ~b1 & ~b2
        if key in ("wxm", "wxp"):
            q = quad(y[m], z[m], -2, 2)
        elif key in ("wym", "wyp"):
            q = quad(x[m], z[m], -2, 2)
        else:
            q = quad(x[m], y[m], -2, 2)
        pid[m] = k * 4 + q
    pid[b1] = 24
    pid[b2] = 25
    return pid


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
    sens = mi.load_dict({"type": "spherical",
                         "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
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

    def sphere(mp):
        img = np.zeros((len(nrm), 3))
        for i, n in enumerate(nrm):
            si = mi.SurfaceInteraction3f()
            si.p = mi.Point3f(0, 0, 0)
            si.n = mi.Vector3f(*[float(c) for c in n])
            si.sh_frame = mi.Frame3f(si.n)
            si.wi = mi.Vector3f(*[float(c) for c in vv])
            for st in range(0, len(dm), 8192):
                en = min(st + 8192, len(dm))
                f = np.asarray(bsdf.eval(ctx, si,
                                         mi.Vector3f(*[dm[st:en, c] for c in range(3)]))).reshape(-1, 3)
                img[i] += (f * mp.reshape(-1, 3)[st:en] * wom[st:en, None]).sum(0)
        return img

    rep = {"positions": {}}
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
        floor = (pid == 16) | (pid == 18)
        hyb = P.copy().reshape(-1, 3)
        hyb[floor] = gt.reshape(-1, 3)[floor]
        hyb = hyb.reshape(Hm, Wm, 3)
        SP, SG, SH = sphere(P), sphere(gt), sphere(hyb)
        yg = lum(SG)
        hi = yg >= np.quantile(yg, 0.8)
        rep["positions"][name] = {
            "resid_full": float(np.abs(SP - SG).mean()),
            "resid_floor_gt": float(np.abs(SH - SG).mean()),
            "reduction": float(1 - np.abs(SH - SG).mean() / np.abs(SP - SG).mean()),
            "resid_full_hi": float(np.abs(SP - SG)[hi].mean()),
            "resid_floor_gt_hi": float(np.abs(SH - SG)[hi].mean()),
            "floor_dirs": int(floor.sum())}
        print(name, rep["positions"][name], flush=True)
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    cov = {}
    for kind in ("train", "held"):
        cells = set()
        if kind == "train":
            for j in range(180):
                sc = mi.load_dict(scene_dict(look_at(cams[j], CENTER)))
                sensor = sc.sensors()[0]
                yy2, xx2 = np.mgrid[0:512:16, 0:512:16]
                yy2 = yy2.ravel()
                xx2 = xx2.ravel()
                pp = mi.Point2f(((xx2 + .5) / 512).astype(np.float32), ((yy2 + .5) / 512).astype(np.float32))
                rays, _ = sensor.sample_ray(0., 0., pp, mi.Point2f(0.5, 0.5))
                si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
                ph = np.asarray(si.p).reshape(-1, 3)
                vis = np.asarray(si.is_valid())
                pid = patch_of(ph)
                sel = vis & ((pid == 16) | (pid == 18))
                for a, b in ph[sel][:, :2]:
                    cells.add((int(np.floor(a * 2)), int(np.floor(b * 2))))
        else:
            for name, p in POS.items():
                rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                                  mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
                si = sc_room.ray_intersect(rays_p)
                ph = np.asarray(si.p).reshape(-1, 3)
                vis = np.asarray(si.is_valid())
                pid = patch_of(ph)
                sel = vis & ((pid == 16) | (pid == 18))
                for a, b in ph[sel][:, :2]:
                    cells.add((int(np.floor(a * 2)), int(np.floor(b * 2))))
        cov[kind] = cells
    both = cov["train"] & cov["held"]
    rep["coverage"] = {"train_cells": len(cov["train"]), "held_cells": len(cov["held"]),
                       "shared_cells": len(both),
                       "held_shared_frac": len(both) / max(len(cov["held"]), 1)}
    print(rep["coverage"], flush=True)
    json.dump(rep, open(os.path.join(OUT, "floor_value.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
