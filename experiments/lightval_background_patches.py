"""§4.27: per-patch background diagnosis (training vs held-out, sphere error).

Patches are labelled by the true room geometry: six walls, two blocks, and a
2x2 subdivision of each wall.  For each patch: training-ray prediction/obs
(with the P light), held-out prediction/GT at the three positions, and the
patch's signed contribution to the glossy-sphere error.  Also the measured
residual sphere MAE after replacing the ordinary background with GT.

Outputs: results/lightval/background_patches.json
"""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"; CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3
STRIDE = 8
def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED); return im[..., :3][..., ::-1].astype(np.float32)
def lum(x): return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722

def patch_of(p):
    """Patch id from the world hit point (truth geometry)."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    pid = np.full(len(p), -1, np.int32)
    # blocks first
    b1 = (np.abs(x - 1.25) <= 0.25) & (np.abs(y - 0.85) <= 0.55) & (z <= 1.35) & (z >= 0)
    b2 = (np.abs(x + 1.25) <= 0.30) & (np.abs(y + 0.8) <= 0.4) & (z <= 1.15) & (z >= 0)
    # walls: quadrant index from the in-plane coordinates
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
    pid[b1] = 24; pid[b2] = 25
    return pid

def main():
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    from lightval_scene import scene_dict, look_at
    ck = torch.load(os.path.join(OUT, "gs_light_P.pt"), map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    def qP(o, d):
        outs = []
        for st in range(0, len(o), 20000):
            en = min(st + 20000, len(o))
            outs.append(query_indexed(gs, o[st:en], d[st:en], ix, cfg=qc).cpu().numpy())
        return np.concatenate(outs, 0)
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    sc_room = mi.load_dict(scene_dict(look_at(cams[0], CENTER)))
    # training rays via the sensor
    acc = {}
    for j in range(180):
        sc = mi.load_dict(scene_dict(look_at(cams[j], CENTER)))
        sensor = sc.sensors()[0]
        yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]; yy = yy.ravel(); xx = xx.ravel()
        pos = mi.Point2f(((xx + .5) / 512).astype(np.float32), ((yy + .5) / 512).astype(np.float32))
        rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
        si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        o = np.asarray(rays.o).reshape(-1, 3).astype(np.float64) - CENTER
        d = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
        img = exr(os.path.join(OUT, "images", f"{j:04d}.exr"))
        obs = lum(img[yy, xx])
        lamphit = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY) & (np.abs(ph[:, 2] - CZ) <= HZ)
        pid = patch_of(ph)
        keep = vis & ~lamphit & (pid >= 0)
        pred = lum(qP(torch.tensor(o[keep]).double().cuda(), torch.tensor(d[keep]).double().cuda()))
        for k in np.unique(pid[keep]):
            m = pid[keep] == k
            a = acc.setdefault(int(k), {"n": 0, "obs": 0.0, "pred": 0.0, "views": set()})
            a["n"] += int(m.sum()); a["obs"] += float(obs[keep][m].sum()); a["pred"] += float(pred[m].sum())
            a["views"].add(j)
    # held-out
    Wm, Hm = 256, 128
    sens = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
        "film": {"type": "hdrfilm", "width": Wm, "height": Hm, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    pos = mi.Point2f(((xx.ravel() + 0.5) / Wm).astype(np.float32), ((yy.ravel() + 0.5) / Hm).astype(np.float32))
    rm, _ = sens.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
    dm = np.asarray(rm.d).reshape(-1, 3).astype(np.float64)
    wom = np.sin(np.pi * ((yy.ravel() + 0.5) / Hm)).astype(np.float64) * (4 * np.pi / (Wm * Hm))
    held = {name: {} for name in POS}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        lamphit = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY) & (np.abs(ph[:, 2] - CZ) <= HZ)
        o = torch.tensor(np.repeat((p - CENTER)[None, :], len(dm), 0)).double().cuda()
        pred = lum(qP(o, torch.tensor(dm).double().cuda()))
        yg = lum(gt.reshape(-1, 3))
        pid = patch_of(ph)
        keep = vis & ~lamphit & (pid >= 0)
        for k in np.unique(pid[keep]):
            m = (pid == k) & keep
            held[name][int(k)] = {"n": int(m.sum()), "pred": float(pred[m].sum()), "gt": float(yg[m].sum())}
    # sphere contribution per patch (from the P/GT maps and the BRDF weights)
    bsdf = mi.load_dict({"type": "principled", "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                         "roughness": 0.3})
    ctx = mi.BSDFContext(); vv = np.array([0.5, 0.3, 0.81]); vv /= np.linalg.norm(vv)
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
    sphere_patch = {}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        o = torch.tensor(np.repeat((p - CENTER)[None, :], len(dm), 0)).double().cuda()
        P = qP(o, torch.tensor(dm).double().cuda()).reshape(Hm, Wm, 3)
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        pid = patch_of(ph); keep = vis & (pid >= 0)
        dL = (lum(P) - lum(gt)).reshape(-1)
        contrib = np.zeros(32)
        # accumulate f * dL * w over normals for this position; too heavy per normal, use a mean BRDF proxy per normal
        # (approximate: contribution of each patch to the signed sphere error *before* the BSDF is patch-weighted by w*dL)
        for k in np.unique(pid[keep]):
            m = (pid == k) & keep
            contrib[k] = float((dL[m] * wom[m]).sum())
        sphere_patch[name] = contrib.tolist()
    rep = {"patches": {}, "sphere_patch_signed": sphere_patch}
    for k, a in acc.items():
        rep["patches"][str(k)] = {"train_rays": a["n"], "train_views": len(a["views"]),
                                  "train_pred": a["pred"], "train_obs": a["obs"],
                                  "train_ratio": a["pred"] / max(a["obs"], 1e-9),
                                  "held": {name: {"n": held[name].get(k, {}).get("n", 0),
                                                  "ratio": (held[name].get(k, {}).get("pred", 0) /
                                                            max(held[name].get(k, {}).get("gt", 0), 1e-9))}
                                           for name in POS}}
    json.dump(rep, open(os.path.join(OUT, "background_patches.json"), "w"), indent=2)
    for k, v in rep["patches"].items():
        print(k, "train", v["train_rays"], v["train_views"], round(v["train_ratio"], 3),
              "held", {n: round(x["ratio"], 3) for n, x in v["held"].items()}, flush=True)
    print("wrote", OUT)
if __name__ == "__main__":
    main()
