"""§4.22: split the non-lamp contribution before/after the true lamp face and
re-solve the scalar lamp emission with the behind-face part removed.

For rays whose Mitsuba first hit is the lamp, the P light's compositing is
split at the lamp hit distance into b_before (non-lamp rows in front), W (lamp
rows' T*alpha) and b_after (non-lamp rows behind).  It validates
P = b_before + W*e_fit + b_after, reports the three parts for training lamp
rays and the held-out positions, and re-solves e with b_after = 0.

Outputs: results/lightval/lamp_occlusion.json
"""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch

OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
LAMP_X, HY, HZ, CZ, CZL = -1.98, 0.5, 0.5, 1.3, 0.1
STRIDE = 8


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
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    from lightval_scene import scene_dict

    ck = torch.load(os.path.join(OUT, "gs_light_P.pt"), map_location="cpu", weights_only=False)
    c0 = ck["centers"].numpy()
    lamp_rows = np.nonzero((np.abs(c0[:, 0] - LAMP_X) < 0.01) & (np.abs(c0[:, 1]) <= HY + 1e-3)
                           & (np.abs(c0[:, 2] - CZL) <= HZ + 1e-3))[0]
    lampset = set(lamp_rows.tolist())
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    centers = gs.centers.double(); scales = gs.scales.double()
    quats = gs.quats.double(); opac = gs.opacities.double()
    rotm = quat_to_matrix(quats)
    emis = torch.clamp(0.5 + 0.28209479177387814 * gs.sh.double(), min=0.0)

    # ---------- ray sets
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    scene = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(CENTER.tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    fx = 256.0 / math.tan(math.radians(55 / 2))
    TO, TD, TY = [], [], []
    for j in range(180):
        C = cams[j]; f = CENTER - C; f /= np.linalg.norm(f)
        up = np.array([0, 0, 1.0]); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(f, r)
        yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]; yy = yy.ravel(); xx = xx.ravel()
        x = (xx + .5 - 256) / fx; y = (yy + .5 - 256) / fx
        d = x[:, None] * r[None, :] + y[:, None] * u[None, :] - f[None, :]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        img = exr(os.path.join(OUT, "images", f"{j:04d}.exr"))
        TO.append(np.repeat(C[None, :], len(d), 0)); TD.append(d); TY.append(img[yy, xx])
    TO = np.concatenate(TO); TD = np.concatenate(TD); TY = np.concatenate(TY)

    def classify(O, D):
        cls = np.zeros(len(O), np.int8); tl = np.full(len(O), np.inf)
        for st in range(0, len(O), 50000):
            en = min(st + 50000, len(O))
            rr = mi.Ray3f(mi.Point3f(*[O[st:en, k].astype(np.float32) for k in range(3)]),
                          mi.Vector3f(*[D[st:en, k].astype(np.float32) for k in range(3)]))
            si = scene.ray_intersect(rr)
            ph = np.asarray(si.p).reshape(-1, 3)
            vis = np.asarray(si.is_valid())
            onlamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01)
            dist = np.maximum(np.abs(ph[:, 1]) - HY, np.abs(ph[:, 2] - CZ) - HZ)
            c = np.zeros(en - st, np.int8)
            c[onlamp & (dist <= -0.10)] = 1
            c[onlamp & (dist > -0.10)] = 2
            c[~onlamp & vis & (np.abs(ph[:, 0] - LAMP_X) < 0.06) & (np.abs(dist) < 0.12)] = 3
            cls[st:en] = c
            # hit distance along the ray for lamp hits
            t = np.asarray(si.t)
            tl[st:en] = np.where(onlamp, t, np.inf)
        return cls, tl

    tcls, ttl = classify(TO, TD)
    sel_train = np.nonzero((tcls > 0) | ((tcls == 0) & (np.arange(len(TO)) % 8 == 0)))[0]
    print("train rays", len(TO), "selected", len(sel_train), flush=True)

    # held-out rays: the lamp-visible masks at the three positions
    Wm, Hm = 256, 128
    sens = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
        "film": {"type": "hdrfilm", "width": Wm, "height": Hm, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    p2 = mi.Point2f(((xx.ravel() + 0.5) / Wm).astype(np.float32), ((yy.ravel() + 0.5) / Hm).astype(np.float32))
    rrm, _ = sens.sample_ray(0., 0., p2, mi.Point2f(0.5, 0.5))
    dm = np.asarray(rrm.d).reshape(-1, 3).astype(np.float64)

    def split(o_local, d, t_lamp):
        idx, mask, count, fallback = ix.select(o_local, d, qc.candidate_k)
        m, k = idx.shape
        cg = centers[idx]; sg = scales[idx]; rg = rotm[idx]; og = opac[idx]
        o_l = torch.einsum("mkj,mkji->mki", o_local[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", d, rg) / sg
        sup = SupportSurface("sigma3", dtype=o_local.dtype)
        t_hit, valid = sup.hit(o_l, d_l); valid = valid & mask
        t_hit = torch.where(valid, t_hit, torch.full_like(t_hit, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        tp = -b / torch.clamp(a, min=1e-30); pp = o_l + tp[..., None] * d_l
        dens = torch.exp(-0.5 * (pp * pp).sum(-1))
        alpha = torch.clamp(og * dens, max=qc.alpha_clamp)
        alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        steps = max(1, min(qc.max_depth, k))
        order = torch.topk(t_hit, steps, dim=1, largest=False, sorted=True).indices
        nv = valid.sum(1)
        res = []
        for i in range(m):
            bt = 1.0; bb = np.zeros(3); ba = np.zeros(3); W = np.zeros(3); lc = np.zeros(3)
            for kk in range(steps):
                if not (kk < nv[i]):
                    continue
                col = order[i, kk]
                a_k = float(alpha[i, col])
                gj = int(idx[i, col])
                t = float(t_hit[i, col])
                e = emis[gj].cpu().numpy().reshape(-1)[:3]
                if gj in lampset:
                    W += bt * a_k * np.ones(3); lc += bt * a_k * e
                else:
                    if t < t_lamp[i]:
                        bb += bt * a_k * e
                    else:
                        ba += bt * a_k * e
                bt *= (1.0 - a_k)
                if bt < 1e-4:
                    break
            res.append((bb, W, ba, lc))
        return res

    rep = {"n_lamp_rows": int(len(lamp_rows)), "regions": {}, "heldout": {}}
    for tag, mask in (("core", tcls[sel_train] == 1), ("edge", tcls[sel_train] == 2),
                      ("ring", tcls[sel_train] == 3)):
        idxs = sel_train[mask]
        if len(idxs) == 0:
            continue
        if tag != "core":
            idxs = idxs[::4]
        o_l = torch.tensor(TO[idxs] - CENTER).double().cuda(); d = torch.tensor(TD[idxs]).double().cuda()
        rs = split(o_l, d, ttl[idxs])
        bb = np.stack([r[0] for r in rs]); W = np.stack([r[1] for r in rs])
        ba = np.stack([r[2] for r in rs]); lc = np.stack([r[3] for r in rs])
        y = TY[idxs]
        Wl = W.mean(-1)
        e_fit = np.where(Wl > 1e-6, lc.mean(-1) / np.maximum(Wl, 1e-9), 0)
        bb_l = bb.mean(-1); ba_l = ba.mean(-1); y_l = y.mean(-1)
        e_ls_with = float((Wl * (y_l - bb_l - ba_l)).sum() / max((Wl * Wl).sum(), 1e-20))
        e_ls_noafter = float((Wl * (y_l - bb_l)).sum() / max((Wl * Wl).sum(), 1e-20))
        rep["regions"][tag] = {"n": int(len(idxs)),
                               "b_before": float(bb_l.mean()), "W": float(Wl.mean()),
                               "b_after": float(ba_l.mean()), "lamp_contrib_fit": float(lc.mean()),
                               "Y": float(y_l.mean()), "e_fit_eff": float(e_fit.mean()),
                               "e_LS_with_after": e_ls_with, "e_LS_no_after": e_ls_noafter}
        print(tag, rep["regions"][tag], flush=True)
    # re-solve e on all training core+edge rays with b_after removed
    idxs = sel_train[(tcls[sel_train] == 1) | (tcls[sel_train] == 2)]
    o_l = torch.tensor(TO[idxs] - CENTER).double().cuda(); d = torch.tensor(TD[idxs]).double().cuda()
    rs = split(o_l, d, ttl[idxs])
    bb = np.stack([r[0] for r in rs]).mean(-1); W = np.stack([r[1] for r in rs]).mean(-1)
    y = TY[idxs].mean(-1)
    e_no = float((W * (y - bb)).sum() / max((W * W).sum(), 1e-20))
    rep["e_no_after_core_edge"] = e_no
    print("e with whichever", e_no, flush=True)
    # held-out: lamp core/edge predictions before/after the intervention
    for name, p in POS.items():
        gtm = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        ygt = lum(gtm).ravel()
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = scene.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3); vis = np.asarray(si.is_valid())
        lamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY + 1e-3) & (np.abs(ph[:, 2] - CZ) <= HZ + 1e-3)
        lmap = lamp.reshape(Hm, Wm).astype(np.uint8)
        core = cv2.erode(lmap, np.ones((5, 5), np.uint8)) > 0
        edge = (lmap > 0) & ~core
        sel = np.nonzero(lamp.ravel())[0][::2]
        o_l = torch.tensor(np.repeat((p - CENTER)[None, :], len(sel), 0)).double().cuda()
        d = torch.tensor(dm[sel]).double().cuda()
        rs = split(o_l, d, np.asarray(si.t)[sel])
        bb = np.stack([r[0] for r in rs]).mean(-1); W = np.stack([r[1] for r in rs]).mean(-1)
        ba = np.stack([r[2] for r in rs]).mean(-1); lc = np.stack([r[3] for r in rs]).mean(-1)
        yg = ygt[sel]
        coref = core.ravel()[sel]; edgef = edge.ravel()[sel]
        e_eff = float((W[:, None] * 0 + lc[:, None]).sum() / max(W.sum(), 1e-12))
        e_no_eff = e_no
        pred_now = bb + lc + ba
        pred_no = bb + W * e_no
        rep["heldout"][name] = {
            "core": {"n": int(coref.sum()), "gt": float(yg[coref].mean()),
                     "pred_now": float(pred_now[coref].mean()),
                     "b_before": float(bb[coref].mean()), "W": float(W[coref].mean()),
                     "b_after": float(ba[coref].mean()), "lamp_fit": float(lc[coref].mean()),
                     "pred_no_after": float(pred_no[coref].mean())},
            "edge": {"n": int(edgef.sum()), "gt": float(yg[edgef].mean()),
                     "pred_now": float(pred_now[edgef].mean()),
                     "pred_no_after": float(pred_no[edgef].mean())}}
        print(name, json.dumps(rep["heldout"][name], indent=1), flush=True)
    json.dump(rep, open(os.path.join(OUT, "lamp_occlusion.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
