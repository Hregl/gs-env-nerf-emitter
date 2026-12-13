"""§4.19: why is the lamp-core composite weight only 0.139?

Lamp-visible rays from the three held-out positions are evaluated three ways:
  normal:  arm B, normal indexed query (emission 0 vs 1 on the 87 lamp rows);
  lamponly: only the 87 lamp Gaussians (coverage without the rest of the shell);
  allhits:  composite all support hits sorted by depth, no top-k/depth cap.
Also a per-row table for one off-centre lamp-core ray (t, kernel, alpha, T,
T*alpha), and a comparison of the fitted emission, emission=25 and the GT map.

Outputs: results/lightval/weight_map.json, figure_weight.png
"""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch

OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
LAMP_X, HY, HZ, CZ, CZL = -1.98, 0.5, 0.5, 1.3, 0.1
C0 = 0.28209479177387814
STRIDE = 2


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
    from gs_env.query import query_indexed
    from gs_env.support import SupportSurface
    from lightval_scene import scene_dict

    ck = torch.load(os.path.join(OUT, "gs_light_B.pt"), map_location="cpu", weights_only=False)
    c0 = ck["centers"].numpy()
    rows = np.nonzero((np.abs(c0[:, 0] - LAMP_X) < 0.01) & (np.abs(c0[:, 1]) <= HY + 1e-3)
                      & (np.abs(c0[:, 2] - CZL) <= HZ + 1e-3))[0]
    sh0 = ck["sh"].double()

    def build(e, subset=None):
        sh = sh0.clone()
        if e is not None:
            sh[rows] = (e - 0.5) / C0
        if subset is None:
            return GaussianEnv(ck["centers"].double().to("cuda"), ck["scales"].double().to("cuda"),
                               ck["quats"].double().to("cuda"), ck["opacities"].double().to("cuda"), sh.to("cuda"))
        sub = torch.from_numpy(rows).long()
        return GaussianEnv(ck["centers"][sub].double().to("cuda"), ck["scales"][sub].double().to("cuda"),
                           ck["quats"][sub].double().to("cuda"), ck["opacities"][sub].double().to("cuda"),
                           sh[sub].to("cuda"))

    g_act = build(None)
    g0 = build(0.0); g1 = build(1.0)
    g25 = build(25.0)
    gl0 = build(0.0, subset="lamp"); gl1 = build(1.0, subset="lamp")
    ix = AngularIndex(g_act, (0., 0., 0.), 2.2, 0.7, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))

    def q(g, o, d, cfg=qc):
        outs = []
        for st in range(0, len(o), 20000):
            en = min(st + 20000, len(o))
            outs.append(query_indexed(g, o[st:en], d[st:en], ix, cfg=cfg).cpu().numpy())
        return np.concatenate(outs, 0)

    rix = AngularIndex(gl0, (0., 0., 0.), 2.2, 0.7, support="sigma3")
    rqc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                      candidate_k=min(rix.k_bin, max(64, rix.k_req)))

    def ql(g, o, d):
        outs = []
        for st in range(0, len(o), 20000):
            en = min(st + 20000, len(o))
            outs.append(query_indexed(g, o[st:en], d[st:en], rix, cfg=rqc).cpu().numpy())
        return np.concatenate(outs, 0)

    # full-hit compositing (all valid candidates sorted by depth, no cap)
    centers = g_act.centers.double(); scales = g_act.scales.double()
    quats = g_act.quats.double(); opac = g_act.opacities.double()
    rotm = quat_to_matrix(quats)
    lampset = set(rows.tolist())

    def full_hit_W(o, d):
        idx, mask, count, fallback = ix.select(o, d, qc.candidate_k)
        m, k = idx.shape
        cg = centers[idx]; sg = scales[idx]; rg = rotm[idx]; og = opac[idx]
        o_l = torch.einsum("mkj,mkji->mki", o[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", d, rg) / sg
        sup = SupportSurface("sigma3", dtype=o.dtype)
        t_hit, valid = sup.hit(o_l, d_l)
        valid = valid & mask
        t_hit = torch.where(valid, t_hit, torch.full_like(t_hit, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        tp = -b / torch.clamp(a, min=1e-30); p = o_l + tp[..., None] * d_l
        dens = torch.exp(-0.5 * (p * p).sum(-1))
        alpha = torch.clamp(og * dens, max=qc.alpha_clamp)
        alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        W = torch.zeros(m, dtype=o.dtype, device=o.device)
        order = torch.argsort(t_hit, dim=1)
        for i in range(m):
            bt = 1.0
            for kk in range(k):
                col = order[i, kk]
                if not bool(valid[i, col]):
                    continue
                a_k = float(alpha[i, col])
                if int(idx[i, col]) in lampset:
                    W[i] += bt * a_k
                bt *= (1.0 - a_k)
                if bt < 1e-4:
                    break
        return W.cpu().numpy()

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
    rep = {"stride": STRIDE, "n_lamp_rows": int(len(rows)), "positions": {}}
    maps = {}
    for name, p in POS.items():
        gtm = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dall), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dall[:, k].astype(np.float32) for k in range(3)]))
        si = scene.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        lamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY + 1e-3) & (np.abs(ph[:, 2] - CZ) <= HZ + 1e-3)
        lmap = lamp.reshape(Hm, Wm).astype(np.uint8)
        core = cv2.erode(lmap, np.ones((5, 5), np.uint8)) > 0
        edge = (lmap > 0) & ~core
        sel = np.nonzero(lamp.ravel())[0][::STRIDE]
        o = torch.tensor(np.repeat((p - CENTER)[None, :], len(sel), 0)).double().cuda()
        d = torch.tensor(dall[sel]).double().cuda()
        L0 = q(g0, o, d); L1 = q(g1, o, d); Wn = lum(L1 - L0)
        L25 = q(g25, o, d)
        l0 = ql(gl0, o, d); l1 = ql(gl1, o, d); Wl = lum(l1 - l0)
        Wf = full_hit_W(o, d)
        core_flat = np.zeros(Hm * Wm, bool); core_flat[np.nonzero(core.ravel())[0]] = True
        edge_flat = np.zeros(Hm * Wm, bool); edge_flat[np.nonzero(edge.ravel())[0]] = True
        is_core = core_flat[sel]; is_edge = edge_flat[sel]
        ygt = lum(gtm).ravel()[sel]
        entry = {}
        for tag, m in (("core", is_core), ("edge", is_edge)):
            if m.sum() == 0:
                continue
            entry[tag] = {"n": int(m.sum()),
                          "W_normal": float(Wn[m].mean()), "W_lamponly": float(Wl[m].mean()),
                          "W_allhits": float(Wf[m].mean()),
                          "pred_fitted": float(lum(L0 * 0 + q(g_act, o, d)).mean() if False else 0.0),
                          "pred_e25": float(lum(L25[m]).mean() if False else 0.0)}
        # per-ray arrays for the map; recompute fitted prediction for these rays
        Lact = q(g_act, o, d)
        for tag, m in (("core", is_core), ("edge", is_edge)):
            if m.sum() == 0:
                continue
            entry[tag].update({"pred_fitted": float(lum(Lact[m]).mean()),
                               "pred_e25": float(lum(L25[m]).mean()),
                               "gt": float(ygt[m].mean())})
        rep["positions"][name] = entry
        maps[name] = {"sel": sel, "Wn": Wn, "Wl": Wl, "Wf": Wf, "core": is_core, "edge": is_edge}
        print(name, json.dumps(entry, indent=1), flush=True)
    # per-row detail: off-centre core ray (posL toward the face centre)
    p = POS["posL"]; tgt = np.array([LAMP_X, 0.0, CZ], float)
    dv = tgt - p; dv /= np.linalg.norm(dv)
    o_t = torch.tensor((p - CENTER)[None, :]).double().cuda(); d_t = torch.tensor(dv[None, :]).double().cuda()
    idx, mask, count, fallback = ix.select(o_t, d_t, qc.candidate_k)
    m, k = idx.shape
    cg = centers[idx]; sg = scales[idx]; rg = rotm[idx]; og = opac[idx]
    o_l = torch.einsum("mkj,mkji->mki", o_t[:, None, :] - cg, rg) / sg
    d_l = torch.einsum("mj,mkji->mki", d_t, rg) / sg
    sup = SupportSurface("sigma3", dtype=o_t.dtype)
    t_hit, valid = sup.hit(o_l, d_l); valid = valid & mask
    a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
    tp = -b / torch.clamp(a, min=1e-30); pt = o_l + tp[..., None] * d_l
    dens = torch.exp(-0.5 * (pt * pt).sum(-1))
    alpha = torch.clamp(og * dens, max=qc.alpha_clamp); alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
    per = []
    bt = 1.0
    order = torch.argsort(torch.where(valid, t_hit, torch.full_like(t_hit, float("inf"))), dim=1)
    for kk in range(k):
        col = order[0, kk]
        if not bool(valid[0, col]):
            continue
        gj = int(idx[0, col]); tt = float(t_hit[0, col]); aa = float(alpha[0, col]); dd = float(dens[0, col])
        per.append({"row": gj, "is_lamp": gj in lampset, "t": tt, "kernel": dd, "alpha": aa,
                    "T_before": bt, "Talpha": bt * aa})
        bt *= (1.0 - aa)
        if bt < 1e-4:
            break
    rep["per_row_posL_core"] = per
    json.dump(rep, open(os.path.join(OUT, "weight_map.json"), "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5), constrained_layout=True)
    for r, name in enumerate(POS):
        mm = maps[name]
        sel = mm["sel"]; H, W = Hm, Wm
        for c, (key, t) in enumerate((("Wn", "normal query"), ("Wl", "lamp only"), ("Wf", "all hits composited"))):
            img = np.full(H * W, np.nan)
            img[sel] = mm[key]
            ax = axes[r, c]
            pc = ax.imshow(img.reshape(H, W), cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{name} {t}", fontsize=9)
        fig.colorbar(pc, ax=axes[r, 2], shrink=0.8, label="W_lamp")
    fig.suptitle("Lamp composite weight on the visible lamp region", fontsize=11)
    fig.savefig(os.path.join(OUT, "figure_weight.png"), dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
