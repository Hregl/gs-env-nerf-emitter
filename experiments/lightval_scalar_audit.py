"""§4.21: why does the fitted lamp emission drop to ~5-6?

Bind the 87 lamp Gaussians of arm P to one scalar e; on the actual training
rays (stride 8) query e=0 and e=1 to get the non-lamp contribution b_i and the
lamp weight W_i.  Check pred(25) == b + 25 W per ray, recover e=25 by an
unregularised scalar least squares on synthetic targets, then use the real
images to report, per region (lamp core / edge / outside ring / rest), the
count, the signed loss-gradient push at e=25, and the scalar e fitted on that
region alone.

Outputs: results/lightval/scalar_audit.json
"""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch

OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3
C0 = 0.28209479177387814
STRIDE = 8


def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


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

    ck = torch.load(os.path.join(OUT, "gs_light_P.pt"), map_location="cpu", weights_only=False)
    c0 = ck["centers"].numpy()
    rows = np.nonzero((np.abs(c0[:, 0] - LAMP_X) < 0.01) & (np.abs(c0[:, 1]) <= HY + 1e-3)
                      & (np.abs(c0[:, 2] - 0.1) <= HZ + 1e-3))[0]

    def build(e):
        sh = ck["sh"].double().clone()
        sh[rows] = (e - 0.5) / C0
        return GaussianEnv(ck["centers"].double().to("cuda"), ck["scales"].double().to("cuda"),
                           ck["quats"].double().to("cuda"), ck["opacities"].double().to("cuda"), sh.to("cuda"))

    g0, g1, g25 = build(0.0), build(1.0), build(25.0)
    ix = AngularIndex(g25, (0., 0., 0.), 2.2, 0.7, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))

    def query(g, o, d):
        outs = []
        for st in range(0, len(o), 20000):
            en = min(st + 20000, len(o))
            outs.append(query_indexed(g, o[st:en], d[st:en], ix, cfg=qc).cpu().numpy())
        return np.concatenate(outs, 0)

    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    scene = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(CENTER.tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    fx = 256.0 / math.tan(math.radians(55 / 2))
    # collect rays of the 180 training views (stride 8)
    O, D, Y = [], [], []
    for j in range(180):
        C = cams[j]
        f = CENTER - C; f /= np.linalg.norm(f)
        up = np.array([0, 0, 1.0]); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(f, r)
        yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]
        yy = yy.ravel(); xx = xx.ravel()
        x = (xx + .5 - 256) / fx; y = (yy + .5 - 256) / fx
        d = x[:, None] * r[None, :] + y[:, None] * u[None, :] - f[None, :]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        img = exr(os.path.join(OUT, "images", f"{j:04d}.exr"))
        O.append(np.repeat((C - CENTER)[None, :], len(d), 0)); D.append(d); Y.append(img[yy, xx])
    O = np.concatenate(O); D = np.concatenate(D); Y = np.concatenate(Y)
    print("rays", len(O), flush=True)
    # classify with the room
    cls = np.zeros(len(O), np.int8)  # 0 rest, 1 lamp core, 2 lamp edge, 3 ring
    dl = []
    for st in range(0, len(O), 50000):
        en = min(st + 50000, len(O))
        Ow = O[st:en] + CENTER
        rr = mi.Ray3f(mi.Point3f(*[Ow[:, k].astype(np.float32) for k in range(3)]),
                      mi.Vector3f(*[D[st:en, k].astype(np.float32) for k in range(3)]))
        si = scene.ray_intersect(rr)
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        onlamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01)
        dist = np.maximum(np.abs(ph[:, 1]) - HY, np.abs(ph[:, 2] - CZ) - HZ)  # >0 outside
        c = np.zeros(en - st, np.int8)
        c[onlamp & (dist <= -0.10)] = 1
        c[onlamp & (dist > -0.10)] = 2
        c[~onlamp & vis & (np.abs(ph[:, 0] - LAMP_X) < 0.06) & (np.abs(dist) < 0.12)] = 3
        cls[st:en] = c
    for k, nm in enumerate(("rest", "core", "edge", "ring")):
        print(nm, int((cls == k).sum()), flush=True)
    # query b and W for all lamp/edge/ring rays and every 4th rest ray
    sel = np.nonzero((cls > 0) | ((cls == 0) & (np.arange(len(O)) % 4 == 0)))[0]
    Oq = torch.tensor(O[sel]).double().cuda(); Dq = torch.tensor(D[sel]).double().cuda()
    b = query(g0, Oq, Dq); W1 = query(g1, Oq, Dq) - b; P25 = query(g25, Oq, Dq)
    recon = b + 25.0 * W1
    err = np.abs(recon - P25)
    print("recon max", float(err.max()), "mean", float(err.mean()), flush=True)
    y = Y[sel]; cq = cls[sel]
    # synthetic scalar LS on e=25 targets
    W = W1
    num = (W * (recon - b)).sum(); den = (W * W).sum()
    e_syn = float(num / den)
    # real observations
    s = 1.0 / (1e-3 + np.maximum(P25, y))
    grad = (s * np.sign(P25 - y) * W).mean(-1)  # dL/de per ray at e=25
    e_ls = float((W * (y - b)).sum() / max((W * W).sum(), 1e-20))
    rep = {"n_rays": int(len(O)), "n_selected": int(len(sel)),
           "recon_max": float(err.max()), "recon_mean": float(err.mean()),
           "e_synthetic_LS": e_syn, "e_real_all_selected": e_ls,
           "regions": {}}
    for k, nm in (("1", "core"), ("2", "edge"), ("3", "ring"), ("0", "rest")):
        m = cq == int(k)
        if m.sum() == 0:
            continue
        Wr = W[m]; br = b[m]; yr = y[m]
        e_reg = float((Wr * (yr - br)).sum() / max((Wr * Wr).sum(), 1e-20))
        rep["regions"][nm] = {"n": int(m.sum()),
                              "grad_push_at_e25_mean": float(grad[m].mean()),
                              "grad_push_at_e25_sum": float(grad[m].sum()),
                              "e_region_LS": e_reg}
        print(nm, rep["regions"][nm], flush=True)
    json.dump(rep, open(os.path.join(OUT, "scalar_audit.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
