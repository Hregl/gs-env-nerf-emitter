"""§4.17: compare arm A (fixed shell) and B (true lamp-face geometry) with GT.

For each held-out position: total ratio, lamp-region / outside integrals,
lamp centroid angular error, six-normal diffuse irradiance (absolute when GT is
near zero), glossy mirror ratios, and a figure of the GT/A/B incident maps with
the lamp outline and training-camera coverage.

Outputs: results/lightval/compare_AB.json, figure_AB.png
"""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch

OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3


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

    scene = mi.load_dict(scene_dict(
        None, spherical={"type": "spherical",
                         "to_world": mi.ScalarTransform4f.translate(POS["pos0"].tolist()),
                         "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
                         "sampler": {"type": "independent", "sample_count": 1}}))
    W, H = 256, 128
    sensor = mi.load_dict({"type": "spherical",
                           "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
                           "film": {"type": "hdrfilm", "width": W, "height": H,
                                    "pixel_format": "rgb", "rfilter": {"type": "box"}},
                           "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:H, 0:W]
    pos = mi.Point2f(((xx.ravel() + 0.5) / W).astype(np.float32),
                     ((yy.ravel() + 0.5) / H).astype(np.float32))
    rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
    d0 = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)

    # training coverage of the lamp (8x8 cells on the face)
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    gy, gz = np.meshgrid(np.linspace(-HY + 0.05, HY - 0.05, 8),
                         np.linspace(CZ - HZ + 0.05, CZ + HZ - 0.05, 8))
    cells = np.stack([np.full(gy.size, LAMP_X + 0.005), gy.ravel(), gz.ravel()], 1)
    cov = np.zeros(len(cells), int)
    for c in cams[::4]:
        o = np.repeat(c[None, :], len(cells), 0)
        dd = cells - o
        dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        rr = mi.Ray3f(mi.Point3f(*[o[:, k].astype(np.float32) for k in range(3)]),
                      mi.Vector3f(*[dd[:, k].astype(np.float32) for k in range(3)]))
        si = scene.ray_intersect(rr)
        ph = np.asarray(si.p).reshape(-1, 3)
        hit_lamp = (np.asarray(si.is_valid()) & (np.abs(ph[:, 0] - LAMP_X) < 0.01)
                    & (np.abs(ph[:, 1]) <= HY + 1e-3)
                    & (np.abs(ph[:, 2] - CZ) <= HZ + 1e-3))
        cov += hit_lamp.astype(int)

    def cell_of(p):
        iy = np.clip(((p[:, 1] - (CZ - HZ)) / (2 * HZ) * 8).astype(int), 0, 7)
        iz = np.clip(((p[:, 2] - (CZ - HZ)) / (2 * HZ) * 8).astype(int), 0, 7)
        return iy * 8 + iz

    rep = {}
    panels = {}
    dirs = {"px": [1, 0, 0], "nx": [-1, 0, 0], "py": [0, 1, 0],
            "ny": [0, -1, 0], "pz": [0, 0, 1], "nz": [0, 0, -1]}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(d0), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[d0[:, k].astype(np.float32) for k in range(3)]))
        si = scene.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        lampvis = (np.asarray(si.is_valid()) & (np.abs(ph[:, 0] - LAMP_X) < 0.01)
                   & (np.abs(ph[:, 1]) <= HY + 1e-3)
                   & (np.abs(ph[:, 2] - CZ) <= HZ + 1e-3)).reshape(H, W)
        P = np.asarray(si.p).reshape(-1, 3)
        cc = np.zeros(H * W, int)
        cc[lampvis.ravel()] = cov[cell_of(P[lampvis.ravel()])]
        covmap = np.where(lampvis, cc.reshape(H, W), -1)
        yg = lum(gt)
        th = np.pi * ((yy + 0.5) / H)
        w = np.sin(th)
        entry = {"arms": {}}
        panels[name] = {"gt": gt, "lampvis": lampvis, "covmap": covmap}
        for arm in ("A", "B"):
            ck = torch.load(os.path.join(OUT, f"gs_light_{arm}.pt"),
                            map_location="cpu", weights_only=False)
            gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                               ("centers", "scales", "quats", "opacities", "sh")))
            ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
            qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                             fast_topk=True, candidate_k=min(ix.k_bin, max(64, ix.k_req)))
            o = np.repeat((p - CENTER)[None, :], len(d0), 0)
            pred = query_indexed(gs, torch.tensor(o).double().cuda(),
                                 torch.tensor(d0).double().cuda(), ix, cfg=qc).cpu().numpy().reshape(H, W, 3)
            panels[name][arm] = pred
            yp = lum(pred)

            def irr(y, n):
                n = np.asarray(n, float); n /= np.linalg.norm(n)
                c = np.clip(d0 @ n, 0, None).reshape(H, W)
                return float((y * c * w).sum())

            d = {"total_ratio": float(yp.sum() / max(yg.sum(), 1e-9)),
                 "median_abs_rel": float(np.median(np.abs(yp - yg) / np.maximum(yg, 0.02)))}
            for k, v in dirs.items():
                eg, ep = irr(yg, v), irr(yp, v)
                d[f"irr_{k}_ratio"] = float(ep / eg) if eg > 1e-6 else None
                d[f"irr_{k}_pred_abs"] = float(ep)
                d[f"irr_{k}_gt_abs"] = float(eg)
                d[f"irr_{k}_abs_err"] = float(ep - eg)

            def integ(y, msk):
                return float((y * msk * w).sum())

            d["lamp_in_ratio"] = integ(yp, lampvis) / max(integ(yg, lampvis), 1e-9)
            d["outside_ratio"] = integ(yp, ~lampvis) / max(integ(yg, ~lampvis), 1e-9)

            def cen(y):
                m = lampvis
                ww = (y * w)[m]
                if ww.sum() <= 0:
                    return None
                return np.array([(xx[m] * ww).sum() / ww.sum(), (yy[m] * ww).sum() / ww.sum()])

            cg, cp = cen(yg), cen(yp)
            if cg is not None and cp is not None:
                d["lamp_centroid_err_px"] = float(np.linalg.norm(cg - cp))
                d["lamp_centroid_err_deg"] = float(np.linalg.norm(cg - cp) * 360.0 / W)
            else:
                d["lamp_centroid_err_px"] = None
                d["lamp_centroid_err_deg"] = None

            gl = {}
            for k, v in dirs.items():
                n = np.asarray(v, float); n /= np.linalg.norm(n)
                vv = np.array([0.5, 0.3, 0.81]); vv /= np.linalg.norm(vv)
                r = 2 * (n @ vv) * n - vv; r /= np.linalg.norm(r)
                cone = (d0 @ r).reshape(H, W) > math.cos(math.radians(10))
                if cone.sum() == 0:
                    gl[k] = None
                    continue
                Lg = (yg * cone * w).sum() / w[cone].sum()
                Lp = (yp * cone * w).sum() / w[cone].sum()
                gl[k] = {"ratio": float(Lp / Lg) if Lg > 1e-9 else None,
                         "pred_abs": float(Lp), "gt_abs": float(Lg)}
            d["glossy"] = gl
            entry["arms"][arm] = d
            print(name, arm, round(d["total_ratio"], 3), round(d["lamp_in_ratio"], 3),
                  round(d["outside_ratio"], 3), d["lamp_centroid_err_deg"], flush=True)
        rep[name] = entry
    json.dump(rep, open(os.path.join(OUT, "compare_AB.json"), "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(3, 3, figsize=(12, 10.5), constrained_layout=True)
    for r, name in enumerate(POS):
        g = lum(panels[name]["gt"]); A = lum(panels[name]["A"]); B = lum(panels[name]["B"])
        vmax = max(np.percentile(g, 99.5), np.percentile(A, 99.5),
                   np.percentile(B, 99.5), 1.0)
        for c, (im, t) in enumerate(((g, "GT"), (A, "A shell"), (B, "B lamp face"))):
            ax = axes[r, c]
            pc = ax.imshow(np.clip(im, 1e-3, vmax), cmap="magma",
                           norm=LogNorm(vmin=1e-3, vmax=vmax))
            lv = panels[name]["lampvis"]
            ax.contour(lv, levels=[0.5], colors="cyan", linewidths=0.8)
            covm = panels[name]["covmap"]
            ax.contour((covm > 0) & lv, levels=[0.5], colors="lime", linewidths=0.8)
            ax.contour((covm == 0) & lv, levels=[0.5], colors="red", linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{name} {t}", fontsize=9)
        fig.colorbar(pc, ax=axes[r, 2], shrink=0.8, label="incident luminance")
    fig.suptitle("GT / A (fixed shell) / B (true lamp-face geometry); cyan = visible lamp, "
                 "green/red = lamp cells seen/not seen by training cameras", fontsize=10)
    fig.savefig(os.path.join(OUT, "figure_AB.png"), dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
