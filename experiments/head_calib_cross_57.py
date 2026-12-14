"""§5.7 calibration: fixed per-mode gains on object-side probes.

32 calibration frames (build56 calib_files), 256 surface origins each
(seed 5703), R1/R2/R3 equal-area lamp bands, nband samples per band,
dOmega = pi*a*b*(r_hi^2-r_lo^2)*|d.u|/(nband*t^2).  For every probe the
native full-ellipse radiance A (GS emitter) and N (NeRF emitter) is
evaluated at the object surface point; the separable fields use the shared
P/D table.  gain_V = sum(w*N) / sum(w*V) per RGB channel, averaged origins
first, then frames and groups.  Gains are computed per host from its own
frozen-object probes and never calibrated on the 16 internal frames.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
CFG_NERF = CFG["nerf"]
LIGHT = r"D:/projPaperNew/results/head_capacity_55/lights/A.pt"
OUT = r"D:/projPaperNew/results/head_cross_57"
TABLE = os.path.join(OUT, "table57.npz")
R56 = r"D:/projPaperNew/results/head_attribution_56"
BANDS = ((0.0, 0.7), (0.7, 0.9), (0.9, 1.0))
SEED_PROBE = 5703
SEED_INDEP = 5704
N_ORIGIN = 256
MODES = ("AA", "NA", "AN", "NN", "K")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--nband", type=int, default=64)
    ap.add_argument("--indep-frames", type=int, default=1)
    ap.add_argument("--frames", default="", help="debug: restrict calibration frames")
    ap.add_argument("--check", action="store_true",
                    help="independent probe check (seed 5704); fixed gains, no recalibration")
    ap.add_argument("--dump-groups", type=int, default=0,
                    help="dump per-frame V/N integrals for this probe seed (no gain update)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import cv2
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    import yaml
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, r"D:/projPaperNew/tools")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    import functools
    import cross57_lib as L

    t = dict(np.load(TABLE))
    el = dict(cen=t["ell_cen"], u=t["ell_u"], f1=t["ell_f1"], f2=t["ell_f2"],
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    xy = t["pos_xy"].astype(np.float64)
    Pm = {"A": L.Marginal(xy, t["PA"]), "N": L.Marginal(xy, t["PN"])}
    om_nodes = -t["dirs"]
    Dm = {"A": L.Marginal(om_nodes, t["DA"], max_dist=2 * np.sin(np.deg2rad(1.5))),
          "N": L.Marginal(om_nodes, t["DN"], max_dist=2 * np.sin(np.deg2rad(1.5)))}

    cfg = yaml.load(open(CFG[args.host], encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG[args.host]).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    dm = pipeline.datamanager
    rot = pipeline.rotater
    sdf = pipeline.sdf_object
    if args.host == "gs":
        from nerfstudio.data.datasets.base_dataset import InputDataset
        InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
        cfg_n = yaml.load(open(CFG_NERF, encoding="utf-8"), Loader=yaml.Loader)
        cfg_n.vis = "none"
        cfg_n.load_dir = Path(CFG_NERF).parent / "nerfstudio_models"
        _, nerf_pipe, _, nstep = eval_setup(None, _config=cfg_n, test_mode="test")
        from emitters.nerf_emitter_op import nerf_emitter_op
        env.set_op(functools.partial(
            nerf_emitter_op, pipeline=nerf_pipe,
            torch_mi2gl_left=nerf_pipe.torch_mi2gl_left,
            scene_scale=nerf_pipe.scene_scale,
            path_guiding=nerf_pipe.path_guiding, rotater=nerf_pipe.rotater))
        print("NeRF light attached", nstep, flush=True)
    orig_gs = VonMisesFisherEmitter.eval

    b56 = json.load(open(os.path.join(R56, "build56.json")))
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    frames = list(zip(b56["calib_files"], b56["calib_groups"]))
    if args.frames:
        keep = {x.strip() for x in args.frames.split(",")}
        frames = [(f, g) for f, g in frames if f[:-4] in keep or f in keep]

    def origins(j, npts, seed):
        sensor = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                        dm.train_dataparser_outputs.dataparser_scale,
                                        dm.train_camera_optimizer, filter_type="box")(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H_, W_ = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(m > 127)
        pos = np.stack([((xs + .5) / W_), ((ys + .5) / H_)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
        tt = np.asarray(pi.t).reshape(-1)
        hit = np.isfinite(tt) & (tt > 0)
        si = sdf.compute_surface_interaction(ray, pi.t)
        sp = np.asarray(si.p).reshape(-1, 3).astype(np.float64)
        sn = np.asarray(si.n).reshape(-1, 3).astype(np.float64)
        sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
        rd = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
        rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
        good = hit & (-(sn * rd).sum(1) > 0.3)
        sp = sp[good]
        s_env = env.gs_scale
        inv = env.world_transform().inverse()
        og = mi.Point3f(mi.Float(sp[:, 0].astype(np.float32)),
                        mi.Float(sp[:, 1].astype(np.float32)),
                        mi.Float(sp[:, 2].astype(np.float32)))
        pc = inv.transform_affine(og)
        Ogl = np.stack([(np.asarray(pc.z) * 2 - 1) * s_env, (np.asarray(pc.x) * 2 - 1) * s_env,
                        (np.asarray(pc.y) * 2 - 1) * s_env], 1).astype(np.float64)
        rng = np.random.default_rng([seed, j])
        sel = rng.choice(len(Ogl), min(npts, len(Ogl)), replace=False)
        return sp[sel], Ogl[sel], idx

    def gl_to_world(P, D):
        s = env.gs_scale
        T = env.world_transform()
        pc = mi.Point3f(mi.Float(((P[:, 1] / s + 1) / 2).astype(np.float32)),
                        mi.Float(((P[:, 2] / s + 1) / 2).astype(np.float32)),
                        mi.Float(((P[:, 0] / s + 1) / 2).astype(np.float32)))
        dc = mi.Vector3f(mi.Float(D[:, 1].astype(np.float32)),
                         mi.Float(D[:, 2].astype(np.float32)),
                         mi.Float(D[:, 0].astype(np.float32)))
        pw = T.transform_affine(pc); dw = T.transform_affine(dc)
        return (np.stack([np.asarray(pw.x), np.asarray(pw.y), np.asarray(pw.z)], 1),
                np.stack([np.asarray(dw.x), np.asarray(dw.y), np.asarray(dw.z)], 1))

    def eval_pair(sp_w, Ogl, D, n, tt):
        pw = sp_w.astype(np.float32)
        dw = gl_to_world(Ogl, D)[1]
        # lamp visibility: the renderer multiplies both lights by the shadow
        # ray; the light-field calibration must use unoccluded probes only.
        ro = mi.Point3f(*[mi.Float((pw[:, i] + 1e-4 * dw[:, i]).astype(np.float32)) for i in range(3)])
        rd = mi.Vector3f(*[mi.Float(dw[:, i].astype(np.float32)) for i in range(3)])
        ray = mi.Ray3f(ro, rd)
        ray.maxt = mi.Float((tt - 2e-4).astype(np.float32))
        occ = np.asarray(scene.ray_test(ray)).astype(bool)
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(mi.Float(pw[:, 0]), mi.Float(pw[:, 1]), mi.Float(pw[:, 2]))
        si.wi = mi.Vector3f(mi.Float((-dw[:, 0]).astype(np.float32)),
                            mi.Float((-dw[:, 1]).astype(np.float32)),
                            mi.Float((-dw[:, 2]).astype(np.float32)))
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(n, np.float32)))
        A = np.asarray(orig_gs(env, si, True), np.float64).reshape(n, 3)
        N = np.asarray(NeRFEmitter.eval(env, si, True), np.float64).reshape(n, 3)
        return A, N, ~occ

    def probe_frame(stem, seed, npts, nband, subset=None):
        j = stem2j[stem]
        sp, O, idx = origins(j, npts, seed)
        if subset is not None:
            sp, O = sp[subset], O[subset]
        rng = np.random.default_rng([seed, j, 1])
        nO = len(O)
        Ps, Ds, Ws, Bs, Ts = [], [], [], [], []
        for b, (lo, hi) in enumerate(BANDS):
            u1 = rng.random((nO, nband)); u2 = rng.random((nO, nband))
            r = np.sqrt(lo * lo + u1 * (hi * hi - lo * lo)); th = 2 * np.pi * u2
            X = el["a"] * r * np.cos(th); Y = el["b"] * r * np.sin(th)
            Pp = (el["cen"][None, None] + X[..., None] * el["f1"][None, None]
                  + Y[..., None] * el["f2"][None, None])
            dd = Pp - O[:, None, :]
            t = np.linalg.norm(dd, axis=-1)
            D = dd / t[..., None]
            du = np.abs(D @ el["u"])
            area = np.pi * el["a"] * el["b"] * (hi * hi - lo * lo)
            w = (area / nband) * du / np.maximum(t * t, 1e-12)
            Ps.append(Pp.reshape(-1, 3)); Ds.append(D.reshape(-1, 3))
            Ws.append(w.reshape(-1)); Bs.append(np.full(nO * nband, b))
            Ts.append(t.reshape(-1))
        Orep = np.concatenate([np.repeat(O, nband, axis=0) for _ in range(3)])
        sprep = np.concatenate([np.repeat(sp, nband, axis=0) for _ in range(3)])
        P = np.concatenate(Ps); D = np.concatenate(Ds); w = np.concatenate(Ws)
        return sprep, Orep, P, D, w, np.concatenate(Bs), np.concatenate(Ts)

    def frame_sums(stem, seed, npts, nband, subset=None):
        if stem.endswith(".exr"):
            stem = stem[:-4]
        sp, O, P, D, w, band, tt = probe_frame(stem, seed, npts, nband, subset)
        A, N, vis = eval_pair(sp, O, D, len(sp), tt)
        # canonical position/direction for the separable fields
        ok, xyn, _ = L.norm_coords(O, D, el)
        om = -D
        pA, pc = Pm["A"](xyn); pN, _ = Pm["N"](xyn)
        dA, dc = Dm["A"](om); dN, _ = Dm["N"](om)
        cov = ok & pc & dc & vis
        fields = {"AA": pA * dA, "NA": pN * dA, "AN": pA * dN, "NN": pN * dN}
        V = {"K": A}
        V.update(fields)
        S = {}
        for k, v in V.items():
            m = cov
            S[k] = {"V": (w[m, None] * v[m]).sum(0), "N": (w[m, None] * N[m]).sum(0),
                    "w": float(w[m].sum()), "n": int(m.sum())}
        S["coverage"] = float(cov.mean())
        S["visible"] = float(vis.mean())
        lumA = np.maximum(A[cov], 0) @ np.array([0.2126, 0.7152, 0.0722])
        lumN = np.maximum(N[cov], 0) @ np.array([0.2126, 0.7152, 0.0722])
        S["A_stats"] = dict(mean=float(lumA.mean()), median=float(np.median(lumA)),
                            p90=float(np.percentile(lumA, 90)), zero=float((lumA <= 1e-9).mean()))
        S["N_stats"] = dict(mean=float(lumN.mean()), median=float(np.median(lumN)),
                            p90=float(np.percentile(lumN, 90)), zero=float((lumN <= 1e-9).mean()))
        S["bands"] = {str(b): float(w[band == b].sum()) for b in range(3)}
        return S

    # calibration
    seed_probe = (args.dump_groups if args.dump_groups else
                  (SEED_INDEP if args.check else SEED_PROBE))
    per_group = {k: {"V": [], "N": []} for k in MODES}
    frame_int = []
    cov = []
    t0 = time.time()
    for stem, g in frames:
        S = frame_sums(stem, seed_probe, N_ORIGIN, args.nband)
        for k in MODES:
            per_group[k]["V"].append(S[k]["V"]); per_group[k]["N"].append(S[k]["N"])
        frame_int.append((stem, float(g), {k: {"V": S[k]["V"].tolist(),
                                               "N": S[k]["N"].tolist(),
                                               "w": S[k]["w"], "n": S[k]["n"]}
                                           for k in MODES}))
        cov.append(S["coverage"])
        print(f"[calib {args.host}] {stem} g={g} cov={S['coverage']:.3f} "
              f"K_N={S['K']['N'].mean():.3f} K_V={S['K']['V'].mean():.3f} "
              f"A={S['A_stats']} N={S['N_stats']}", flush=True)
    groups = sorted(set(float(g) for _, g in frames))
    if args.dump_groups:
        rep = {"host": args.host, "step": int(step), "seed": args.dump_groups,
               "nband": args.nband, "n_origin": N_ORIGIN,
               "frames": [{"file": s_, "group": g_, "modes": d_} for s_, g_, d_ in frame_int],
               "groups": groups, "coverage_mean": float(np.mean(cov)),
               "wall_s": time.time() - t0}
        path = os.path.join(OUT, f"groups57_{args.host}_{args.dump_groups}.json")
        json.dump(rep, open(path, "w"), indent=1)
        print("WROTE", path, flush=True)
        return
    if args.check:
        gz = np.load(os.path.join(OUT, "gains57.npz"))
        gains_chk = {k[len("gain_") + len(args.host) + 1:]: np.asarray(gz[k], np.float64)
                     for k in gz.files if k.startswith(f"gain_{args.host}_")}
        rep = {"host": args.host, "step": int(step), "nband": args.nband,
               "n_origin": N_ORIGIN, "seed": seed_probe,
               "coverage_mean": float(np.mean(cov)),
               "gains_used": {k: v.tolist() for k, v in gains_chk.items()},
               "per_frame": [], "groups": {}, "total": {},
               "wall_s": time.time() - t0}
        for stem, g, d in frame_int:
            row = {"file": stem, "group": g, "modes": {}}
            for k in MODES:
                if k not in gains_chk:
                    continue
                pred = gains_chk[k] * np.asarray(d[k]["V"], np.float64)
                nat = np.asarray(d[k]["N"], np.float64)
                row["modes"][k] = {"pred": pred.tolist(), "native": nat.tolist(),
                                   "rel": (pred / np.where(np.abs(nat) > 1e-12, nat, np.nan)
                                           - 1).tolist()}
            rep["per_frame"].append(row)
        for grp in groups:
            idxs = [i for i, (_, g, _) in enumerate(frame_int) if float(g) == grp]
            gdi = {}
            for k in MODES:
                if k not in gains_chk:
                    continue
                V = np.mean([np.asarray(frame_int[i][2][k]["V"]) for i in idxs], 0)
                N = np.mean([np.asarray(frame_int[i][2][k]["N"]) for i in idxs], 0)
                pred = gains_chk[k] * V
                rel = pred / np.where(np.abs(N) > 1e-12, N, np.nan) - 1
                gdi[k] = {"pred": pred.tolist(), "native": N.tolist(),
                          "rel": rel.tolist(),
                          "abs_rel_max": float(np.nanmax(np.abs(rel)))
                          if np.isfinite(rel).any() else None}
            rep["groups"][str(grp)] = gdi
        for k in MODES:
            if k not in gains_chk:
                continue
            V = np.mean([np.asarray(d[k]["V"]) for _, _, d in frame_int], 0)
            N = np.mean([np.asarray(d[k]["N"]) for _, _, d in frame_int], 0)
            pred = gains_chk[k] * V
            rel = pred / np.where(np.abs(N) > 1e-12, N, np.nan) - 1
            rep["total"][k] = {"pred": pred.tolist(), "native": N.tolist(),
                               "rel": rel.tolist(),
                               "abs_rel_max": float(np.nanmax(np.abs(rel)))
                               if np.isfinite(rel).any() else None}
        path = os.path.join(OUT, f"calib57_{args.host}_check.json")
        json.dump(rep, open(path, "w"), indent=1)
        print("independent probe check:", json.dumps(
            {k: v["abs_rel_max"] for k, v in rep["total"].items()}), flush=True)
        print("WROTE", path, flush=True)
        return
    # mean origins (inside frame_sums), then frames, then groups
    gains = {}
    diag = {}
    for k in MODES:
        gV = []; gN = []
        for grp in groups:
            idxs = [i for i, (_, g) in enumerate(frames) if float(g) == grp]
            gV.append(np.mean([per_group[k]["V"][i] for i in idxs], 0))
            gN.append(np.mean([per_group[k]["N"][i] for i in idxs], 0))
        V = np.mean(gV, 0); N = np.mean(gN, 0)
        gains["gain_{}_{}".format(args.host, k)] = N / np.maximum(V, 1e-300)
        diag[k] = {"V": V.tolist(), "N": N.tolist(),
                   "per_group_rel": (np.array(gV) / np.maximum(V, 1e-300) - 1).tolist()}
    gpath = os.path.join(OUT, "gains57.npz")
    merged = dict(np.load(gpath)) if os.path.exists(gpath) else {}
    merged.update(gains)
    np.savez(gpath, **merged)
    rep = {"host": args.host, "step": int(step), "nband": args.nband,
           "n_origin": N_ORIGIN, "seed": SEED_PROBE, "coverage_mean": float(np.mean(cov)),
           "gains": {k: v.tolist() for k, v in gains.items()},
           "integrals": diag, "wall_s": time.time() - t0}
    json.dump(rep, open(os.path.join(OUT, f"calib57_{args.host}.json"), "w"), indent=1)
    print("gains", {k: np.round(v, 5).tolist() for k, v in gains.items()}, flush=True)
    print("WROTE gains57.npz", flush=True)


if __name__ == "__main__":
    main()
