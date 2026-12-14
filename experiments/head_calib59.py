"""§5.9 calibration integrals q[f,j,k] for the four direction basis functions.

Main protocol (RUN_5_9 §3.2):
  * 32 calibration frames per host; 256 valid foreground surface origins per
    frame (seed 5901 main / 5902 independent / internal transfer seed 5901),
    equal-area ring bands [0,.7), [.7,.9), [.9,1], 64 samples per band,
    band-major geometry via paths59.band_rays (verified O+tD=P_target).
  * dOmega = pi a b (r_hi^2-r_lo^2) |D.u| / (n_band * distance_GL^2)
  * q[f,j,k] = mean_origins sum_samples dOmega * w_j * B_k(d)
  * w_j from the deployed shell query (float64 CUDA) with actual shell
    occlusion/extinction/cutoff/keep; B_k = 0.25(1+-s)(1+-t) with
    s=tanh(-(d.f1)/0.15), t=tanh(-(d.f2)/0.15), d unit canonical GL toward lamp.
  * Main integral: complete disk including zeros, no BRDF/host T/visibility.
  * Diagnostics reported separately: du>0 lamp-face positive side ("du_pos"),
    SDF-visibility restricted ("sdf_visible").
Outputs results/head_direction_59/calib/calib59_{stage}_{host}_{seed}.npz/.json
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
sys.path.insert(0, r"D:/projPaperNew/tools")
import head_light59 as HL
import head_dir59 as D59
import cross57_lib as L
import paths59
from head_transport59 import near_weights_torch

N_ORIGIN = 256
N_BAND = 64
OFF = 1e-4
MARGIN = 2e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--stage", required=True, choices=["calib", "check"])
    ap.add_argument("--seed", type=int, default=5901)
    ap.add_argument("--frames", default="", help="comma-separated stems; default stage set")
    ap.add_argument("--lightpath", default=HL.LIGHT)
    ap.add_argument("--outdir", default=HL.OUT)
    ap.add_argument("--nband", type=int, default=N_BAND)
    ap.add_argument("--norig", type=int, default=N_ORIGIN)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    d = HL.setup_host(args.host, args.lightpath, attach_nerf=False)
    pipeline, scene, dm, rot, env = d["pipeline"], d["scene"], d["dm"], d["rot"], d["env"]
    sdf = pipeline.sdf_object
    integ = scene.integrator()
    sampler = mi.load_dict({"type": "independent"})
    assert getattr(integ, "sdf", None) is not None, "integrator SDF missing"
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]
    el = D59.ellipse_from_A(HL.LIGHT)
    fit_el = None
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    qcfg = env.gs_cfg
    s_env = float(env.gs_scale)

    # frame lists
    internal_set = set(HL.FRAMES)
    calib_set = set(HL.CALIB)
    if args.frames:
        frames = [x.strip() for x in args.frames.split(",") if x.strip()]
    elif args.stage == "calib":
        frames = list(HL.CALIB)
    else:
        frames = list(HL.FRAMES)
    for f in frames:
        assert f not in ("") and f in stem2j, f
        if args.stage == "calib":
            assert f in calib_set and f not in internal_set, ("calib frame", f)
        else:
            assert f in internal_set and f not in calib_set, ("internal frame", f)

    sensor_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")

    def origins_of(j, npts, seed):
        sensor = sensor_gen(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H_, W_ = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H_, W_):
            m = cv2.resize(m, (W_, H_), interpolation=cv2.INTER_AREA)
        ys, xs = np.nonzero(m > 127)
        pos = np.stack([((xs + .5) / W_), ((ys + .5) / H_)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                   mi.Point2f(pos[:, 0], pos[:, 1]),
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
        inv = env.world_transform().inverse()
        og = mi.Point3f(mi.Float(sp[:, 0].astype(np.float32)),
                        mi.Float(sp[:, 1].astype(np.float32)),
                        mi.Float(sp[:, 2].astype(np.float32)))
        pc = inv.transform_affine(og)
        Ogl = np.stack([(np.asarray(pc.z) * 2 - 1) * s_env,
                        (np.asarray(pc.x) * 2 - 1) * s_env,
                        (np.asarray(pc.y) * 2 - 1) * s_env], 1).astype(np.float64)
        rng = np.random.default_rng([seed, int(j)])
        sel = rng.choice(len(Ogl), min(npts, len(Ogl)), replace=False)
        return Ogl[sel], sp[sel]

    out = {"host": args.host, "stage": args.stage, "seed": int(args.seed),
           "n_origin": args.norig, "n_band": args.nband, "bands": [list(b) for b in HL.BANDS],
           "origin_rng": "default_rng([seed, j])",
           "band_rng": "default_rng([seed, j, 1])",
           "light_sha256": HL.LIGHT_SHA, "step": int(d["step"]),
           "s_env": s_env, "frames": {}}
    q_frames = []
    q_du_frames = []
    q_vis_frames = []
    q_frames_list = []
    for stem in frames:
        t0 = time.perf_counter()
        j = stem2j[stem]
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        Wmat = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
        O, sp = origins_of(j, args.norig, args.seed)
        nO = len(O)
        rng = np.random.default_rng([args.seed, int(j), 1])
        bands_pts = []
        for lo, hi in HL.BANDS:
            u1 = rng.random((nO, args.nband))
            u2 = rng.random((nO, args.nband))
            r = np.sqrt(lo * lo + u1 * (hi * hi - lo * lo))
            th = 2 * np.pi * u2
            X = el["a"] * r * np.cos(th)
            Yl = el["b"] * r * np.sin(th)
            Pp = (el["cen"][None, None] + X[..., None] * el["f1"][None, None]
                  + Yl[..., None] * el["f2"][None, None])
            bands_pts.append(Pp)
        points = np.stack(bands_pts, 0)  # [3,nO,n_band,3]
        Orep, Ptar, D, tgl, ids, band = paths59.band_rays(O, points)
        geo_err = float(np.abs(Orep + tgl[:, None] * D - Ptar).max())
        assert geo_err <= 1e-10, geo_err
        du = D @ el["u"]
        lo = np.array([HL.BANDS[b][0] for b in band])
        hi = np.array([HL.BANDS[b][1] for b in band])
        area = np.pi * el["a"] * el["b"] * (hi * hi - lo * lo)
        domega = (area / args.nband) * np.abs(du) / np.maximum(tgl * tgl, 1e-30)
        # basis B_k(d), d unit canonical GL toward lamp
        B = HL.basis(D, el["f1"], el["f2"])
        assert np.allclose(B.sum(1), 1, atol=1e-12)
        # near weights via deployed shell query
        ntot = len(D)
        Wnear = np.zeros((ntot, 13), np.float64)
        fb_total = 0
        for st in range(0, ntot, 65536):
            en = min(st + 65536, ntot)
            oc = torch.tensor(Orep[st:en], dtype=torch.float64, device="cuda")
            dc = torch.tensor(D[st:en], dtype=torch.float64, device="cuda")
            Lsh, aux = qc.forward(oc, dc, qcfg)
            fb_total += int(aux["fb"].sum())
            jn, wn = near_weights_torch(qc, oc, dc, aux["ids"], aux["valid"],
                                        aux["keep"], qcfg)
            jn = jn.cpu().numpy().astype(np.int64)
            wn = wn.cpu().numpy().astype(np.float64)
            rows = np.arange(en - st)
            for s in (0, 1):
                ok = jn[:, s] >= 0
                np.add.at(Wnear[st:en], (rows[ok], jn[ok, s]), wn[ok, s])
        # restricted masks
        # SDF visibility: integrate.ray_test with finite probe ray (world frame)
        p_start, dw = HL.gl_to_world(Orep, D, Wmat, s_env)
        p_end = HL.gl_to_world(Ptar, np.zeros_like(Ptar), Wmat, s_env)[0]
        dwn = np.linalg.norm(dw, axis=1)
        dwu = dw / np.maximum(dwn[:, None], 1e-30)
        ro = p_start + OFF * dwu
        rem = np.linalg.norm(p_end - ro, axis=1)
        maxt = rem - MARGIN
        assert maxt.min() > 0, maxt.min()
        ray = mi.Ray3f(
            mi.Point3f(*[mi.Float(np.ascontiguousarray(ro[:, i], np.float32)) for i in range(3)]),
            mi.Vector3f(*[mi.Float(np.ascontiguousarray(dwu[:, i], np.float32)) for i in range(3)]))
        ray.maxt = mi.Float(np.ascontiguousarray(maxt, np.float32))
        occ = np.asarray(integ.ray_test(scene, sampler, ray, depth=0, reparam=False)[0]).astype(bool)
        vis = ~occ
        masks = {"main": np.ones(ntot, bool), "du_pos": du > 0,
                 "sdf_visible": vis}
        qs = {}
        for name, m in masks.items():
            ww = Wnear * (domega * m)[:, None]
            q = np.einsum("rj,rk->jk", ww, B) / nO
            qs[name] = q
        q_main = qs["main"]
        groups = [float(rots[j])]
        q_frames.append(q_main)
        q_du_frames.append(qs["du_pos"])
        q_vis_frames.append(qs["sdf_visible"])
        rec = {"file": stem, "group": float(rots[j]), "n_origin": int(nO),
               "n_rays": int(ntot), "geo_maxabs": geo_err,
               "domega_sum": float(domega.sum()),
               "du_pos_frac": float(masks["du_pos"].mean()),
               "sdf_visible_frac": float(vis.mean()),
               "fallback_rays": int(fb_total),
               "q_sum": float(q_main.sum()),
               "q_du_pos_sum": float(qs["du_pos"].sum()),
               "q_sdf_vis_sum": float(qs["sdf_visible"].sum()),
               "wall_s": float(time.perf_counter() - t0)}
        out["frames"][stem] = rec
        print(f"[calib59 {args.stage} {args.host} s{args.seed}] {stem} g={rots[j]} "
              f"nO={nO} geo={geo_err:.1e} qsum={q_main.sum():.5f} "
              f"du={masks['du_pos'].mean():.3f} vis={vis.mean():.3f} "
              f"fb={fb_total} {rec['wall_s']:.2f}s", flush=True)
    q_frames = np.stack(q_frames, 0)
    q_du = np.stack(q_du_frames, 0)
    q_vis = np.stack(q_vis_frames, 0)
    groups = np.array([out["frames"][s]["group"] for s in frames], np.float64)
    out["group_means"] = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out["group_means"][str(g)] = {
            "q_main": q_frames[m].mean(0).tolist(),
            "q_du_pos": q_du[m].mean(0).tolist(),
            "q_sdf_visible": q_vis[m].mean(0).tolist(),
            "n_frames": int(m.sum())}
    out["mean"] = {"q_main": q_frames.mean(0).tolist(),
                   "q_du_pos": q_du.mean(0).tolist(),
                   "q_sdf_visible": q_vis.mean(0).tolist(),
                   "q_main_sum": float(q_frames.mean(0).sum()),
                   "q_du_pos_sum": float(q_du.mean(0).sum()),
                   "q_sdf_visible_sum": float(q_vis.mean(0).sum())}
    od = os.path.join(args.outdir, "calib")
    os.makedirs(od, exist_ok=True)
    tag = f"calib59_{args.stage}_{args.host}_{args.seed}"
    np.savez_compressed(os.path.join(od, tag + ".npz"),
                        frames=np.array(frames), groups=groups,
                        q_frames=q_frames, q_du_pos_frames=q_du,
                        q_sdf_visible_frames=q_vis)
    with open(os.path.join(od, tag + ".json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[calib59] DONE {args.host} {args.stage} {args.seed} frames={len(frames)} "
          f"qsum={out['mean']['q_main_sum']:.5f}", flush=True)


if __name__ == "__main__":
    main()
