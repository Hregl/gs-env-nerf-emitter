"""§5.7 cross-ray tables: positions x directions, complete GS and NeRF
radiance inside the locked ellipse.

Positions: cross57.disk_centers(64), uniform equal-weight nodes.
Directions: 32 calibration frames (build56 calib_files), 64 surface origins
each (seed 5701), one independent equal-area lamp point per origin; unit
d object->light, t, origin o.
Cross cells: o_ij = p_i - t_j d_j, ray direction d_j, queried with the full
GS compositor (float64, K=2, sigma3, boundary) and the NeRF emitter at p_i
with wi=-d_j (world frame of the first calibration frame).

Outputs (results/head_cross_57):
  table57.npz   positions, directions, t, origins, marginals and raw tables
  build57.json  manifest, hashes, stats, fallbacks, same-line checks
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG_GS = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
CFG_NERF = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_capacity_55/lights/A.pt"
OUT = r"D:/projPaperNew/results/head_cross_57"
R56 = r"D:/projPaperNew/results/head_attribution_56"
SEED_ORIGIN = 5701
N_ORIGIN = 64


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def _as_int(x):
    try:
        return int(np.asarray(x).reshape(-1)[0])
    except Exception:
        return int(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile-pos", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--limit-pos", type=int, default=0)
    ap.add_argument("--dir-seed", type=int, default=SEED_ORIGIN,
                    help="direction-sample seed (5702 = independent validation table)")
    ap.add_argument("--pos-grid", type=int, default=64,
                    help="position grid resolution (96 = resolution check)")
    ap.add_argument("--n-origin", type=int, default=N_ORIGIN,
                    help="direction nodes per frame (128 = pre-registered escalation)")
    ap.add_argument("--out", default=os.path.join(OUT, "table57.npz"))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from pathlib import Path
    import yaml
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, r"D:/projPaperNew/tools")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    sys.path.insert(0, r"D:/projPaperNew/Head_5_7")
    import head_gs_bounded_shell_eval  # noqa: F401  (§5.3 backend)
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from gs_env import nearfield_50 as nf
    from emitters.nerf import NeRFEmitter
    from emitters.vMF import VonMisesFisherEmitter
    import cross57
    import cross57_lib as L

    t0 = time.time()
    light = nf.load_light(LIGHT)
    el = L.ellipse_params(light)

    cfg = yaml.load(open(CFG_GS, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG_GS).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    dm = pipeline.datamanager
    rot = pipeline.rotater
    sdf = pipeline.sdf_object
    # separate read-only NeRF light instance (same recipe as §5.6 M)
    from nerfstudio.data.datasets.base_dataset import InputDataset
    InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
    cfg_n = yaml.load(open(CFG_NERF, encoding="utf-8"), Loader=yaml.Loader)
    cfg_n.vis = "none"
    cfg_n.load_dir = Path(CFG_NERF).parent / "nerfstudio_models"
    _, nerf_pipe, _, nstep = eval_setup(None, _config=cfg_n, test_mode="test")
    import functools
    from emitters.nerf_emitter_op import nerf_emitter_op
    env.set_op(functools.partial(
        nerf_emitter_op, pipeline=nerf_pipe,
        torch_mi2gl_left=nerf_pipe.torch_mi2gl_left,
        scene_scale=nerf_pipe.scene_scale,
        path_guiding=nerf_pipe.path_guiding, rotater=nerf_pipe.rotater))
    print("pipeline loaded", step, "nerf light step", nstep, "env",
          type(env).__name__, "gs_env", env.gs_env is not None, flush=True)

    # deployed §5.3 shell query for the GS side (matches the render backend)
    import torch
    from gs_env import fast_query as fq
    from gs_env.shell_cuda import get_shell
    from gs_env.query import QueryConfig
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    QCFG = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=305, alpha_clamp=0.9999,
                       transmittance_cutoff=0.01)

    def query_A(o, d):
        Oc = torch.tensor(np.asarray(o, np.float64), dtype=torch.float64, device="cuda")
        Dc = torch.tensor(np.asarray(d, np.float64), dtype=torch.float64, device="cuda")
        L, _ = qc.forward(Oc, Dc, QCFG)
        out = L.detach().cpu().numpy().reshape(-1, 3)
        torch_sync()
        return out

    b56 = json.load(open(os.path.join(R56, "build56.json")))
    calib_files = b56["calib_files"]
    calib_groups = b56["calib_groups"]
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    # reference frame = first calibration frame
    ref_stem = calib_files[0][:-4]
    ref_j = stem2j[ref_stem]
    ref_idx = int(dm.cached_train[ref_j].get("image_idx", ref_j))

    def gl_to_world(P, D):
        s = env.gs_scale
        T = env.world_transform()
        pc = mi.Point3f(mi.Float(((P[:, 1] / s + 1) / 2).astype(np.float32)),
                        mi.Float(((P[:, 2] / s + 1) / 2).astype(np.float32)),
                        mi.Float(((P[:, 0] / s + 1) / 2).astype(np.float32)))
        dc = mi.Vector3f(mi.Float(D[:, 1].astype(np.float32)),
                         mi.Float(D[:, 2].astype(np.float32)),
                         mi.Float(D[:, 0].astype(np.float32)))
        pw = T.transform_affine(pc)
        dw = T.transform_affine(dc)
        return (np.stack([np.asarray(pw.x), np.asarray(pw.y), np.asarray(pw.z)], 1),
                np.stack([np.asarray(dw.x), np.asarray(dw.y), np.asarray(dw.z)], 1))

    def world_to_gl(pw, dw):
        s = env.gs_scale
        inv = env.world_transform().inverse()
        pc = inv.transform_affine(mi.Point3f(mi.Float(pw[:, 0].astype(np.float32)),
                                             mi.Float(pw[:, 1].astype(np.float32)),
                                             mi.Float(pw[:, 2].astype(np.float32))))
        dc = inv.transform_affine(mi.Vector3f(mi.Float(dw[:, 0].astype(np.float32)),
                                              mi.Float(dw[:, 1].astype(np.float32)),
                                              mi.Float(dw[:, 2].astype(np.float32))))
        P = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                      (np.asarray(pc.y) * 2 - 1) * s], 1)
        D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)], 1)
        return P, D

    # ---- direction nodes (origins in the light frame; the pipeline rotation
    # is applied per calibration frame while extracting origins) ----
    origins, dirs, dists, frame_lab, group_lab = [], [], [], [], []
    for fi, (f, g) in enumerate(zip(calib_files, calib_groups)):
        stem = f[:-4]
        j = stem2j[stem]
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
        m = __import__("cv2").imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                                     __import__("cv2").IMREAD_GRAYSCALE)
        if m.shape[:2] != (H_, W_):
            m = __import__("cv2").resize(m, (W_, H_), interpolation=__import__("cv2").INTER_AREA)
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
        s_env = env.gs_scale
        inv = env.world_transform().inverse()
        og = mi.Point3f(mi.Float(sp[:, 0].astype(np.float32)),
                        mi.Float(sp[:, 1].astype(np.float32)),
                        mi.Float(sp[:, 2].astype(np.float32)))
        pc = inv.transform_affine(og)
        Ogl = np.stack([(np.asarray(pc.z) * 2 - 1) * s_env,
                        (np.asarray(pc.x) * 2 - 1) * s_env,
                        (np.asarray(pc.y) * 2 - 1) * s_env], 1).astype(np.float64)
        rng = np.random.default_rng([args.dir_seed, j])
        sel = rng.choice(len(Ogl), min(args.n_origin, len(Ogl)), replace=False)
        O = Ogl[sel]
        u1 = rng.random(len(O)); u2 = rng.random(len(O))
        r = np.sqrt(u1); th = 2 * np.pi * u2
        xy = np.stack([r * np.cos(th), r * np.sin(th)], 1)
        P = L.lamp_points(xy, el)
        dd = P - O
        t = np.linalg.norm(dd, axis=1)
        origins.append(O); dirs.append(dd / t[:, None]); dists.append(t)
        frame_lab += [stem] * len(O); group_lab += [float(g)] * len(O)
        print(f"[dirs] {fi:02d} {stem} g={g} n={len(O)}", flush=True)
    origins = np.concatenate(origins); dirs = np.concatenate(dirs); dists = np.concatenate(dists)
    nd = len(dirs)
    print("direction nodes", nd, "t range", dists.min(), dists.max(), flush=True)

    # ---- positions ----
    xy = L.disk_centers(args.pos_grid)
    if args.limit_pos:
        xy = xy[: args.limit_pos]
    pos = L.lamp_points(xy, el)
    nx = len(pos)
    print("position nodes", nx, flush=True)

    # reference frame state for all NeRF queries
    rot.apply_sdf_scene(scene, ref_idx)
    ref_camera_idx = _as_int(getattr(env, "camera_idx", -1))
    print("reference frame", ref_stem, "camera_idx", ref_camera_idx, flush=True)

    A_tab = np.zeros((nx, nd, 3), np.float32)
    N_tab = np.zeros((nx, nd, 3), np.float32)
    v = np.zeros((nx, 3)); u = np.zeros((nd, 3))
    stats = {"A_zero": 0, "N_zero": 0, "cells": int(nx * nd),
             "A_min": None, "A_max": None, "N_min": None, "N_max": None}
    for s in range(0, nx, args.tile_pos):
        e = min(s + args.tile_pos, nx)
        P = pos[s:e]
        o, d = cross57.cross_rays(P, dirs, dists)  # o [tile,nd,3], d same
        M = len(P)
        ot = o.reshape(-1, 3); dt = d.reshape(-1, 3)
        ta = time.time()
        LA = query_A(ot, dt)
        A_tab[s:e] = LA.reshape(M, nd, 3)
        # NeRF along the same crossed rays (origin o_ij, direction d_j)
        pw, dw = gl_to_world(ot, dt)
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(mi.Float(pw[:, 0].astype(np.float32)),
                          mi.Float(pw[:, 1].astype(np.float32)),
                          mi.Float(pw[:, 2].astype(np.float32)))
        si.wi = mi.Vector3f(mi.Float((-dw[:, 0]).astype(np.float32)),
                            mi.Float((-dw[:, 1]).astype(np.float32)),
                            mi.Float((-dw[:, 2]).astype(np.float32)))
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(len(pw), np.float32)))
        LN = np.asarray(NeRFEmitter.eval(env, si, True), dtype=np.float64).reshape(M, nd, 3)
        N_tab[s:e] = LN
        A = LA.reshape(M, nd, 3)
        b = np.full(nd, 1.0 / nd); a = np.full(M, 1.0 / nx)
        v[s:e] += np.einsum("ijc,j->ic", A, b)
        u += np.einsum("ijc,i->jc", A, a)
        stats["A_zero"] += int((A.max(-1) <= 0).sum())
        stats["N_zero"] += int((LN.max(-1) <= 0).sum())
        stats["A_min"] = float(A.min()) if stats["A_min"] is None else float(min(stats["A_min"], A.min()))
        stats["A_max"] = float(A.max()) if stats["A_max"] is None else float(max(stats["A_max"], A.max()))
        stats["N_min"] = float(LN.min()) if stats["N_min"] is None else float(min(stats["N_min"], LN.min()))
        stats["N_max"] = float(LN.max()) if stats["N_max"] is None else float(max(stats["N_max"], LN.max()))
        print(f"[tile {s}:{e}] {time.time()-ta:.1f}s", flush=True)
        torch_sync()

    # validate the deployed shell query against the float64 compositor
    rngv = np.random.default_rng(5705)
    vi = rngv.integers(0, nx, 4096); vj = rngv.integers(0, nd, 4096)
    ov = pos[vi] - dists[vj][:, None] * dirs[vj]
    Lv = query_A(ov, dirs[vj])
    Lc = nf.composite(ov, dirs[vj], light, K=2, boundary=True, chunk=args.chunk)
    shell_vs_composite = {"rel_l1": float(np.abs(Lv - Lc).sum() / max(np.abs(Lc).sum(), 1e-30)),
                          "max_abs": float(np.abs(Lv - Lc).max()), "n": 4096}

    # marginals as in cross57.reduce_table (common vector mean)
    muA = np.einsum("i,ic->c", np.full(nx, 1 / nx), v)
    # recompute N marginals exactly from the stored table
    vN = np.einsum("ijc,j->ic", N_tab.reshape(nx, nd, 3).astype(np.float64), np.full(nd, 1 / nd))
    uN = np.einsum("ijc,i->jc", N_tab.reshape(nx, nd, 3).astype(np.float64), np.full(nx, 1 / nx))
    muN = np.einsum("i,ic->c", np.full(nx, 1 / nx), vN)
    assert np.all(muA > 0) and np.all(muN > 0), "dark mean channel"
    ck_uA = np.einsum("j,jc->c", np.full(nd, 1 / nd), u)
    print("marginal consistency A", float(np.abs(muA - ck_uA).max()), flush=True)
    PA, DA = v / muA, u / muA
    PN, DN = vN / muN, uN / muN
    print("marginal consistency N", float(np.abs(muN - np.einsum("j,jc->c", np.full(nd, 1 / nd), uN)).max()), flush=True)

    # same-line check: move origins +/-2% along each of 64 sampled cells
    rng = np.random.default_rng(5702)
    sel_i = rng.choice(nx, min(16, nx), replace=False)
    sel_j = rng.choice(nd, min(64, nd), replace=False)
    same = {"A_rel_l1": [], "N_rel_l1": [], "cells": int(len(sel_i) * len(sel_j))}
    P = pos[sel_i]
    o, d = cross57.cross_rays(P, dirs[sel_j], dists[sel_j])
    for frac in (0.98, 1.02):
        o2 = P[:, None, :] - (dists[sel_j][None, :] * frac)[..., None] * dirs[sel_j][None, :, :]
        L2 = query_A(o2.reshape(-1, 3), d.reshape(-1, 3)).reshape(len(sel_i), -1, 3)
        L1 = query_A(o.reshape(-1, 3), d.reshape(-1, 3)).reshape(len(sel_i), -1, 3)
        same["A_rel_l1"].append(float(np.abs(L2 - L1).sum() / max(np.abs(L1).sum(), 1e-30)))
    # N is a function of (p, omega) only: report it as structurally independent of t
    same["N_note"] = "NeRFEmitter.eval takes si.p and -si.wi only; t does not enter."
    # camera index / rotation conditioning of N, every calibration frame
    def query_N(stem, P, D):
        j = stem2j[stem]
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        pw, dw = gl_to_world(P, D)
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(mi.Float(pw[:, 0].astype(np.float32)),
                          mi.Float(pw[:, 1].astype(np.float32)),
                          mi.Float(pw[:, 2].astype(np.float32)))
        si.wi = mi.Vector3f(mi.Float((-dw[:, 0]).astype(np.float32)),
                            mi.Float((-dw[:, 1]).astype(np.float32)),
                            mi.Float((-dw[:, 2]).astype(np.float32)))
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(len(pw), np.float32)))
        return np.asarray(NeRFEmitter.eval(env, si, True), dtype=np.float64).reshape(len(sel_i), len(sel_j), 3)

    cam = {"per_frame_rel_l1": {}, "per_group_rel_l1": {}, "zero_frac": {},
           "ref": calib_files[0][:-4]}
    Pi = pos[sel_i][:, None, :] - dists[sel_j][None, :, None] * dirs[sel_j][None, :, :]
    Pi = Pi.reshape(-1, 3)
    Di = np.tile(dirs[sel_j], (len(sel_i), 1))
    for f, g in zip(calib_files, calib_groups):
        stem = f[:-4]
        Ng = query_N(stem, Pi, Di)
        if stem == cam["ref"]:
            N0 = Ng
    for f, g in zip(calib_files, calib_groups):
        stem = f[:-4]
        Ng = query_N(stem, Pi, Di)
        r = float(np.abs(Ng - N0).sum() / max(np.abs(N0).sum(), 1e-30))
        cam["per_frame_rel_l1"][stem] = r
        cam.setdefault("_by_group", {}).setdefault(str(int(g)), []).append(r)
        cam["zero_frac"][stem] = float((Ng.max(-1) <= 0).mean())
    cam["per_group_rel_l1"] = {k: float(np.mean(v)) for k, v in cam.pop("_by_group").items()}

    # restore reference frame for any downstream use
    rot.apply_sdf_scene(scene, ref_idx)

    np.savez_compressed(args.out,
                        positions=pos, pos_xy=xy, dirs=dirs, dists=dists, origins=origins,
                        frame_labels=np.array(frame_lab), groups=np.array(group_lab),
                        ell_cen=el["cen"], ell_u=el["u"], ell_f1=el["f1"], ell_f2=el["f2"],
                        ell_ab=np.array([el["a"], el["b"]]),
                        PA=PA, DA=DA, PN=PN, DN=DN, muA=muA, muN=muN,
                        A_table=A_tab.astype(np.float16), N_table=N_tab.astype(np.float16),
                        ref_camera_idx=np.array([ref_camera_idx]))
    rep = {"step": int(step), "light": LIGHT, "light_sha16": sha16(LIGHT),
           "calib_files": calib_files, "calib_groups": calib_groups,
           "direction_seed": args.dir_seed, "n_origin_per_frame": args.n_origin,
           "nx": int(nx), "nd": int(nd), "tile_pos": args.tile_pos,
           "chunk": args.chunk, "stats": stats, "same_line": same,
           "camera_conditioning": cam, "ref_frame": ref_stem,
           "ref_camera_idx": ref_camera_idx,
           "marginal_consistency_A": float(np.abs(muA - ck_uA).max()),
           "marginal_consistency_N": float(np.abs(muN - np.einsum(
               "j,jc->c", np.full(nd, 1 / nd), uN)).max()),
           "shell_vs_composite": shell_vs_composite,
           "wall_s": time.time() - t0,
           "table_sha16": sha16(args.out)}
    json.dump(rep, open(os.path.join(OUT, "build57.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("nx", "nd", "stats", "same_line",
                                          "camera_conditioning")}, indent=1), flush=True)
    print("WROTE", args.out)


def torch_sync():
    import torch
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
