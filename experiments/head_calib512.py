"""§5.12 near-light calibration integral re-check (seeds 5901/5902).

Recomputes near weights q_frames on the 32 calibration frames with the
current frozen kernel + J near direction binding, compares to archived
§5.9 q_frames, and recomputes near-light RGB integrals for J near coefficients
vs base A coefficients.  Near light is unchanged by shell-only arms.
"""
import json, os, sys
import numpy as np
import torch

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11",
           ROOT + "/Head_5_12", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import cv2
    from pathlib import Path
    import head_light59 as HL
    import head_dir59 as D59
    import paths59
    from head_transport59 import near_weights_torch
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    d = HL.setup_host("gs", HL.LIGHT, attach_nerf=True)
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    Jpath = os.path.join(HL.OUT, "lights", "J.npz")
    info = D59.install_dir(env, Jpath)
    if info["kind"] != "J":
        raise SystemExit("direction kind")
    import split511  # noqa
    sdf = pipeline.sdf_object
    sensor_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    stem2j, files = HL.frame_index_map(dm)
    el = D59.ellipse_from_A(HL.LIGHT)
    Wmat = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
    s_env = float(env.gs_scale)
    N_ORIGIN, N_BAND = 256, 64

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
        return Ogl[sel]

    C_J = np.load(Jpath)["C"].astype(np.float64)
    C_A = np.load(os.path.join(HL.OUT, "fit", "coeff59.npz"))["A"].astype(np.float64)
    out = {"host": "gs", "step": int(d["step"]), "n_origin": N_ORIGIN,
           "n_band": N_BAND, "j_key": info["key"], "seeds": {}}
    for seed in (5901, 5902):
        q_frames = []
        keep_false = 0
        for stem in HL.CALIB:
            j = stem2j[stem]
            idx = int(dm.cached_train[j].get("image_idx", j))
            rot.apply_sdf_scene(scene, idx)
            O = origins_of(j, N_ORIGIN, seed)
            nO = len(O)
            rng = np.random.default_rng([seed, int(j), 1])
            bands_pts = []
            for lo, hi in HL.BANDS:
                u1 = rng.random((nO, N_BAND))
                u2 = rng.random((nO, N_BAND))
                r = np.sqrt(lo * lo + u1 * (hi * hi - lo * lo))
                th = 2 * np.pi * u2
                X = el["a"] * r * np.cos(th)
                Yl = el["b"] * r * np.sin(th)
                Pp = (el["cen"][None, None] + X[..., None] * el["f1"][None, None]
                      + Yl[..., None] * el["f2"][None, None])
                bands_pts.append(Pp)
            points = np.stack(bands_pts, 0)
            Orep, Ptar, D, tgl, ids, band = paths59.band_rays(O, points)
            du = D @ el["u"]
            lo = np.array([HL.BANDS[b][0] for b in band])
            hi = np.array([HL.BANDS[b][1] for b in band])
            area = np.pi * el["a"] * el["b"] * (hi * hi - lo * lo)
            domega = (area / N_BAND) * np.abs(du) / np.maximum(tgl * tgl, 1e-30)
            B = HL.basis(D, el["f1"], el["f2"])
            ntot = len(D)
            Wnear = np.zeros((ntot, 13), np.float64)
            for st in range(0, ntot, 65536):
                en = min(st + 65536, ntot)
                oc = torch.tensor(Orep[st:en], dtype=torch.float64, device="cuda")
                dc = torch.tensor(D[st:en], dtype=torch.float64, device="cuda")
                Lsh, aux = qc.forward(oc, dc, env.gs_cfg)
                keep_false += int((~aux["keep"].bool()).sum().item())
                jn, wn = near_weights_torch(qc, oc, dc, aux["ids"], aux["valid"],
                                            aux["keep"], env.gs_cfg)
                jn = jn.cpu().numpy().astype(np.int64)
                wn = wn.cpu().numpy().astype(np.float64)
                rows = np.arange(en - st)
                for sl in (0, 1):
                    ok = jn[:, sl] >= 0
                    np.add.at(Wnear[st:en], (rows[ok], jn[ok, sl]), wn[ok, sl])
            q = np.einsum("rj,rk->jk", Wnear * domega[:, None], B) / nO
            q_frames.append(q)
        qf = np.stack(q_frames, 0)
        Q = qf.mean(0)
        old = np.load(os.path.join(HL.OUT, "calib",
                                   f"calib59_calib_gs_{seed}.npz"))
        q_old = old["q_frames"]
        q_diff = float(np.abs(qf - q_old).max())
        E_J = np.einsum("jk,jkc->c", Q, C_J)
        E_A = np.einsum("jk,jkc->c", Q, C_A)
        rel = np.abs(E_J - E_A) / np.maximum(np.abs(E_A), 1e-300)
        out["seeds"][str(seed)] = {
            "keep_false_rays": int(keep_false),
            "q_vs_archived_maxabs": q_diff,
            "E_J": E_J.tolist(), "E_A": E_A.tolist(),
            "rel_err_J_vs_A": rel.tolist(), "max_rel_err": float(rel.max()),
            "q_sum": float(Q.sum()),
        }
        print(f"[calib512] {seed} keep_false={keep_false} qdiff={q_diff:.3e} "
              f"max_rel={rel.max():.3e}", flush=True)
    main = out["seeds"]["5901"]; ind = out["seeds"]["5902"]
    out["checks"] = {
        "main_rel_le_1e5": bool(main["max_rel_err"] <= 1e-5),
        "independent_rel_le_1pct": bool(ind["max_rel_err"] <= 0.01),
        "q_reproduce_main_le_1e12": bool(main["q_vs_archived_maxabs"] <= 1e-12),
        "q_reproduce_ind_le_1e12": bool(ind["q_vs_archived_maxabs"] <= 1e-12),
        "near_keep_true_all": bool(main["keep_false_rays"] == 0 and
                                   ind["keep_false_rays"] == 0),
    }
    out["all_ok"] = bool(all(out["checks"].values()))
    with open(ROOT + "/results/head_shared_512/near512.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[calib512] DONE", out["checks"], flush=True)


if __name__ == "__main__":
    main()
