"""JClear validation, calibration re-check and numeric CUDA tests (§5.11).

Separate pure-GS JClear process: builds/loads the isolated extension via
head_jclear511/clear511, checks keep=true bitwise identity, keep=false against
an independent shell-only brute-force top-2, no-valid-near rows, boundary /
tangent / far-origin / tie categories, fallback, J->JClear->J roundtrip,
context binding/restoration, and calibration energy integrals on the 32
calibration frames (seeds 5901 main / 5902 independent, host gs).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")

OUT = ROOT + "/results/head_partition_511"
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"


def setup(cache_dir=None, attach_nerf=False):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import head_light59 as HL
    import head_dir59 as D59
    import head_jclear511 as JC
    import clear511
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    mod, meta = JC.build_jclear(cache_dir=cache_dir)
    d = HL.setup_host("gs", HL.LIGHT, attach_nerf=attach_nerf)
    env = d["env"]
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    Jpath = os.path.join(HL.OUT, "lights", "J.npz")
    info = D59.install_dir(env, Jpath)
    if info["key"] != JKEY:
        raise RuntimeError("J direction key mismatch")
    return {"d": d, "env": env, "qc": qc, "qcfg": env.gs_cfg, "mod": meta,
            "compiled": mod, "jkey": info["key"], "HL": HL, "D59": D59,
            "clear511": clear511, "JC": JC}


def brute_shell_ref(qc, qcfg, ot, dt, mask):
    """Independent shell-only brute-force top-2 + _compose_dir for rows mask."""
    bf = qc.bf
    sh_ids = qc.shell_global
    Ccen = bf.centers[sh_ids]
    Csig = bf.sigma2[sh_ids]
    Csup = bf.support2[sh_ids]
    o = ot[mask]
    d = dt[mask]
    n = len(o)
    ids_ref = torch.zeros((n, 2), dtype=torch.long, device=o.device)
    val_ref = torch.zeros((n, 2), dtype=torch.bool, device=o.device)
    tmin = torch.zeros(n, dtype=torch.float64, device=o.device)
    tsec = torch.zeros(n, dtype=torch.float64, device=o.device)
    CH = 256
    for st in range(0, n, CH):
        en = min(st + CH, n)
        oo = o[st:en]
        dd = d[st:en]
        m = en - st
        cc = Ccen[None].expand(m, -1, -1)
        ss = Csig[None].expand(m, -1)
        sp = Csup[None].expand(m, -1)
        t, v = bf._hit(oo, dd, cc, ss, sp)
        t = torch.where(v, t, torch.full_like(t, float("inf")))
        top = torch.topk(t, 2, dim=1, largest=False, sorted=True).indices
        val = v.gather(1, top)
        ids_ref[st:en] = torch.where(val, sh_ids[top], torch.zeros_like(top))
        val_ref[st:en] = val
        tt = t.gather(1, top)
        tmin[st:en] = tt[:, 0]
        tsec[st:en] = tt[:, 1]
    is_loc = bf.local[ids_ref]
    keep2 = torch.zeros(n, dtype=torch.bool, device=o.device)
    ref = qc._compose_dir(o, d, ids_ref, val_ref, keep2, is_loc, qcfg)
    return ids_ref, val_ref, ref, tmin, tsec


def rel_l1_t(a, b):
    den = b.abs().sum()
    return float((a - b).abs().sum() / den) if float(den) > 0 else 0.0


def validate(cache_dir=None):
    s = setup(cache_dir=cache_dir)
    qc, qcfg, mod, jkey, clear511 = (s["qc"], s["qcfg"], s["compiled"],
                                     s["jkey"], s["clear511"])
    rng = np.random.default_rng(511)
    n = 40000
    O = rng.normal(size=(n, 3))
    O /= np.linalg.norm(O, axis=1, keepdims=True)
    O *= 0.55 * np.cbrt(rng.random(n))[:, None]
    ci = rng.integers(0, 13, n)
    c = qc.cen_n.cpu().numpy()[ci]
    T = c + rng.normal(size=(n, 3)) * 0.015
    # categories / special rows
    n_el = s["env"].world_transform()
    el = s["D59"].ellipse_from_A(s["HL"].LIGHT)
    k = 0
    # 1) aimed outside/tangent/boundary around ellipse
    ang = rng.random(2500) * 2 * np.pi
    rr = np.concatenate([np.ones(800), 1.0 + 1e-7 * rng.normal(size=850),
                         1.0 + 1e-3 * rng.random(850)])
    T[k:k + 2500] = (el["cen"][None] +
                     (el["a"] * rr * np.cos(ang))[:, None] * el["f1"][None] +
                     (el["b"] * rr * np.sin(ang))[:, None] * el["f2"][None])
    k += 2500
    # 2) tangent grazing rays parallel-ish to ellipse plane
    T[k:k + 1000] = el["cen"][None] + rng.normal(size=(1000, 3)) * 0.05
    k += 1000
    # 3) far origins (distance 1.2)
    far = rng.normal(size=(1500, 3))
    far /= np.linalg.norm(far, axis=1, keepdims=True)
    O[k:k + 1500] = far * 1.2
    k += 1500
    D = T - O
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    # inject exact ties using one shell center
    sh_ids = qc.shell_global
    bf = qc.bf
    for j in range(k, k + 200):
        O[j] = bf.centers[sh_ids[0]].cpu().numpy() * 0.5
        T[j] = O[j] + rng.normal(size=3) * 0.01
        D[j] = T[j] - O[j]
        D[j] /= np.linalg.norm(D[j])
    ot = torch.tensor(O, dtype=torch.float64, device="cuda")
    dt = torch.tensor(D, dtype=torch.float64, device="cuda")
    outJ0, auxJ0 = qc.forward(ot, dt, qcfg)
    keep0 = auxJ0["keep"].bool()
    nearh0 = (auxJ0["valid"] & (auxJ0["ids"] >= 4605)).any(1)
    idsJ0 = auxJ0["ids"].clone()
    validJ0 = auxJ0["valid"].clone()
    fbJ0 = auxJ0["fb"].bool()
    # run JClear inside context
    with clear511.jclear(qc, mod, jkey):
        outC, auxC = qc.forward(ot, dt, qcfg)
        torch.cuda.synchronize()
        outC2, auxC2 = qc.forward(ot, dt, qcfg)
        torch.cuda.synchronize()
        repeat_eq = bool(torch.equal(outC, outC2) and torch.equal(auxC["ids"], auxC2["ids"])
                         and torch.equal(auxC["valid"], auxC2["valid"])
                         and torch.equal(auxC["keep"], auxC2["keep"]))
    # context restored -> J bitwise roundtrip
    outJ1, auxJ1 = qc.forward(ot, dt, qcfg)
    torch.cuda.synchronize()
    roundtrip = bool(torch.equal(outJ0, outJ1) and torch.equal(idsJ0, auxJ1["ids"])
                     and torch.equal(validJ0, auxJ1["valid"])
                     and torch.equal(keep0, auxJ1["keep"]))
    # keep=true rows bitwise unchanged
    kt = keep0
    kt_out_max = float((outC[kt] - outJ0[kt]).abs().max().item()) if kt.any() else 0.0
    kt_ids_eq = bool(torch.equal(auxC["ids"][kt], idsJ0[kt]))
    kt_valid_eq = bool(torch.equal(auxC["valid"][kt], validJ0[kt]))
    kt_bitwise = bool(torch.equal(outC[kt], outJ0[kt]))
    # rows with no valid near hit unchanged
    nn = ~nearh0
    nn_bitwise = bool(torch.equal(outC[nn], outJ0[nn]))
    nn_max = float((outC[nn] - outJ0[nn]).abs().max().item()) if nn.any() else 0.0
    nn_ids = bool(torch.equal(auxC["ids"][nn], idsJ0[nn]))
    # keep=false rows vs brute-force shell-only reference
    kf = ~keep0
    ids_ref, val_ref, ref_out, tmin, tsec = brute_shell_ref(qc, qcfg, ot, dt, kf)
    idsK = auxC["ids"][kf]
    valK = auxC["valid"][kf]
    outK = outC[kf]
    ids_eq_ref = bool(torch.equal(idsK, ids_ref))
    val_eq_ref = bool(torch.equal(valK, val_ref))
    out_rel_l1 = rel_l1_t(outK, ref_out)
    out_maxabs = float((outK - ref_out).abs().max().item())
    # categories
    idsJ = idsJ0[kf]
    valJ = validJ0[kf].bool()
    two_near = kf & (validJ0[:, 0] & validJ0[:, 1] &
                     (idsJ0[:, 0] >= 4605) & (idsJ0[:, 1] >= 4605))
    near_shell = kf & (validJ0[:, 0] & validJ0[:, 1] &
                       (idsJ0[:, 0] >= 4605) & (idsJ0[:, 1] < 4605))
    shell_near = kf & (validJ0[:, 0] & validJ0[:, 1] &
                       (idsJ0[:, 0] < 4605) & (idsJ0[:, 1] >= 4605))
    shell_only = kf & (validJ0 & (idsJ0 < 4605)).any(1) & ~(
        validJ0 & (idsJ0 >= 4605)).any(1)
    empty = kf & ~validJ0.any(1)
    # exact hits / boundaries count
    near_any = kf & (validJ0 & (idsJ0 >= 4605)).any(1)
    ties = int((((tmin - tsec).abs() < 1e-12)).sum().item())
    # fallback rows keep=false
    fb_kf = int((fbJ0 & kf).sum().item())
    fb_kf_ids_eq = True
    if fb_kf:
        # test fallback path specifically via qc fallback helper? compare aux ids for fb rows
        fb_kf_ids_eq = bool(torch.equal(auxC["ids"][fbJ0 & kf], ids_ref[fbJ0[kf]]))
    # nested / bad binding checks
    nested_raises = False
    try:
        with clear511.jclear(qc, mod, jkey):
            with clear511.jclear(qc, mod, jkey):
                pass
    except Exception:
        nested_raises = True
    bad_key_raises = False
    try:
        with clear511.jclear(qc, mod, "0" * 64):
            pass
    except Exception:
        bad_key_raises = True
    mod_restored = bool(qc.mod is not mod)
    final_J_eq = bool(torch.equal(qc.forward(ot, dt, qcfg)[0], outJ0))
    rec = {
        "n_rays": n, "keep_true_rows": int(kt.sum()), "keep_false_rows": int(kf.sum()),
        "no_valid_near_rows": int(nn.sum()), "no_valid_near_bitwise": nn_bitwise,
        "no_valid_near_maxabs": nn_max, "no_valid_near_ids_eq": nn_ids,
        "keep_true_maxabs": kt_out_max, "keep_true_bitwise": kt_bitwise,
        "keep_true_ids_eq": kt_ids_eq, "keep_true_valid_eq": kt_valid_eq,
        "keep_false_ids_eq_ref": ids_eq_ref, "keep_false_valid_eq_ref": val_eq_ref,
        "keep_false_output_rel_l1": out_rel_l1, "keep_false_output_maxabs": out_maxabs,
        "categories": {"two_near": int(two_near.sum()),
                       "near_shell": int(near_shell.sum()),
                       "shell_near": int(shell_near.sum()),
                       "shell_only": int(shell_only.sum()),
                       "empty": int(empty.sum()),
                       "near_any_keepfalse": int(near_any.sum()),
                       "ties": ties, "fallback_keepfalse": fb_kf},
        "fallback_keepfalse_ids_eq_ref": bool(fb_kf_ids_eq),
        "roundtrip_J_JClear_J_bitwise": roundtrip,
        "repeat_call_bitwise": repeat_eq,
        "nested_context_rejected": nested_raises,
        "bad_key_rejected": bad_key_raises,
        "module_restored_after_context": mod_restored,
        "post_context_J_bitwise": final_J_eq,
        "fb_rows_total": int(fbJ0.sum()),
    }
    rec["pass"] = bool(kt_out_max == 0.0 and kt_bitwise and kt_ids_eq and kt_valid_eq
                       and nn_bitwise and ids_eq_ref and val_eq_ref
                       and out_rel_l1 <= 1e-9 and roundtrip and repeat_eq
                       and nested_raises and bad_key_raises and mod_restored
                       and final_J_eq)
    with open(os.path.join(OUT, "jclear_validation.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print("[jclear_validation]", json.dumps(rec, indent=1), flush=True)
    return rec


def calibrate(cache_dir=None):
    """Re-run the 32-frame calibration q integrals with the JClear kernel and
    compare JClear energies against A on main/independent populations."""
    s = setup(cache_dir=cache_dir)
    qc, qcfg, mod, jkey, clear511 = (s["qc"], s["qcfg"], s["compiled"],
                                     s["jkey"], s["clear511"])
    import mitsuba as mi
    import cross57_lib as XL  # noqa: F401
    import paths59
    from head_transport59 import near_weights_torch
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    import cv2
    from pathlib import Path

    HL, D59 = s["HL"], s["D59"]
    d = s["d"]
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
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
        return Ogl[sel], sp[sel]

    C_J = np.load(os.path.join(HL.OUT, "lights", "J.npz"))["C"].astype(np.float64)
    C_A = np.load(os.path.join(HL.OUT, "fit", "coeff59.npz"))["A"].astype(np.float64)
    out = {"host": "gs", "step": int(d["step"]), "n_origin": N_ORIGIN,
           "n_band": N_BAND, "seeds": {}}
    for seed in (5901, 5902):
        q_frames = []
        keep_false = 0
        maxdiff_aux = 0.0
        for stem in HL.CALIB:
            j = stem2j[stem]
            idx = int(dm.cached_train[j].get("image_idx", j))
            rot.apply_sdf_scene(scene, idx)
            O, sp = origins_of(j, N_ORIGIN, seed)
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
            with clear511.jclear(qc, mod, jkey):
                for st in range(0, ntot, 65536):
                    en = min(st + 65536, ntot)
                    oc = torch.tensor(Orep[st:en], dtype=torch.float64, device="cuda")
                    dc = torch.tensor(D[st:en], dtype=torch.float64, device="cuda")
                    Lsh, aux = qc.forward(oc, dc, qcfg)
                    keep_false += int((~aux["keep"].bool()).sum().item())
                    jn, wn = near_weights_torch(qc, oc, dc, aux["ids"], aux["valid"],
                                                aux["keep"], qcfg)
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
        # all keep=true -> identical q expected
        q_diff = float(np.abs(qf - q_old).max())
        E_C = np.einsum("jk,jkc->c", Q, C_J)
        E_A = np.einsum("jk,jkc->c", Q, C_A)
        rel = np.abs(E_C - E_A) / np.maximum(np.abs(E_A), 1e-300)
        out["seeds"][str(seed)] = {
            "keep_false_rays": int(keep_false),
            "q_vs_old_J_maxabs": q_diff,
            "E_JClear": E_C.tolist(), "E_A": E_A.tolist(),
            "rel_err": rel.tolist(), "max_rel_err": float(rel.max()),
            "q_sum": float(Q.sum()),
            "q_frames_shape": list(qf.shape),
        }
        print(f"[jclear_calib] seed {seed} keep_false {keep_false} "
              f"qdiff {q_diff:.3e} max_rel_err {rel.max():.3e}", flush=True)
    main = out["seeds"]["5901"]
    ind = out["seeds"]["5902"]
    out["checks"] = {
        "main_le_1e5": bool(main["max_rel_err"] <= 1e-5),
        "independent_le_1pct": bool(ind["max_rel_err"] <= 0.01),
        "calibration_keep_true_all": bool(main["keep_false_rays"] == 0 and
                                          ind["keep_false_rays"] == 0),
    }
    out["all_ok"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "jclear_calib.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("[jclear_calib]", json.dumps(out["checks"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["validate", "calib", "all"])
    ap.add_argument("--jclear-cache", default=OUT + "/jclear_build")
    args = ap.parse_args()
    if args.mode in ("validate", "all"):
        validate(args.jclear_cache)
    if args.mode in ("calib", "all"):
        calibrate(args.jclear_cache)


if __name__ == "__main__":
    main()
