"""§5.10 Q direction-kernel checks: Q→J→Q, direction reference, constant-A
restore, fallback, empty hits, tangency, cache keys, native render A-eq check.

Uses experiments/head_dir59.write_coeff/install_dir and the original direction
kernel (shell_forward_dir).  Outputs results/head_coverage_510/checks/
kernel_checks510_{host}.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = r"D:/projPaperNew"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/experiments")
sys.path.insert(0, ROOT + "/Head_5_9/Head_5_9")
sys.path.insert(0, ROOT + "/Head_5_10")
sys.path.insert(0, ROOT + "/tools")
import head_light59 as HL
import head_dir59 as D59
import cross57_lib as XL


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--nrays", type=int, default=262144)
    ap.add_argument("--outdir", default=ROOT + "/results/head_coverage_510")
    ap.add_argument("--lightpath", default=HL.LIGHT)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    d = HL.setup_host(args.host, args.lightpath, attach_nerf=False)
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    qcfg = env.gs_cfg
    el = D59.ellipse_from_A(args.lightpath)
    e_all, ck = HL.light_e0(args.lightpath)
    e0 = np.asarray(e_all[HL.NEAR_FIRST:HL.NEAR_FIRST + 13], np.float64)
    Qf = D59.load_coeff(os.path.join(args.outdir, "lights", "Q.npz"))
    Jf = D59.load_coeff(os.path.join(HL.OUT, "lights", "J.npz"))
    lock = json.load(open(os.path.join(args.outdir, "lights510.lock.json")))
    out = {"host": args.host, "near_min": int(qc.near_min), "n_shell": int(qc.n_s),
           "near_n": int(qc.cen_n.shape[0]), "checks": {}}
    if qc.near_min != HL.NEAR_FIRST:
        raise SystemExit("near_min mismatch")

    rng = np.random.default_rng(510)
    n = args.nrays
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    rad = 0.55 * np.cbrt(rng.random(n))
    O = u * rad[:, None]
    D = np.zeros((n, 3), np.float64)
    m1 = int(0.55 * n)
    m2 = int(0.70 * n)
    rr = np.sqrt(rng.random(m1)) * 0.98
    th = 2 * np.pi * rng.random(m1)
    Ptar = (el["cen"][None] + (el["a"] * rr * np.cos(th))[:, None] * el["f1"][None]
            + (el["b"] * rr * np.sin(th))[:, None] * el["f2"][None])
    dd = Ptar - O[:m1]
    D[:m1] = dd / np.linalg.norm(dd, axis=1, keepdims=True)
    rr2 = 1.2 + rng.random(m2 - m1) * 0.6
    th2 = 2 * np.pi * rng.random(m2 - m1)
    Ptar2 = (el["cen"][None] + (el["a"] * rr2 * np.cos(th2))[:, None] * el["f1"][None]
             + (el["b"] * rr2 * np.sin(th2))[:, None] * el["f2"][None])
    dd2 = Ptar2 - O[m1:m2]
    D[m1:m2] = dd2 / np.linalg.norm(dd2, axis=1, keepdims=True)
    Dr = rng.normal(size=(n - m2, 3))
    D[m2:] = Dr / np.linalg.norm(Dr, axis=1, keepdims=True)
    ot = torch.as_tensor(O, dtype=torch.float64, device="cuda")
    dt = torch.as_tensor(D, dtype=torch.float64, device="cuda")

    def ref_compose(o, d, ids, valid, keep, C=None, dir_mode=False):
        m = o.shape[0]
        ids_l = ids.long()
        valid = valid.bool()
        keep = keep.bool()
        a = (d * d).sum(1)
        beta = torch.ones(m, dtype=torch.float64, device=o.device)
        alive = torch.ones(m, dtype=torch.bool, device=o.device)
        L = torch.zeros((m, 3), dtype=torch.float64, device=o.device)
        clamp = float(qcfg.alpha_clamp)
        cutoff = float(qcfg.transmittance_cutoff)
        if dir_mode:
            dn = torch.clamp(d.norm(dim=1, keepdim=True), min=1e-30)
            du_ = d / dn
            F = torch.as_tensor(np.stack([Qf["f1"], Qf["f2"]], 0), dtype=torch.float64,
                                device=o.device)
            wdt = float(Qf["width"])
            s = torch.tanh(-(du_ @ F[0]) / wdt)
            t = torch.tanh(-(du_ @ F[1]) / wdt)
            B = 0.25 * torch.stack([(1 - s) * (1 - t), (1 - s) * (1 + t),
                                    (1 + s) * (1 - t), (1 + s) * (1 + t)], 1)
            Cg = torch.as_tensor(C, dtype=torch.float64, device=o.device)
        for slot in (0, 1):
            gid = ids_l[:, slot]
            ok = valid[:, slot] & (gid >= 0) & alive
            is_near = gid >= HL.NEAR_FIRST
            gidc = torch.where(ok, gid, torch.zeros_like(gid))
            loc_s = gidc.clamp(0, qc.n_s - 1)
            loc_n = (gidc - HL.NEAR_FIRST).clamp(0, qc.cen_n.shape[0] - 1)
            c = torch.where(is_near[:, None], qc.cen_n[loc_n], qc.cen_s[loc_s])
            s2 = torch.where(is_near, qc.sig2_n[loc_n], qc.sig2_s[loc_s])
            op = torch.where(is_near, qc.opac_n[loc_n], qc.opac_s[loc_s])
            v = o - c
            b = (v * d).sum(1)
            tp = -b / torch.clamp(a, min=1e-30)
            pp = v + tp[:, None] * d
            dens = torch.exp(-0.5 * (pp * pp).sum(1) / s2)
            alpha = torch.clamp(op * dens, max=clamp)
            ws = beta * alpha
            ws = torch.where(ok & ((~is_near) | keep), ws, torch.zeros_like(ws))
            e_shell = qc.e_s[loc_s]
            if dir_mode:
                e_near = torch.einsum("mk,mkc->mc", B, Cg[loc_n])
            elif C is None:
                e_near = qc.e_n[loc_n]
            else:
                Ct = torch.as_tensor(C, dtype=torch.float64, device=o.device)
                e_near = Ct[loc_n]
            e_hit = torch.where(is_near[:, None], e_near, e_shell)
            L = L + ws[:, None] * e_hit
            beta_new = beta * torch.where(ok, 1.0 - alpha, torch.ones_like(alpha))
            alive = alive & ~(ok & (beta_new <= cutoff))
            beta = beta_new
        return L

    def cmp_kernel(L, ref):
        Ln = L.detach().cpu().numpy().astype(np.float64)
        rn = ref.detach().cpu().numpy().astype(np.float64)
        return {"rel_l1": rel_l1(Ln, rn), "max_abs": float(np.abs(Ln - rn).max()),
                "sum_abs": float(np.abs(rn).sum())}

    def key_of(C):
        el_ = D59.ellipse_from_A(args.lightpath)
        d_ = D59.load_coeff(os.path.join(args.outdir, "lights", "Q.npz"))
        return hashlib.sha256(np.ascontiguousarray(C).tobytes() +
                              np.ascontiguousarray(el_["f1"]).tobytes() +
                              np.ascontiguousarray(el_["f2"]).tobytes() +
                              str(float(d_["width"])).encode()).hexdigest()

    # A baseline
    qc.clear_direction()
    outA, auxA = qc.forward(ot, dt, qcfg)
    out["checks"]["forward_A_ref"] = cmp_kernel(
        outA, ref_compose(ot, dt, auxA["ids"], auxA["valid"], auxA["keep"]))
    out["checks"]["forward_A_ref"]["fallback_rays"] = int(auxA["fb"].sum())
    out["checks"]["forward_A_ref"]["n_nonzero"] = int((outA.abs().sum(1) > 0).sum())
    out["checks"]["forward_A_ref"]["n_near_hit"] = int(
        ((auxA["ids"] >= HL.NEAR_FIRST) & auxA["valid"]).sum())

    # Q install
    pQ = os.path.join(args.outdir, "lights", "Q.npz")
    infoQ = D59.install_dir(env, pQ)
    outQ, auxQ = qc.forward(ot, dt, qcfg)
    out["checks"]["Q_install"] = {
        "key": infoQ["key"], "kind": infoQ["kind"], "file_sha256": infoQ["file_sha256"],
        "key_matches_lock": infoQ["key"] == lock["lights"]["Q"]["coeff_key"],
        "key_matches_formula": infoQ["key"] == key_of(Qf["C"]),
        "file_matches_lock": infoQ["file_sha256"] == lock["lights"]["Q"]["file_sha256"],
        "ids_equal_A": bool(torch.equal(auxQ["ids"], auxA["ids"])),
        "valid_equal_A": bool(torch.equal(auxQ["valid"], auxA["valid"])),
        "keep_equal_A": bool(torch.equal(auxQ["keep"], auxA["keep"])),
        "fb_equal_A": bool(torch.equal(auxQ["fb"], auxA["fb"])),
        "L_vs_ref_Q": cmp_kernel(outQ, ref_compose(ot, dt, auxQ["ids"], auxQ["valid"],
                                                   auxQ["keep"], C=Qf["C"], dir_mode=True)),
        "L_vs_ref_Jcoeff_on_Qkernel": cmp_kernel(
            outQ, ref_compose(ot, dt, auxQ["ids"], auxQ["valid"], auxQ["keep"],
                              C=Jf["C"], dir_mode=True)),
        "L_vs_A_rel_l1": rel_l1(outQ.detach().cpu().numpy(), outA.detach().cpu().numpy()),
        "L_vs_A_maxabs": float((outQ - outA).abs().max().item()),
        "dir_calls": int(qc.dir_calls),
    }
    print("[kc510] Q", out["checks"]["Q_install"], flush=True)

    # Q -> J
    infoJ = D59.install_dir(env, os.path.join(HL.OUT, "lights", "J.npz"))
    outJ, auxJ = qc.forward(ot, dt, qcfg)
    out["checks"]["transition_Q_to_J"] = {
        "key": infoJ["key"], "key_matches_lock_J":
            infoJ["key"] == lock["J"]["coeff_key"],
        "ids_equal_A": bool(torch.equal(auxJ["ids"], auxA["ids"])),
        "L_vs_ref_J": cmp_kernel(outJ, ref_compose(ot, dt, auxJ["ids"], auxJ["valid"],
                                                   auxJ["keep"], C=Jf["C"], dir_mode=True)),
        "L_vs_ref_Qcoeff_on_Jkernel": cmp_kernel(
            outJ, ref_compose(ot, dt, auxJ["ids"], auxJ["valid"], auxJ["keep"],
                              C=Qf["C"], dir_mode=True)),
        "diff_vs_Q_rel_l1": rel_l1(outJ.detach().cpu().numpy(), outQ.detach().cpu().numpy()),
        "diff_vs_Q_maxabs": float((outJ - outQ).abs().max().item()),
        "Q_and_J_actually_differ": bool(not torch.equal(outJ, outQ)),
    }
    print("[kc510] Q->J", out["checks"]["transition_Q_to_J"], flush=True)

    # J -> Q
    infoQ2 = D59.install_dir(env, pQ)
    outQ2, auxQ2 = qc.forward(ot, dt, qcfg)
    out["checks"]["transition_J_to_Q"] = {
        "key_same": infoQ2["key"] == infoQ["key"],
        "bitwise_equal_first_Q": bool(torch.equal(outQ2, outQ)),
        "maxabs_vs_first_Q": float((outQ2 - outQ).abs().max().item()),
        "ids_equal": bool(torch.equal(auxQ2["ids"], auxA["ids"])),
        "L_vs_ref_Q": cmp_kernel(outQ2, ref_compose(ot, dt, auxQ2["ids"], auxQ2["valid"],
                                                    auxQ2["keep"], C=Qf["C"], dir_mode=True)),
    }
    print("[kc510] J->Q", out["checks"]["transition_J_to_Q"], flush=True)

    # direction normalization reference
    ds = dt * 1.7
    outQs, auxQs = qc.forward(ot, ds, qcfg)
    out["checks"]["direction_normalization"] = {
        "out_rel_l1": rel_l1(outQs.detach().cpu().numpy(), outQ.detach().cpu().numpy()),
        "out_maxabs": float((outQs - outQ).abs().max().item()),
        "ids_equal": bool(torch.equal(auxQs["ids"], auxQ["ids"])),
        "valid_equal": bool(torch.equal(auxQs["valid"], auxQ["valid"])),
    }

    # fallback with direction (Q installed)
    nf = min(256, n)
    sel = np.arange(nf)
    fbm = torch.zeros(n, dtype=torch.bool, device="cuda")
    fbm[torch.as_tensor(sel, device="cuda")] = True
    ids_f, valid_f, out_f = qc._fallback(fbm, ot, dt, auxQ["ids"].clone(),
                                         auxQ["valid"].clone(), outQ.clone(), qcfg)
    oo, dd_ = ot[sel], dt[sel]
    bf = qc.bf
    c = bf.centers[None].expand(nf, -1, -1)
    t_f, v_f = bf._hit(oo, dd_, c, bf.sigma2[None].expand(nf, -1),
                       bf.support2[None].expand(nf, -1))
    t_f = torch.where(v_f, t_f, torch.full_like(t_f, float("inf")))
    top = torch.topk(t_f, 2, dim=1, largest=False, sorted=True).indices
    val_b = v_f.gather(1, top)
    keep_b = qc._keep(oo, dd_)
    loc_b = bf.local[top]
    ref_fb_dir = qc._compose_dir(oo, dd_, top, val_b, keep_b, loc_b, qcfg)
    ref_fb_A = bf._compose(oo, dd_, top, val_b, keep_b, loc_b, qcfg)
    out["checks"]["fallback_dir"] = {
        "n": nf,
        "vs_ref_dir": cmp_kernel(out_f[sel], ref_fb_dir),
        "vs_A_rel_l1": rel_l1(out_f[sel].detach().cpu().numpy(),
                              ref_fb_A.detach().cpu().numpy()),
        "vs_forward_Q_on_sel": cmp_kernel(out_f[sel], outQ[sel]),
    }
    print("[kc510] fallback", out["checks"]["fallback_dir"], flush=True)

    # constant A restore
    C_a = np.repeat(e0[:, None, :], 4, axis=1)
    p_a = os.path.join(args.outdir, "checks", "coeff_Aeq510.npz")
    os.makedirs(os.path.dirname(p_a), exist_ok=True)
    sha_a = D59.write_coeff(p_a, C_a, "Aeq510", el=el)
    info_a = D59.install_dir(env, p_a)
    outAeq, auxAeq = qc.forward(ot, dt, qcfg)
    out["checks"]["constant_A_restore_kernel"] = {
        "key_differs_Q": info_a["key"] != infoQ["key"],
        "key_matches_formula": info_a["key"] == key_of(C_a),
        "ids_equal": bool(torch.equal(auxAeq["ids"], auxA["ids"])),
        "valid_equal": bool(torch.equal(auxAeq["valid"], auxA["valid"])),
        "keep_equal": bool(torch.equal(auxAeq["keep"], auxA["keep"])),
        "L_rel_l1_vs_A": rel_l1(outAeq.detach().cpu().numpy(), outA.detach().cpu().numpy()),
        "L_maxabs_vs_A": float((outAeq - outA).abs().max().item()),
        "bitwise_equal_frac": float((outAeq == outA).double().mean().item()),
        "L_vs_ref": cmp_kernel(outAeq, ref_compose(ot, dt, auxAeq["ids"], auxAeq["valid"],
                                                   auxAeq["keep"], C=C_a, dir_mode=True)),
    }
    qc.clear_direction()
    outA2, auxA2 = qc.forward(ot, dt, qcfg)
    out["checks"]["roundtrip_clear"] = {
        "dir_key_after_clear": qc.dir_key,
        "bitwise_equal_out": bool(torch.equal(outA2, outA)),
        "ids_equal": bool(torch.equal(auxA2["ids"], auxA["ids"])),
    }
    # cache key changes on coefficient change
    C_alt = Qf["C"].copy()
    C_alt[0, 0, 0] += 1.0
    p_alt = os.path.join(args.outdir, "checks", "coeff_alt510.npz")
    D59.write_coeff(p_alt, C_alt, "Q", el=el)
    info_alt = D59.install_dir(env, p_alt)
    out["checks"]["cache_keys"] = {
        "Q_key": infoQ["key"], "J_key": infoJ["key"], "Aeq_key": info_a["key"],
        "alt_key": info_alt["key"],
        "alt_differs_Q": info_alt["key"] != infoQ["key"],
        "dir_key_tracks_install": qc.dir_key == info_alt["key"],
        "kind_Q": info_alt["kind"] == "Q",
    }

    # empty hits and tangency
    ne = 65536
    r_u = rng.normal(size=(ne, 3))
    r_u /= np.linalg.norm(r_u, axis=1, keepdims=True)
    Oe = r_u * (0.55 * np.cbrt(rng.random(ne))[:, None])
    De = rng.normal(size=(ne, 3))
    De /= np.linalg.norm(De, axis=1, keepdims=True)
    oet = torch.as_tensor(Oe, dtype=torch.float64, device="cuda")
    det_ = torch.as_tensor(De, dtype=torch.float64, device="cuda")
    D59.install_dir(env, pQ)
    outQe, auxQe = qc.forward(oet, det_, qcfg)
    qc.clear_direction()
    outAe, auxAe = qc.forward(oet, det_, qcfg)
    empty_mask = ~auxAe["valid"].any(1)
    out["checks"]["empty_hits"] = {
        "n_rays": int(len(Oe)),
        "n_no_valid_hit": int(empty_mask.sum()),
        "no_hit_output_zero_Q": bool((outQe[empty_mask].abs().max().item() == 0.0)
                                     if empty_mask.any() else True),
        "no_hit_output_zero_A": bool((outAe[empty_mask].abs().max().item() == 0.0)
                                     if empty_mask.any() else True),
        "empty_input_shape_ok": bool(qc.forward(ot[:0], dt[:0], qcfg)[0].shape[0] == 0),
    }
    # tangency: rays aimed at ellipse boundary / parallel to plane
    n_t = 4096
    ang = 2 * np.pi * rng.random(n_t)
    Ptan = (el["cen"][None] + el["a"] * np.cos(ang)[:, None] * el["f1"][None]
            + el["b"] * np.sin(ang)[:, None] * el["f2"][None])
    Ot = rng.normal(size=(n_t, 3))
    Ot *= (0.45 / np.linalg.norm(Ot, axis=1, keepdims=True))
    Dt = Ptan - Ot
    Dt /= np.linalg.norm(Dt, axis=1, keepdims=True)
    # parallel rays (du = 0)
    par = rng.normal(size=(n_t, 3))
    par -= (par @ el["u"])[:, None] * el["u"]
    par /= np.linalg.norm(par, axis=1, keepdims=True)
    Dpar = par
    # geometric classification boundary semantics (origin behind lamp plane so t>0)
    O0 = el["cen"][None] - 0.2 * el["u"][None]
    def ray_to(pt):
        v = pt - O0
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    P_lt = el["cen"][None] + (0.999999 * el["a"]) * el["f1"][None]
    P_gt = el["cen"][None] + (1.000001 * el["a"]) * el["f1"][None]
    P_eq = el["cen"][None] + el["a"] * el["f1"][None]
    in_lt, _, _, _ = XL.inside(O0, ray_to(P_lt), el)
    in_gt, _, _, _ = XL.inside(O0, ray_to(P_gt), el)
    in_eq, _, _, _ = XL.inside(O0, ray_to(P_eq), el)
    in_eps, _, _, _ = XL.inside(O0, -ray_to(P_eq), el)  # behind origin (t<0)
    par_in, _, _, _ = XL.inside(el["cen"][None] + np.zeros((1, 3)), Dpar[:1], el)
    o_t = torch.as_tensor(Ot, dtype=torch.float64, device="cuda")
    d_t = torch.as_tensor(Dt, dtype=torch.float64, device="cuda")
    o_p = torch.as_tensor(Ot, dtype=torch.float64, device="cuda")
    d_p = torch.as_tensor(Dpar, dtype=torch.float64, device="cuda")
    D59.install_dir(env, pQ)
    outQt, auxQt = qc.forward(o_t, d_t, qcfg)
    outQt_p, auxQt_p = qc.forward(o_p, d_p, qcfg)
    qc.clear_direction()
    outAt, auxAt = qc.forward(o_t, d_t, qcfg)
    outAt_p, auxAt_p = qc.forward(o_p, d_p, qcfg)
    D59.install_dir(env, pQ)
    out["checks"]["tangent"] = {
        "ellipse_r_lt1_inside_true": bool(in_lt.all()),
        "ellipse_r_gt1_inside_false": bool((~in_gt).all()),
        "ellipse_r_eq1_inside": bool(in_eq.all()),
        "ellipse_behind_origin_t_neg_inside_false": bool((~in_eps).all()),
        "ellipse_parallel_inside_false": bool((~par_in).all()),
        "boundary_rays_finite": bool(torch.isfinite(outQt).all().item()),
        "boundary_ids_equal_A": bool(torch.equal(auxQt["ids"], auxAt["ids"])),
        "boundary_keep_equal_A": bool(torch.equal(auxQt["keep"], auxAt["keep"])),
        "boundary_vs_A_rel_l1": rel_l1(outQt.detach().cpu().numpy(),
                                       outAt.detach().cpu().numpy()),
        "boundary_vs_A_maxabs": float((outQt - outAt).abs().max().item()),
        "parallel_finite": bool(torch.isfinite(outQt_p).all().item()),
        "parallel_ids_equal_A": bool(torch.equal(auxQt_p["ids"], auxAt_p["ids"])),
        "parallel_vs_A_rel_l1": rel_l1(outQt_p.detach().cpu().numpy(),
                                       outAt_p.detach().cpu().numpy()),
        "parallel_vs_A_maxabs": float((outQt_p - outAt_p).abs().max().item()),
    }

    # native render check: A vs A-equal-coeff direction at 64 spp (frame 0004 seed 1)
    try:
        box_gen = MitsubaSensorGenerator(
            dm.mi_train_dataset.cameras.to(pipeline.device),
            dm.train_dataparser_outputs.dataparser_scale,
            dm.train_camera_optimizer, filter_type="box")
        stem2j, files = HL.frame_index_map(dm)
        j = stem2j["0004"]
        sensor = box_gen(j)
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        def render_raw():
            raw = render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                                   power_of_two=False, seed=1, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            return np.asarray(raw, np.float32)[..., :3]
        qc.clear_direction()
        rawA = render_raw()
        D59.install_dir(env, p_a)
        rawEq = render_raw()
        qc.clear_direction()
        rawA2 = render_raw()
        out["checks"]["native_render_64spp"] = {
            "frame": "0004", "seed": 1, "spp": 64,
            "raw_rel_l1": rel_l1(rawEq, rawA),
            "raw_maxabs": float(np.abs(rawEq - rawA).max()),
            "raw_bitwise_equal_frac": float((rawEq == rawA).mean()),
            "A_clear_roundtrip_exact": bool(np.array_equal(rawA2, rawA)),
            "A_clear_roundtrip_maxabs": float(np.abs(rawA2 - rawA).max()),
        }
    except Exception as exc:
        out["checks"]["native_render_64spp"] = {"error": repr(exc)[:300]}
    out["checks"]["all_numeric_pass"] = bool(
        out["checks"]["Q_install"]["L_vs_ref_Q"]["rel_l1"] < 1e-9 and
        out["checks"]["Q_install"]["ids_equal_A"] and
        out["checks"]["Q_install"]["key_matches_lock"] and
        out["checks"]["transition_Q_to_J"]["L_vs_ref_J"]["rel_l1"] < 1e-9 and
        out["checks"]["transition_J_to_Q"]["bitwise_equal_first_Q"] and
        out["checks"]["transition_Q_to_J"]["Q_and_J_actually_differ"] and
        out["checks"]["direction_normalization"]["out_rel_l1"] < 1e-12 and
        out["checks"]["fallback_dir"]["vs_ref_dir"]["rel_l1"] < 1e-9 and
        out["checks"]["constant_A_restore_kernel"]["L_rel_l1_vs_A"] < 1e-9 and
        out["checks"]["roundtrip_clear"]["bitwise_equal_out"] and
        out["checks"]["cache_keys"]["alt_differs_Q"] and
        out["checks"]["empty_hits"]["no_hit_output_zero_Q"] and
        out["checks"]["tangent"]["ellipse_r_lt1_inside_true"] and
        out["checks"]["tangent"]["ellipse_r_gt1_inside_false"] and
        out["checks"]["tangent"]["boundary_rays_finite"] and
        (out["checks"].get("native_render_64spp", {}).get("raw_maxabs", 0.0) <= 1e-6) and
        out["checks"].get("native_render_64spp", {}).get("raw_rel_l1", 1.0) <= 1e-9)
    cdir = os.path.join(args.outdir, "checks")
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, f"kernel_checks510_{args.host}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("[kc510] all_numeric_pass", out["checks"]["all_numeric_pass"], flush=True)


if __name__ == "__main__":
    main()
