"""§5.9 directional shell-kernel verification.

Checks:
  1. PyTorch two-hit recompute of shell kernel output (integer hit IDs/valid/
     keep, float64 alpha/beta/keep/cutoff composition), A path.
  2. Direction kernel J path: same IDs/valid/keep as A, output equals a Torch
     reference using B_k(d_unit) and per-row four coefficients; direction
     normalization (non-unit d gives same result).
  3. Fallback with direction active evaluates the direction model (not A).
  4. Coefficient-hash cache key, A -> A-equal-coeff -> A round trip on kernel
     outputs (IDs exact, raw equality stats), clear_direction restore.
  5. Native render one formal frame (0004, seed 1, 256 spp): A vs A-equal
     coefficients raw/denoised equality and official metrics (per host).
  6. Forward-kernel timing (direction off vs on) on a fixed query.
Outputs results/head_direction_59/checks/kernel_checks59_{host}.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
sys.path.insert(0, r"D:/projPaperNew/tools")
import head_light59 as HL
import head_dir59 as D59


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--nrays", type=int, default=262144)
    ap.add_argument("--outdir", default=HL.OUT)
    ap.add_argument("--render-check", action="store_true")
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
    assert qc.near_min == HL.NEAR_FIRST, qc.near_min
    assert torch.equal(qc.shell_global, torch.arange(qc.n_s, device=qc.shell_global.device)), \
        "shell ids assumed contiguous"
    out = {"host": args.host, "near_min": int(qc.near_min), "n_shell": int(qc.n_s),
           "n_near": int(qc.cen_n.shape[0]), "checks": {}}

    # ---------------- test rays ----------------
    rng = np.random.default_rng(59)
    n = args.nrays
    # origins inside the shell index origin bound (|o| <= 0.6)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    rad = 0.55 * np.cbrt(rng.random(n))
    O = u * rad[:, None]
    D = np.zeros((n, 3), np.float64)
    u1 = rng.random(n)
    # 55% toward points inside the ellipse plane, 15% outside it, 30% random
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
        """Torch reference using kernel hit IDs/valid/keep; C None -> A e_n."""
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
            axes = qc._dir["axes"]
            wdt = float(qc._dir["width"])
            s = torch.tanh(-(du_ @ axes[0:3]) / wdt)
            t = torch.tanh(-(du_ @ axes[3:6]) / wdt)
            B = 0.25 * torch.stack([(1 - s) * (1 - t), (1 - s) * (1 + t),
                                    (1 + s) * (1 - t), (1 + s) * (1 + t)], 1)
            Cg = qc._dir["coef"]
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

    t0 = time.perf_counter()
    outA, auxA = qc.forward(ot, dt, qcfg)
    out["checks"]["forward_A"] = cmp_kernel(outA, ref_compose(ot, dt, auxA["ids"],
                                                              auxA["valid"], auxA["keep"]))
    out["checks"]["forward_A"]["fallback_rays"] = int(auxA["fb"].sum())
    out["checks"]["forward_A"]["n_nonzero"] = int((outA.abs().sum(1) > 0).sum())
    out["checks"]["forward_A"]["n_keep0"] = int((~auxA["keep"]).sum())
    out["checks"]["forward_A"]["n_near_hit"] = int(
        ((auxA["ids"] >= HL.NEAR_FIRST) & auxA["valid"]).sum())
    print("[kc] A", out["checks"]["forward_A"], flush=True)

    # ---------------- direction model J ----------------
    cap = 2.0 * e0.max(0)
    rng_c = np.random.default_rng(5911)
    C_test = rng_c.uniform(0.0, 1.0, (13, 4, 3)) * cap[None, None, :]
    cdir = os.path.join(args.outdir, "checks")
    os.makedirs(cdir, exist_ok=True)
    p_test = os.path.join(cdir, "coeff_test59.npz")
    p_a = os.path.join(cdir, "coeff_Aeq59.npz")
    sha_test = D59.write_coeff(p_test, C_test, "J", el=el)
    C_a = np.repeat(e0[:, None, :], 4, axis=1)
    sha_a = D59.write_coeff(p_a, C_a, "Aeq", el=el)
    info_test = D59.install_dir(env, p_test)
    outJ, auxJ = qc.forward(ot, dt, qcfg)
    out["checks"]["transition_1"] = {
        "key": info_test["key"], "file_sha": info_test["file_sha256"],
        "ids_equal": bool(torch.equal(auxJ["ids"], auxA["ids"])),
        "valid_equal": bool(torch.equal(auxJ["valid"], auxA["valid"])),
        "keep_equal": bool(torch.equal(auxJ["keep"], auxA["keep"])),
        "fb_equal": bool(torch.equal(auxJ["fb"], auxA["fb"])),
        "L_vs_ref": cmp_kernel(outJ, ref_compose(ot, dt, auxJ["ids"], auxJ["valid"],
                                                 auxJ["keep"], C=C_test, dir_mode=True)),
        "L_vs_A_rel_l1": rel_l1(outJ.detach().cpu().numpy(), outA.detach().cpu().numpy()),
        "L_vs_A_maxabs": float((outJ - outA).abs().max().item()),
        "dir_calls": int(qc.dir_calls),
    }
    print("[kc] J", out["checks"]["transition_1"], flush=True)
    # normalization: scale d by 1.7
    ds = dt * 1.7
    outJ_s, auxJ_s = qc.forward(ot, ds, qcfg)
    out["checks"]["direction_normalization"] = {
        "out_rel_l1": rel_l1(outJ_s.detach().cpu().numpy(), outJ.detach().cpu().numpy()),
        "out_maxabs": float((outJ_s - outJ).abs().max().item()),
        "ids_equal": bool(torch.equal(auxJ_s["ids"], auxJ["ids"])),
    }
    outA_s, _ = qc.forward(ot, ds, qcfg)
    out["checks"]["A_direction_scale_invariance"] = {
        "out_rel_l1": rel_l1(outA_s.detach().cpu().numpy(), outA.detach().cpu().numpy())}

    # ---------------- fallback with direction ----------------
    nf = min(256, n)
    sel = np.arange(nf)
    fbm = torch.zeros(n, dtype=torch.bool, device="cuda")
    fbm[torch.as_tensor(sel, device="cuda")] = True
    ids_f, valid_f, out_f = qc._fallback(fbm, ot, dt, auxJ["ids"].clone(),
                                         auxJ["valid"].clone(), outJ.clone(), qcfg)
    oo, dd = ot[sel], dt[sel]
    bf = qc.bf
    c = bf.centers[None].expand(nf, -1, -1)
    t_f, v_f = bf._hit(oo, dd, c, bf.sigma2[None].expand(nf, -1),
                       bf.support2[None].expand(nf, -1))
    t_f = torch.where(v_f, t_f, torch.full_like(t_f, float("inf")))
    top = torch.topk(t_f, 2, dim=1, largest=False, sorted=True).indices
    val_b = v_f.gather(1, top)
    keep_b = qc._keep(oo, dd)
    loc_b = bf.local[top]
    ref_fb_dir = qc._compose_dir(oo, dd, top, val_b, keep_b, loc_b, qcfg)
    ref_fb_A = bf._compose(oo, dd, top, val_b, keep_b, loc_b, qcfg)
    out["checks"]["fallback_dir"] = {
        "n": nf,
        "vs_ref_dir": cmp_kernel(out_f[sel], ref_fb_dir),
        "vs_A_rel_l1": rel_l1(out_f[sel].detach().cpu().numpy(),
                              ref_fb_A.detach().cpu().numpy()),
        "vs_forward_J_on_sel": cmp_kernel(out_f[sel], outJ[sel]),
    }
    print("[kc] fallback", out["checks"]["fallback_dir"], flush=True)

    # ---------------- A->Aeq->A round trip ----------------
    info_a = D59.install_dir(env, p_a)
    outAeq, auxAeq = qc.forward(ot, dt, qcfg)
    out["checks"]["A_equal_coeff_kernel"] = {
        "keys_differ": info_test["key"] != info_a["key"],
        "key_file_match": info_a["key"] == hashlib.sha256(
            np.ascontiguousarray(C_a).tobytes() +
            np.ascontiguousarray(el["f1"]).tobytes() +
            np.ascontiguousarray(el["f2"]).tobytes() +
            str(float(HL.WIDTH)).encode()).hexdigest(),
        "ids_equal": bool(torch.equal(auxAeq["ids"], auxA["ids"])),
        "valid_equal": bool(torch.equal(auxAeq["valid"], auxA["valid"])),
        "keep_equal": bool(torch.equal(auxAeq["keep"], auxA["keep"])),
        "L_rel_l1": rel_l1(outAeq.detach().cpu().numpy(), outA.detach().cpu().numpy()),
        "L_maxabs": float((outAeq - outA).abs().max().item()),
        "bitwise_equal_frac": float((outAeq == outA).double().mean().item()),
        "L_vs_ref": cmp_kernel(outAeq, ref_compose(ot, dt, auxAeq["ids"],
                                                   auxAeq["valid"], auxAeq["keep"],
                                                   dir_mode=True)),
    }
    qc.clear_direction()
    outA2, auxA2 = qc.forward(ot, dt, qcfg)
    out["checks"]["roundtrip_clear"] = {
        "dir_key_after_clear": qc.dir_key,
        "bitwise_equal_out": bool(torch.equal(outA2, outA)),
        "ids_equal": bool(torch.equal(auxA2["ids"], auxA["ids"])),
    }
    print("[kc] Aeq", out["checks"]["A_equal_coeff_kernel"], flush=True)

    # ---------------- timing ----------------
    nt = min(1 << 20, n)
    ot_t, dt_t = ot[:nt], dt[:nt]
    def timed(with_dir, reps=5):
        qc.clear_direction() if not with_dir else D59.install_dir(env, p_test)
        for _ in range(2):
            qc.forward(ot_t, dt_t, qcfg)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(reps):
            qc.forward(ot_t, dt_t, qcfg)
        ev1.record()
        torch.cuda.synchronize()
        return float(ev0.elapsed_time(ev1)) / reps
    t_off = timed(False)
    t_on = timed(True)
    qc.clear_direction()
    out["checks"]["kernel_timing_ms"] = {
        "n_rays": int(nt), "off_ms": t_off, "on_ms": t_on,
        "ratio_on_over_off": t_on / max(t_off, 1e-9)}

    # ---------------- native render one formal frame ----------------
    if args.render_check:
        from pathlib import Path
        box_gen = MitsubaSensorGenerator(
            dm.mi_train_dataset.cameras.to(pipeline.device),
            dm.train_dataparser_outputs.dataparser_scale,
            dm.train_camera_optimizer, filter_type="box")
        stem = "0004"
        stem2j, files = HL.frame_index_map(dm)
        j = stem2j[stem]
        sensor = box_gen(j)
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        # warmup
        _ = render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                             power_of_two=False, seed=999,
                             denoise_no_gbuffer=False, params=pipeline.params)
        torch.cuda.synchronize()
        def render_raw(seed=1):
            raw = render_aggregate(scene, sensor=sensor, spp=256,
                                   spp_per_batch=64, power_of_two=False,
                                   seed=seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            return np.asarray(raw, np.float32)[..., :3]
        qc.clear_direction()
        rawA = render_raw(1)
        info_a = D59.install_dir(env, p_a)
        raw_eq = render_raw(1)
        qc.clear_direction()
        rawA2 = render_raw(1)
        den = mi.OptixDenoiser(input_size=(rawA.shape[1], rawA.shape[0]))
        denA = np.asarray(den(mi.TensorXf(rawA)), np.float32)[..., :3]
        denEq = np.asarray(den(mi.TensorXf(raw_eq)), np.float32)[..., :3]
        batch = dm.cached_train[j]
        H, W = batch["image"].shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        import cv2
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        if "mask" not in batch:
            batch["mask"] = torch.as_tensor((m > 127)[..., None].astype(np.float32),
                                            device=pipeline.device)
        def metrics(img):
            outd = {"rgb": torch.as_tensor(img, dtype=torch.float32,
                                           device=pipeline.device)}
            b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
            met, _ = pipeline.model.get_image_metrics_and_images(outd, b2)
            return {k: float(v) for k, v in met.items()}
        m_eq = metrics(denEq)
        m_A = metrics(denA)
        out["checks"]["native_render"] = {
            "frame": stem, "seed": 1, "spp": 256,
            "dir_key": info_a["key"],
            "raw_rel_l1": rel_l1(raw_eq, rawA),
            "raw_maxabs": float(np.abs(raw_eq - rawA).max()),
            "raw_bitwise_equal_frac": float((raw_eq == rawA).mean()),
            "den_rel_l1": rel_l1(denEq, denA),
            "den_maxabs": float(np.abs(denEq - denA).max()),
            "A_clear_roundtrip_exact": bool(np.array_equal(rawA2, rawA)),
            "A_clear_roundtrip_rel_l1": rel_l1(rawA2, rawA),
            "A_clear_roundtrip_maxabs": float(np.abs(rawA2 - rawA).max()),
            "A_clear_roundtrip_bitwise_frac": float((rawA2 == rawA).mean()),
            "metrics_A": m_A, "metrics_Aeq": m_eq}
        print("[kc] native", {k: out["checks"]["native_render"][k]
                              for k in ("raw_rel_l1", "raw_maxabs",
                                        "raw_bitwise_equal_frac", "den_maxabs",
                                        "A_clear_roundtrip_exact")}, flush=True)
    with open(os.path.join(cdir, f"kernel_checks59_{args.host}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("[kc] DONE", args.host, flush=True)


if __name__ == "__main__":
    main()
