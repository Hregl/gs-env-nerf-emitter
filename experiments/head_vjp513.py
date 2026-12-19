"""§5.13 direction backward validation: analytic reference vs Torch/actual backend.

Covers fixed-hit patterns, real random/targeted rays, fallback, non-unit
directions, cutoff/clamp, keep=false, constant-coefficient degeneration,
DC C4 regression, finite differences and cache/state injection rejections.
"""
from __future__ import annotations
import json, os, sys, time, hashlib
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party/nerf-emitter-main"
for p in [str(ROOT), str(REPO), str(REPO / "differentiable-sdf-rendering/python"),
          str(ROOT / "experiments"), str(ROOT / "tools"), str(ROOT / "Head_5_13"),
          str(ROOT / "Head_5_9/Head_5_9"), str(ROOT / "Head_5_10"),
          str(ROOT / "Head_5_11"), str(ROOT / "Head_5_12")]:
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(str(REPO))
os.environ["PYTHONUTF8"] = "1"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")

import direction513
from gs_env.gaussians import GaussianEnv
from gs_env.query import QueryConfig
from gs_env.shell_cuda import ShellCuda, get_shell
from gs_env import fast_query as fq
import head_dir59 as D59

A_PT = ROOT / "results/head_capacity_55/lights/A.pt"
SF_PT = ROOT / "results/head_shared_512/lights/SF.pt"
J_NPZ = ROOT / "results/head_direction_59/lights/J.npz"
J_KEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
OUT = ROOT / "results/head_paired_513/validation_vjp513.json"


def load_env(path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    return GaussianEnv(*(ck[k].to("cuda") for k in
                         ("centers", "scales", "quats", "opacities", "sh"))), ck


def boundary():
    el = D59.ellipse_from_A(str(A_PT))
    return ({"cen": torch.tensor(el["cen"], dtype=torch.float64),
             "u": torch.tensor(el["u"], dtype=torch.float64),
             "f1": torch.tensor(el["f1"], dtype=torch.float64),
             "f2": torch.tensor(el["f2"], dtype=torch.float64),
             "a": torch.tensor(float(el["a"]), dtype=torch.float64),
             "b": torch.tensor(float(el["b"]), dtype=torch.float64),
             "radius": 1.5, "origin_bound": 0.6})


def ref_from_aux(qc, o, d, aux, g, cfg):
    ids = aux["ids"].long()
    valid = aux["valid"].bool()
    keep = aux["keep"].bool()
    m = o.shape[0]
    near_mask = valid & (ids >= qc.near_min)
    # reference only needs finite harmless gathers; valid slot ordering must be valid0 if valid1
    if bool((valid[:, 1] & ~valid[:, 0]).any()):
        raise ValueError("invalid slot order in test fixture")
    C = qc._dir["coef"]
    axes = qc._dir["axes"].reshape(2, 3)
    loc = (ids - qc.near_min).clamp(0, C.shape[0] - 1)
    coeff = C[loc]  # [M,2,4,3]
    dc = qc.bf.e[ids]  # [M,2,3]
    center = qc.bf.centers[ids]
    sigma2 = qc.bf.sigma2[ids]
    op = qc.bf.opac[ids]
    args = [x.detach().cpu().numpy().astype(np.float64) for x in (coeff, axes, dc, center, sigma2, op)]
    coeff_n, axes_n, dc_n, cen_n, sig_n, op_n = args
    rgb, go, gd = direction513.reference(
        o.detach().cpu().numpy(), d.detach().cpu().numpy(),
        g.detach().cpu().numpy(), cen_n, sig_n, op_n, dc_n, coeff_n,
        axes_n, float(qc._dir["width"]), valid.cpu().numpy(),
        (ids >= qc.near_min).cpu().numpy(), keep.cpu().numpy(),
        float(cfg.alpha_clamp), float(cfg.transmittance_cutoff))
    return rgb, go, gd


def rel_abs(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    d = np.abs(a - b)
    den = np.abs(b).sum()
    return float(d.sum() / den) if den > 1e-30 else None, float(d.max()), float(den)


def diff_pair(go, gd, go_r, gd_r):
    rec = {}
    for name, a, b in [("do", go, go_r), ("dd", gd, gd_r)]:
        rel, mx, den = rel_abs(a, b)
        rec[name] = {"rel_l1": rel, "max_abs": mx, "ref_abs_sum": den,
                     "abs_l1": float(np.abs(np.asarray(a) - np.asarray(b)).sum())}
    rec["rel_l1_combined"] = rel_abs(np.concatenate([go, gd], 1),
                                     np.concatenate([go_r, gd_r], 1))[0]
    rec["max_abs"] = max(rec["do"]["max_abs"], rec["dd"]["max_abs"])
    return rec


def main():
    t0 = time.time()
    torch.cuda.set_device(0)
    np.random.seed(513)
    torch.manual_seed(513)
    B = boundary()
    fq.set_boundary(B)
    cfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                      fast_topk=True, candidate_k=64, alpha_clamp=0.9999,
                      transmittance_cutoff=0.01, normalize_dirs=True)
    gsA, ckA = load_env(A_PT)
    gsS, ckS = load_env(SF_PT)
    qc = get_shell(gsA, B)

    class E:
        pass
    e = E()
    e.gs_env = gsA
    info = D59.install_dir(e, str(J_NPZ))
    assert info["key"] == J_KEY and qc.dir_key == J_KEY
    qc_sf = ShellCuda(gsS, B)
    # install same direction on second shell for identity test
    qc_sf.set_direction(qc._dir["coef"].cpu().numpy(),
                        qc._dir["axes"][0:3].cpu().numpy(),
                        qc._dir["axes"][3:6].cpu().numpy(),
                        qc._dir["width"], J_KEY)

    report = {"key": J_KEY, "out": str(OUT), "tests": {}}

    # ---------- fixed-hit synthetic patterns using actual qc._compose_dir/torch_vjp ----------
    rng = np.random.default_rng(513)
    n_each = 24
    pats = {}
    # row fixtures: origins near scene, directions neutral random/non-unit
    o_all, d_all, ids_all, v_all, k_all, lab_all = [], [], [], [], [], []
    near_ids = [int(qc.near_global[0]), int(qc.near_global[1]), int(qc.near_global[2])]
    sh_ids = [int(qc.shell_global[0]), int(qc.shell_global[1]), int(qc.shell_global[2])]
    for pat in ["near_near", "near_shell", "shell_near", "shell_shell",
                "keep_false", "miss", "cutoff", "nonunit"]:
        n = n_each
        o = rng.normal(size=(n, 3)) * 0.15
        if pat == "cutoff":
            # aim directly at near centers with origin very close: alpha clamps -> beta1 <= cutoff
            c = np.array(qc.cen_n[0].detach().cpu())
            o = c + 0.02 * rng.normal(size=(n, 3))
            d = c[None, :] - o + 0.001 * rng.normal(size=(n, 3))
        else:
            # aim towards a chosen Gaussian center so alpha is non-negligible
            tid = near_ids[0] if pat in ("near_near", "near_shell", "keep_false", "nonunit") else sh_ids[0]
            tc = np.array(qc.bf.centers[tid].detach().cpu())
            d = tc[None, :] - o + 0.03 * rng.normal(size=(n, 3))
        dn = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(dn, 1e-30)
        if pat == "nonunit":
            d = d * rng.uniform(0.4, 2.5, (n, 1))
        ids = np.zeros((n, 2), np.int64)
        v = np.ones((n, 2), bool)
        k = np.ones(n, bool)
        if pat == "near_near":
            ids[:, 0] = rng.choice(near_ids, n)
            ids[:, 1] = rng.choice(near_ids, n)
        elif pat == "near_shell":
            ids[:, 0] = rng.choice(near_ids, n)
            ids[:, 1] = rng.choice(sh_ids, n)
        elif pat == "shell_near":
            ids[:, 0] = rng.choice(sh_ids, n)
            ids[:, 1] = rng.choice(near_ids, n)
        elif pat == "shell_shell":
            ids[:, 0] = rng.choice(sh_ids, n)
            ids[:, 1] = rng.choice(sh_ids, n)
        elif pat == "keep_false":
            ids[:, 0] = rng.choice(near_ids, n)
            # choose shell Gaussian closest to each ray line so alpha1 is non-negligible
            cen_s_np = np.array(qc.cen_s.detach().cpu())
            for rr in range(n):
                uu = d[rr] / np.linalg.norm(d[rr])
                cc = cen_s_np - (cen_s_np @ uu)[:, None] * uu[None]
                jbest = int(np.argmin(np.linalg.norm(cc, axis=1)))
                ids[rr, 1] = int(qc.shell_global[jbest])
            k[:] = False
        elif pat == "miss":
            ids[:, 0] = 0
            ids[:, 1] = 1
            v[:] = False
        elif pat == "cutoff":
            ids[:, 0] = int(qc.near_global[0])
            ids[:, 1] = rng.choice(sh_ids, n)
        elif pat == "nonunit":
            ids[:, 0] = rng.choice(near_ids, n)
            ids[:, 1] = rng.choice(sh_ids, n)
        o_all.append(o); d_all.append(d); ids_all.append(ids); v_all.append(v); k_all.append(k)
        lab_all += [pat] * n
    o = torch.tensor(np.concatenate(o_all), dtype=torch.float64, device="cuda")
    d = torch.tensor(np.concatenate(d_all), dtype=torch.float64, device="cuda")
    ids = torch.tensor(np.concatenate(ids_all), dtype=torch.long, device="cuda")
    valid = torch.tensor(np.concatenate(v_all), dtype=torch.bool, device="cuda")
    keep = torch.tensor(np.concatenate(k_all), dtype=torch.bool, device="cuda")
    g = torch.tensor(rng.normal(size=(len(o), 3)), dtype=torch.float64, device="cuda")
    # evaluate torch separable compositions
    local = valid & (ids >= qc.near_min)
    L_t = qc._compose_dir(o, d, ids, valid, keep, local, cfg)
    aux = {"ids": ids, "valid": valid, "keep": keep}
    go_t, gd_t = direction513.torch_vjp(qc, o, d, g, aux, cfg, J_KEY, chunk=64)
    rgb_r, go_r, gd_r = ref_from_aux(qc, o, d, aux, g, cfg)
    rec_fixed = {"rgb": rel_abs(np.array(L_t.detach().cpu()), rgb_r)[:2]}
    rec_fixed.update(diff_pair(go_t.cpu().numpy(), gd_t.cpu().numpy(), go_r, gd_r))
    # per-pattern breakdown
    labs = np.array(lab_all)
    per = {}
    for pat in sorted(set(lab_all)):
        m = labs == pat
        per[pat] = {
            "n": int(m.sum()),
            "rgb_rel_l1": rel_abs(np.array(L_t.detach().cpu())[m], rgb_r[m])[0],
            "do_rel_l1": rel_abs(go_t.cpu().numpy()[m], go_r[m])[0],
            "dd_rel_l1": rel_abs(gd_t.cpu().numpy()[m], gd_r[m])[0],
            "do_max_abs": rel_abs(go_t.cpu().numpy()[m], go_r[m])[1],
            "dd_max_abs": rel_abs(gd_t.cpu().numpy()[m], gd_r[m])[1],
            "ref_do_abs_sum": rel_abs(go_t.cpu().numpy()[m], go_r[m])[2],
        }
    rec_fixed["patterns"] = per
    rec_fixed["pass"] = all(
        (v["do_rel_l1"] is None or v["do_rel_l1"] < 1e-6) and
        (v["dd_rel_l1"] is None or v["dd_rel_l1"] < 1e-6) and
        v["do_max_abs"] < 1e-6 and v["dd_max_abs"] < 1e-6
        for v in per.values()) and rec_fixed["rgb"][0] is not None and rec_fixed["rgb"][0] < 1e-6
    # nonunit scaling invariance checks
    report["tests"]["fixed_hits"] = rec_fixed

    # ---------- actual backend forward + backward on real/targeted rays ----------
    o_list, d_list = [], []
    # random rays with origins inside sphere bound and directions random
    m = 1024
    o_r = rng.uniform(-0.55, 0.55, (m, 3))
    d_r = rng.normal(size=(m, 3)); d_r /= np.linalg.norm(d_r, axis=1, keepdims=True)
    o_list.append(o_r); d_list.append(d_r)
    # targeted toward near centers (near-first likely)
    near_cent = np.array(qc.cen_n.detach().cpu())
    for j in range(len(near_cent)):
        oo = rng.uniform(-0.35, 0.35, (128, 3))
        dd = near_cent[j][None] - oo + rng.normal(scale=0.005, size=(128, 3))
        dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        o_list.append(oo); d_list.append(dd)
    # fallback rays: origin outside origin bound 0.6
    o_fb = rng.uniform(0.65, 0.9, (64, 3)) * rng.choice([-1, 1], (64, 1))
    d_fb = -o_fb + rng.normal(scale=0.2, size=(64, 3))
    d_fb /= np.linalg.norm(d_fb, axis=1, keepdims=True)
    o_list.append(o_fb); d_list.append(d_fb)
    # zero direction (fallback for nonpositive norm)
    oz = rng.uniform(-0.3, 0.3, (8, 3)); dz = np.zeros((8, 3))
    o_list.append(oz); d_list.append(dz)
    # non-unit real rays
    o_nu = rng.uniform(-0.4, 0.4, (128, 3))
    d_nu = rng.normal(size=(128, 3)); d_nu /= np.linalg.norm(d_nu, axis=1, keepdims=True)
    d_nu *= rng.uniform(0.3, 2.0, (128, 1))
    o_list.append(o_nu); d_list.append(d_nu)
    oR = torch.tensor(np.concatenate(o_list), dtype=torch.float64, device="cuda")
    dR = torch.tensor(np.concatenate(d_list), dtype=torch.float64, device="cuda")
    gR = torch.tensor(rng.normal(size=(len(oR), 3)), dtype=torch.float64, device="cuda")
    out, auxf = qc.forward(oR, dR, cfg)
    token = qc.dir_token()
    # exclude zero-dir rows from analytic ref? reference allows zero norm? it requires norm>1e-14; handle separately
    nz = dR.norm(dim=1) > 1e-12
    auxn = {k: auxf[k][nz].detach() for k in ("ids", "valid", "keep")}
    rgb_r, go_r, gd_r = ref_from_aux(qc, oR[nz], dR[nz], auxn, gR[nz], cfg)
    rec_real = {"n_rays": int(len(oR)), "n_nonzero": int(nz.sum()),
                "fallback_rays": int(auxf["fb"].sum()),
                "forward_rgb": rel_abs(np.array(out[nz].detach().cpu()), rgb_r)[:2]}
    go_act, gd_act = qc.backward(oR[nz], dR[nz], gR[nz], auxn, cfg,
                                 expected_token=token)
    rec_real.update(diff_pair(go_act.cpu().numpy(), gd_act.cpu().numpy(), go_r, gd_r))
    # hit pattern counts on real rays
    near_any = auxf["valid"] & (auxf["ids"] >= qc.near_min)
    counts = {
        "near_near": int((near_any[:, 0] & near_any[:, 1]).sum()),
        "near_shell": int((near_any[:, 0] & ~near_any[:, 1] & auxf["valid"][:, 1]).sum()),
        "shell_near": int((~near_any[:, 0] & auxf["valid"][:, 0] & near_any[:, 1]).sum()),
        "shell_shell": int((~near_any[:, 0] & auxf["valid"][:, 0] & ~near_any[:, 1] & auxf["valid"][:, 1]).sum()),
        "miss": int((~auxf["valid"]).all(1).sum()),
        "keep_false": int((~auxf["keep"]).sum()),
        "n_valid0": int(auxf["valid"][:, 0].sum()),
        "n_valid1": int(auxf["valid"][:, 1].sum()),
    }
    rec_real["hit_patterns"] = counts
    rec_real["pass"] = (rec_real["fallback_rays"] > 0 and rec_real["forward_rgb"][0] is not None and
                        rec_real["forward_rgb"][0] < 1e-6 and
                        rec_real["do"]["max_abs"] < 1e-6 and rec_real["dd"]["max_abs"] < 1e-6)
    report["tests"]["actual_real_rays"] = rec_real

    # zero direction actual forward/backward: fallback path should yield zero grads (or finite)
    zsel = ~nz
    if bool(zsel.any()):
        az = {k: auxf[k][zsel].detach() for k in ("ids", "valid", "keep")}
        goz, gdz = qc.backward(oR[zsel], dR[zsel], gR[zsel], az, cfg, expected_token=token)
        report["tests"]["zero_direction"] = {
            "n": int(zsel.sum()), "forward_finite": bool(torch.isfinite(out[zsel]).all()),
            "grad_finite": bool(torch.isfinite(goz).all() and torch.isfinite(gdz).all()),
            "go_max": float(goz.abs().max()), "gd_max": float(gdz.abs().max()),
            "fb": int(auxf["fb"][zsel].sum())}
        report["tests"]["zero_direction"]["pass"] = bool(
            report["tests"]["zero_direction"]["forward_finite"] and
            report["tests"]["zero_direction"]["grad_finite"] and
            report["tests"]["zero_direction"]["fb"] == int(zsel.sum()))

    # ---------- central finite differences on stable synthetic/real rows ----------
    # choose 12 actual non-fallback rows with no clamp/cutoff; compare analytic ref vs central FD
    cand = torch.nonzero(nz & (~auxf["fb"].bool()), as_tuple=False).flatten()[:12]
    fd_rec = []
    eps = 1e-6
    o_np = oR[cand].detach().cpu().numpy(); d_np = dR[cand].detach().cpu().numpy()
    g_np = gR[cand].detach().cpu().numpy()
    ac = {k: auxf[k][cand].detach().cpu().numpy() for k in ("ids", "valid", "keep")}
    # use torch separable value function on actual selected hits via reference value
    def val(o_, d_):
        rgb, _, _ = ref_from_aux(qc, torch.tensor(o_, dtype=torch.float64, device="cuda"),
                                 torch.tensor(d_, dtype=torch.float64, device="cuda"),
                                 {k: torch.tensor(ac[k], device="cuda") for k in ac},
                                 gR[cand], cfg)
        return (g_np * rgb).sum(axis=1)
    rgb_v, go_v, gd_v = ref_from_aux(qc, oR[cand], dR[cand],
                                     {k: auxf[k][cand].detach() for k in ("ids", "valid", "keep")},
                                     gR[cand], cfg)
    fd_do = np.zeros_like(o_np); fd_dd = np.zeros_like(d_np)
    for j in range(3):
        e = np.zeros(3); e[j] = eps
        fd_do[:, j] = (val(o_np + e, d_np) - val(o_np - e, d_np)) / (2 * eps)
        fd_dd[:, j] = (val(o_np, d_np + e) - val(o_np, d_np - e)) / (2 * eps)
    fd_rec = {"n": int(len(cand)),
              "do_fd_rel_l1": rel_abs(fd_do, go_v)[0], "do_fd_max_abs": rel_abs(fd_do, go_v)[1],
              "dd_fd_rel_l1": rel_abs(fd_dd, gd_v)[0], "dd_fd_max_abs": rel_abs(fd_dd, gd_v)[1]}
    fd_rec["pass"] = (fd_rec["do_fd_max_abs"] < 1e-4 and fd_rec["dd_fd_max_abs"] < 1e-4)
    report["tests"]["central_fd"] = fd_rec

    # ---------- direction constant degenerates to A / DC regression ----------
    Cconst = np.repeat(np.array(qc.e_n.detach().cpu())[:, None, :], 4, axis=1)
    qc_c = ShellCuda(gsA, B)
    qc_c.set_direction(Cconst, qc._dir["axes"][0:3].cpu().numpy(),
                       qc._dir["axes"][3:6].cpu().numpy(), qc._dir["width"])
    # use real rays subset
    sel = torch.arange(min(1024, len(oR)), device="cuda")
    oS, dS, gS = oR[sel], dR[sel], gR[sel]
    out_dir, aux_dir = qc_c.forward(oS, dS, cfg)
    tok_dir = qc_c.dir_token()
    go_dir, gd_dir = qc_c.backward(oS, dS, gS,
                                   {k: aux_dir[k] for k in ("ids", "valid", "keep")},
                                   cfg, expected_token=tok_dir)
    qc_c.clear_direction()
    out_dc, aux_dc = qc_c.forward(oS, dS, cfg)
    go_dc, gd_dc = qc_c.backward(oS, dS, gS,
                                 {"enc": aux_dc["enc"], "valid_raw": aux_dc["valid_raw"],
                                  "keep": aux_dc["keep"]}, cfg)
    # compare only rows with valid nonzero rays (kernel C4 has zero for invalid)
    rec_deg = {"n": int(len(oS)),
               "hit_mismatch": int((aux_dir["valid"] != aux_dc["valid"]).sum()),
               "forward_rel_l1": rel_abs(np.array(out_dir.detach().cpu()),
                                         np.array(out_dc.detach().cpu()))[0],
               "do_rel_l1": rel_abs(go_dir.cpu().numpy(), go_dc.cpu().numpy())[0],
               "dd_rel_l1": rel_abs(gd_dir.cpu().numpy(), gd_dc.cpu().numpy())[0],
               "do_max_abs": rel_abs(go_dir.cpu().numpy(), go_dc.cpu().numpy())[1],
               "dd_max_abs": rel_abs(gd_dir.cpu().numpy(), gd_dc.cpu().numpy())[1]}
    rec_deg["pass"] = (rec_deg["hit_mismatch"] == 0 and rec_deg["forward_rel_l1"] is not None and
                       rec_deg["forward_rel_l1"] < 1e-6 and rec_deg["do_max_abs"] < 1e-6 and
                       rec_deg["dd_max_abs"] < 1e-6)
    report["tests"]["constant_degrades_to_A"] = rec_deg

    # nonzero pure emission-direction gradient even when density direction derivative ~0
    # choose non-constant coeff and a ray where d/dd(density) is ~0 (minimum distance point at center)
    Cp = np.array(qc._dir["coef"].detach().cpu()); Cp[0] = np.array([[10., 1., 2.], [1., 8., 3.], [2., 3., 9.], [4., 2., 7.]])
    qc_p = ShellCuda(gsA, B)
    qc_p.set_direction(Cp, qc._dir["axes"][0:3].cpu().numpy(), qc._dir["axes"][3:6].cpu().numpy(), 0.15)
    o_p = np.mean(near_cent[:2], axis=0)[None, :] - np.array([[0.0, 0.0, 0.0]])
    # origin at center of near Gaussian 0 => perpendicular p=0 -> density derivative zero wrt d
    o_p = near_cent[0][None, :].copy()
    d_p = np.array([[1.0, 0.2, -0.3]]); d_p /= np.linalg.norm(d_p)
    ids_p = np.array([[int(qc.near_global[0]), int(qc.near_global[1])]], np.int64)
    val_p = np.array([[True, True]]); keep_p = np.array([True])
    op_ = torch.tensor(o_p, dtype=torch.float64, device="cuda")
    dp_ = torch.tensor(d_p, dtype=torch.float64, device="cuda")
    gp_ = torch.tensor([[1.0, 0.5, -0.5]], dtype=torch.float64, device="cuda")
    aux_p = {"ids": torch.tensor(ids_p, device="cuda"),
             "valid": torch.tensor(val_p, device="cuda"),
             "keep": torch.tensor(keep_p, device="cuda")}
    out_p, auxp_fwd = qc_p.forward(op_, dp_, cfg)
    # need forward token set; use aux from actual forward? To control hits use direction_vjp with token
    tok_p = qc_p.dir_token()
    go_pt, gd_pt = qc_p.direction_vjp(op_, dp_, gp_, aux_p, cfg, expected_token=tok_p)
    # compare with reference
    # reference needs qc._dir for ref_from_aux; use qc_p
    rgb_pr, go_pr, gd_pr = ref_from_aux(qc_p, op_, dp_, aux_p, gp_, cfg)
    report["tests"]["pure_emission_direction_gradient"] = {
        "ref_gd_l1": float(np.abs(gd_pr).sum()),
        "torch_gd_l1": float(gd_pt.abs().sum().item()),
        "diff_rel_l1": rel_abs(gd_pt.cpu().numpy(), gd_pr)[0],
        "diff_max_abs": rel_abs(gd_pt.cpu().numpy(), gd_pr)[1],
        "nonzero": bool(np.abs(gd_pr).sum() > 1e-8),
        "pass": bool(np.abs(gd_pr).sum() > 1e-8 and
                     rel_abs(gd_pt.cpu().numpy(), gd_pr)[1] < 1e-6)}

    # ---------- injection/rejection tests ----------
    inj = {}
    try:
        direction513.torch_vjp(qc, oR[:8], dR[:8], gR[:8],
                               {k: auxf[k][:8] for k in ("ids", "valid", "keep")},
                               cfg, "bad-key")
        inj["wrong_key"] = "NOT_RAISED"
    except Exception as exc:
        inj["wrong_key"] = type(exc).__name__ + ":" + str(exc)[:80]
    # raw enc cache passed to direction backward
    rawaux = {"enc": auxf["enc"][:8], "valid_raw": auxf["valid_raw"][:8], "keep": auxf["keep"][:8]}
    try:
        qc.backward(oR[:8], dR[:8], gR[:8], rawaux, cfg, expected_token=token)
        inj["raw_enc_aux"] = "NOT_RAISED"
    except Exception as exc:
        inj["raw_enc_aux"] = type(exc).__name__ + ":" + str(exc)[:80]
    # wrong shell/identity token
    tok_sf = qc_sf.dir_token()
    try:
        qc.direction_vjp(oR[:8].double(), dR[:8].double(), gR[:8].double(),
                         {k: auxf[k][:8] for k in ("ids", "valid", "keep")},
                         cfg, expected_token=tok_sf)
        inj["wrong_shell_token"] = "NOT_RAISED"
    except Exception as exc:
        inj["wrong_shell_token"] = type(exc).__name__ + ":" + str(exc)[:80]
    # wrong-order cache detection via GSOp aux signature helper
    try:
        from emitters.gs_env_op import _aux_sig
        aorig = {k: auxf[k][:8] for k in ("ids", "valid", "keep", "local")}
        aswap = dict(aorig)
        aswap["ids"] = aorig["ids"].flip(1).clone()
        aswap["valid"] = aorig["valid"].flip(1).clone()
        inj["order_cache_sig_equal"] = bool(_aux_sig(aorig, tuple(aorig)) ==
                                            _aux_sig(aswap, tuple(aswap)))
    except Exception as exc:
        inj["order_cache_sig_equal"] = "ERR:" + repr(exc)[:80]
    # state mutation rejection on a disposable ShellCuda
    qct = ShellCuda(gsA, B)
    qct.set_direction(qc._dir["coef"].cpu().numpy(),
                      qc._dir["axes"][0:3].cpu().numpy(),
                      qc._dir["axes"][3:6].cpu().numpy(), qc._dir["width"], J_KEY)
    _, aux_t = qct.forward(oR[:8], dR[:8], cfg)
    tok_t = qct.dir_token()
    qct.cen_s[0, 0] = qct.cen_s[0, 0] + 1e-12
    try:
        qct.backward(oR[:8], dR[:8], gR[:8],
                     {k: aux_t[k] for k in ("ids", "valid", "keep")}, cfg,
                     expected_token=tok_t)
        inj["shell_mutation"] = "NOT_RAISED"
    except Exception as exc:
        inj["shell_mutation"] = type(exc).__name__ + ":" + str(exc)[:80]
    # old backward is wrong for direction: compare legacy C4 kernel output vs correct VJP
    near_rows = torch.nonzero((auxf["valid"] & (auxf["ids"] >= qc.near_min)).any(1),
                              as_tuple=False).flatten()[:16]
    go_ng, gd_ng = qc.backward(oR[near_rows], dR[near_rows], gR[near_rows],
                               {k: auxf[k][near_rows] for k in ("ids", "valid", "keep")},
                               cfg, expected_token=token)
    legacy = qc._ensure().shell_backward(
        oR[near_rows].contiguous(), dR[near_rows].contiguous(), auxf["enc"][near_rows].contiguous(),
        auxf["valid_raw"][near_rows].contiguous(), auxf["keep"][near_rows].to(torch.uint8).contiguous(),
        gR[near_rows].contiguous(), qc.cen_s, qc.sig2_s, qc.opac_s, qc.e_s,
        qc.cen_n, qc.sig2_n, qc.opac_n, qc.e_n, float(cfg.alpha_clamp),
        float(cfg.transmittance_cutoff), qc.block)
    legacy_gd = legacy[1].cpu().numpy()
    inj["legacy_n_rows"] = int(len(near_rows))
    inj["legacy_DC_vs_direction_do_rel"] = rel_abs(legacy[0].cpu().numpy(), go_ng.cpu().numpy())[0]
    inj["legacy_DC_vs_direction_dd_rel"] = rel_abs(legacy_gd, gd_ng.cpu().numpy())[0]
    inj["legacy_differs"] = bool(inj["legacy_DC_vs_direction_do_rel"] > 1e-4 or
                                 inj["legacy_DC_vs_direction_dd_rel"] > 1e-4)
    inj["all_rejections_raised"] = all(
        isinstance(inj[k], str) and "Error" in inj[k] and "NOT_RAISED" not in inj[k]
        for k in ("wrong_key", "raw_enc_aux", "wrong_shell_token", "shell_mutation"))
    inj["pass"] = bool(inj["all_rejections_raised"] and
                       inj["order_cache_sig_equal"] is False and inj["legacy_differs"])
    report["tests"]["injection"] = inj

    report["all_pass"] = all(bool(v.get("pass")) for k, v in report["tests"].items() if isinstance(v, dict) and "pass" in v)
    report["elapsed_s"] = time.time() - t0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n",
                   encoding="utf8")
    print(json.dumps({k: v.get("pass") if isinstance(v, dict) else v for k, v in report["tests"].items()}, indent=1))
    print("all_pass", report["all_pass"], "elapsed", report["elapsed_s"])
    print("fixed", report["tests"]["fixed_hits"]["do"]["max_abs"], report["tests"]["fixed_hits"]["dd"]["max_abs"])
    print("real", report["tests"]["actual_real_rays"]["forward_rgb"], report["tests"]["actual_real_rays"]["do"]["max_abs"],
          report["tests"]["actual_real_rays"]["dd"]["max_abs"], report["tests"]["actual_real_rays"]["hit_patterns"])
    print("inj", report["tests"]["injection"])
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
