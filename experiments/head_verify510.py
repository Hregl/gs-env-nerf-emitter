"""§5.10 native closure probe, detailed four-region ledger and rejection tests.

For each host (gs, nerf) and the eight verification frames (0004,0104,0128,0166
first; 0041,0054,0116,0078 extended), seed 1, one 64-spp batch, renders natively
in modes A, J, Q, N, M, ME, MC, JE, JC, JEC with pre-light T and light output
capture (head_mix510 ledger=True, nocapture cache off).  Checks:
  * identical path/T/film fingerprints across modes within host/frame/batch;
  * four-region partition completeness/overlap, strategy mismatch, compressed idx;
  * per-row routed light output equals native source lights; subset N == full N rows;
  * raw linear identities M+N=ME+MC and J+JEC=JE+JC (full & foreground);
  * film reconstruction with actual per-pixel deposited sample counts;
  * outside split (forward plane r>1 vs rest) x near/shell hit, keep, fallback;
  * A vs J outside equality measured;
  * per-subclass T*(N-baseline) aggregate image differences and closure;
  * rejection tests (shuffled compressed indices, wrong direction key, wrong camera idx).
Outputs results/head_coverage_510/closure510_{gs,nerf}.json and reject510.json.
"""
import argparse
import gc
import json
import os
import sys
import time

import av  # noqa: F401
import cv2
import numpy as np
import torch

ROOT = r"D:/projPaperNew"
sys.path.insert(0, ROOT + "/experiments")
sys.path.insert(0, ROOT + "/Head_5_9/Head_5_9")
sys.path.insert(0, ROOT + "/Head_5_10")
sys.path.insert(0, ROOT + "/tools")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")

Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
HW = 512 * 512
PRIMARY = ["0004", "0104", "0128", "0166"]
EXTENDED = ["0041", "0054", "0116", "0078"]
MODES = ["A", "J", "Q", "N", "M", "ME", "MC", "JE", "JC", "JEC"]
SRC_NAMES = {0: "A", 1: "J", 2: "N", 3: "Q"}


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def film_recon(ctx, raw_native, mask):
    T = ctx["pre_T_active"]
    L = ctx["L_active"]
    pix = ctx["pix"]
    inr = ctx["inrange"]
    boxw = ctx["boxw"]
    counts = ctx["counts"]
    acc = np.zeros((HW, 3), np.float64)
    n = len(T)
    CH = 1 << 21
    for st in range(0, n, CH):
        en = min(st + CH, n)
        p = pix[st:en]
        ir = inr[st:en]
        bw = boxw[st:en]
        w = T[st:en].astype(np.float64) * L[st:en].astype(np.float64) * bw[:, None]
        for c in range(3):
            acc[:, c] += np.bincount(p[ir], weights=w[ir, c], minlength=HW)
    cnt = np.maximum(counts, 1).astype(np.float64)[:, None]
    rec = (acc / cnt).reshape(512, 512, 3)
    rn = raw_native.astype(np.float64)
    rec_1spp = (acc / 64.0).reshape(512, 512, 3)
    fr = ctx["film_record"]
    return {
        "rel_l1_full": rel_l1(rec, rn), "rel_l1_fg": rel_l1(rec[mask], rn[mask]),
        "max_abs_full": float(np.abs(rec - rn).max()),
        "max_abs_fg": float(np.abs(rec[mask] - rn[mask]).max()),
        "den_full": float(np.abs(rn).sum()), "den_fg": float(np.abs(rn[mask]).sum()),
        "rel_l1_full_1_over_spp": rel_l1(rec_1spp, rn),
        "rel_l1_fg_1_over_spp": rel_l1(rec_1spp[mask], rn[mask]),
        "counts": {k: fr.get(k) for k in ("count_min", "count_max", "count_ne_64",
                                          "count_zero", "out_of_range", "uv_mismatch",
                                          "box_weight_not_one", "rw_not_one", "inrange")},
    }


def route_compare(L_mode, L_src, codes):
    exp = np.empty_like(L_mode)
    for code, name in SRC_NAMES.items():
        m = codes == code
        if m.any():
            exp[m] = L_src[name][m]
    d = np.abs(L_mode.astype(np.float64) - exp.astype(np.float64))
    return {"rel_l1": float(d.sum() / max(np.abs(exp.astype(np.float64)).sum(), 1e-300)),
            "max_abs": float(d.max()),
            "bitwise_frac": float((L_mode == exp).mean()),
            "n_rows": int(len(L_mode))}


def subset_n_compare(L_mode, L_N, codes):
    sel = np.flatnonzero(codes == 2)
    if len(sel) == 0:
        return {"n": 0}
    d = np.abs(L_mode[sel].astype(np.float64) - L_N[sel].astype(np.float64))
    return {"n": int(len(sel)),
            "rel_l1": float(d.sum() / max(np.abs(L_N[sel].astype(np.float64)).sum(), 1e-300)),
            "max_abs": float(d.max()),
            "bitwise_frac": float((L_mode[sel] == L_N[sel]).mean())}


def expected_sources_from_table(tag, region_counts):
    """Use q510.sources mapping on the four regions with inside/obj flags."""
    from q510 import sources
    ins = np.array([True, True, False, False])
    obj = np.array([True, False, True, False])
    codes = sources(tag, ins, obj)
    out = {"A": 0, "J": 0, "N": 0, "Q": 0}
    names = ["in_obj", "in_cam", "out_obj_E", "out_cam_C"]
    for i, nm in enumerate(names):
        out[SRC_NAMES[int(codes[i])]] += int(region_counts[nm])
    return out


def chunked_aux(qc, qcfg, P, D, e0, NEAR_FIRST, near_weights_torch, HL):
    n = len(P)
    near_valid = np.zeros(n, bool)
    near_weighted = np.zeros(n, bool)
    shell_hit = np.zeros(n, bool)
    keep_false = np.zeros(n, bool)
    fallback = np.zeros(n, bool)
    valid_any = np.zeros(n, bool)
    shell_L_rel_num = 0.0
    shell_L_den = 0.0
    CH = 1 << 20
    for st in range(0, n, CH):
        en = min(st + CH, n)
        oc = torch.tensor(P[st:en], dtype=torch.float64, device="cuda")
        dc = torch.tensor(D[st:en], dtype=torch.float64, device="cuda")
        Lsh, aux = qc.forward(oc, dc, qcfg)
        ids = aux["ids"].detach().cpu().numpy().astype(np.int64)
        val = aux["valid"].detach().cpu().numpy().astype(bool)
        kp = aux["keep"].detach().cpu().numpy().astype(bool)
        fbv = aux["fb"].detach().cpu().numpy().astype(bool)
        jn, wn = near_weights_torch(qc, oc, dc, aux["ids"], aux["valid"], aux["keep"], qcfg)
        jn = jn.cpu().numpy()
        wn = wn.cpu().numpy().astype(np.float64)
        nv_ = (val & (ids >= NEAR_FIRST)).any(1)
        sv_ = (val & (ids < NEAR_FIRST)).any(1)
        nw_ = (jn >= 0) & (wn > 0)
        near_valid[st:en] = nv_
        near_weighted[st:en] = nw_.any(1)
        shell_hit[st:en] = sv_
        kf = (~kp) if kp.ndim == 1 else (~kp).any(1)
        keep_false[st:en] = nv_ & kf
        fallback[st:en] = fbv
        valid_any[st:en] = val.any(1)
    return {"near_valid_hit": near_valid, "near_weighted_hit": near_weighted,
            "shell_hit": shell_hit, "keep_false_near": keep_false,
            "fallback": fallback, "valid_any": valid_any}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--frames", default=",".join(PRIMARY + EXTENDED))
    ap.add_argument("--outdir", default=ROOT + "/results/head_coverage_510")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip-reject", action="store_true")
    args = ap.parse_args()
    frames = [s.strip() for s in args.frames.split(",") if s.strip()]
    t_probe = time.time()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    import head_light59 as HL
    import head_dir59 as D59
    import head_mix510 as M510
    import cross57_lib as XL
    from head_transport59 import near_weights_torch
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq

    d = HL.setup_host(args.host, HL.LIGHT, attach_nerf=(args.host == "gs"))
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    M510.install(env, HL.TABLE)
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    qcfg = env.gs_cfg
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    el = D59.ellipse_from_A(HL.LIGHT)
    e_all, _ = HL.light_e0(HL.LIGHT)
    e0 = np.asarray(e_all[HL.NEAR_FIRST:HL.NEAR_FIRST + 13], np.float64)
    Qpath = os.path.join(args.outdir, "lights", "Q.npz")
    Jpath = os.path.join(HL.OUT, "lights", "J.npz")
    dir_keys = {"J": D59.sha256_file(Jpath), "Q": D59.sha256_file(Qpath)}
    out = {"host": args.host, "step": int(d["step"]), "spp": args.spp,
           "seed": args.seed, "frames": {}, "checks": {}}

    for stem in frames:
        t_unit = time.time()
        j = stem2j[stem]
        idx_img = int(dm.cached_train[j].get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx_img)
        rot.apply_mi_sensor(sensor, idx_img)
        Wmat = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
        s_env = float(env.gs_scale)
        obs = dm.cached_train[j]["image"].float().numpy()[..., :3]
        mask = HL.load_mask(stem, dm, cv2)
        gt = obs.astype(np.float64)
        raw_by = {}
        stats_by = {}
        fp_by = {}
        film_rec_by = {}
        ledger_by = {}
        L_src = {}
        T_ref = None
        ctx_ref = None
        mode_rec = {}
        for mode in MODES:
            # direction state
            if mode in ("J", "JE", "JC", "JEC"):
                info = D59.install_dir(env, Jpath)
                key, kind = info["key"], "J"
            elif mode == "Q":
                info = D59.install_dir(env, Qpath)
                key, kind = info["key"], "Q"
            else:
                qc2 = getattr(env.gs_env, "_shell_cuda", None)
                if qc2 is not None and qc2.dir_key is not None:
                    qc2.clear_direction()
                key, kind = None, None
            sink = []
            M510.MIX["reject"] = None
            M510.begin_unit(args.host, stem, args.seed, cache=None)
            M510.set_tag(mode, expected_dir_key=key, dir_kind=kind,
                         capture_fp=True, capture_film=True, ledger=True,
                         nocache=True, ledger_sink=sink.append)
            t0 = time.perf_counter()
            raw = render_aggregate(scene, sensor=sensor, spp=args.spp,
                                   spp_per_batch=args.spp, power_of_two=False,
                                   seed=args.seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            tw = time.perf_counter() - t0
            rn = np.asarray(raw, np.float32)[..., :3]
            st = json.loads(json.dumps(M510.MIX["stats"], default=str))
            if len(sink) != 1:
                raise SystemExit(f"expected one ctx per mode, got {len(sink)}")
            ctx = sink[0]
            if len(st.get("fingerprints", [])) != 1:
                raise SystemExit("missing fingerprint")
            fp = st["fingerprints"][0]
            raw_by[mode] = rn
            stats_by[mode] = st
            fp_by[mode] = fp
            film_rec_by[mode] = st["film_batches"][0] if st.get("film_batches") else None
            ledger_by[mode] = st.get("ledger")
            codes = ctx["codes"]
            Lmode = ctx["L_active"]
            # routing compare using sources captured so far
            rec = {"wall_s": tw, "raw_mean": float(rn.mean()),
                   "source_rows": st["source_rows"], "regions": st["regions"],
                   "cache": st["cache"], "dir_calls": st["dir_calls"],
                   "strategy_mismatch": st["strategy_mismatch"],
                   "source_call_counts": st["source_calls"],
                   "film_recon": film_recon(ctx, rn, mask),
                   "fp": fp, "film_record": film_rec_by[mode]}
            if mode in ("A", "J", "Q"):
                L_src[mode] = Lmode.copy()
                if mode == "A":
                    T_ref = ctx["pre_T_active"].copy()
                    ctx_ref = {k: ctx[k] for k in ("p_host", "wi_host", "P_host", "D_host",
                                                   "valid", "strat", "inside", "obj_comp",
                                                   "pix", "inrange", "boxw", "counts",
                                                   "film_record")}
            if mode == "N":
                L_src["N"] = Lmode.copy()
            if all(k in L_src for k in ("A", "J", "N", "Q")):
                rec["route_vs_sources"] = route_compare(Lmode, L_src, codes)
                if mode not in ("A", "J", "Q", "N"):
                    rec["subset_N_vs_full_N"] = subset_n_compare(Lmode, L_src["N"], codes)
            # expected source rows from region table
            try:
                rec["source_rows_match_regions"] = bool(
                    expected_sources_from_table(mode, st["regions"])["A"] == st["source_rows"]["A"]
                    and expected_sources_from_table(mode, st["regions"])["J"] == st["source_rows"]["J"]
                    and expected_sources_from_table(mode, st["regions"])["N"] == st["source_rows"]["N"]
                    and expected_sources_from_table(mode, st["regions"])["Q"] == st["source_rows"]["Q"])
            except Exception as exc:
                rec["source_rows_match_regions"] = repr(exc)[:120]
            mode_rec[mode] = rec
            print(f"[closure {args.host} {stem}] {mode} wall {tw:.1f}s "
                  f"mean {rn.mean():.5f} regions {st['regions']} "
                  f"recon_fg {rec['film_recon']['rel_l1_fg']:.2e} "
                  f"route {rec.get('route_vs_sources', {}).get('rel_l1')}", flush=True)
            # release ctx large arrays
            del ctx, sink, raw
            gc.collect()
            torch.cuda.empty_cache()

        # ---- raw linear identities ----
        ids = {}
        for name, a, ap_, b, bp in (("M+N=ME+MC", "M", "N", "ME", "MC"),
                                     ("J+JEC=JE+JC", "J", "JEC", "JE", "JC")):
            lhs = raw_by[a].astype(np.float64) + raw_by[ap_].astype(np.float64)
            rhs = raw_by[b].astype(np.float64) + raw_by[bp].astype(np.float64)
            ids[name] = {"rel_l1_full": rel_l1(lhs, rhs),
                         "rel_l1_fg": rel_l1(lhs[mask], rhs[mask]),
                         "max_abs_full": float(np.abs(lhs - rhs).max()),
                         "max_abs_fg": float(np.abs(lhs[mask] - rhs[mask]).max()),
                         "den_full": float(np.abs(rhs).sum()),
                         "den_fg": float(np.abs(rhs[mask]).sum())}

        # ---- fingerprint consistency across modes ----
        fp_fields = sorted(set().union(*[set(fp_by[m].keys()) for m in MODES]))
        fp_cons = {}
        for fld in fp_fields:
            vals = [fp_by[m].get(fld) for m in MODES]
            fp_cons[fld] = bool(all(v == vals[0] for v in vals))
        film_fields = ["counts_sha16", "count_min", "count_max", "count_ne_64",
                       "out_of_range", "uv_mismatch", "mixed_mask_sha16"]
        film_cons = {}
        for fld in film_fields:
            vals = [film_rec_by[m].get(fld) for m in MODES]
            film_cons[fld] = bool(all(v == vals[0] for v in vals))

        # ---- outside subclass / near-shell shell-aux analysis ----
        P2, D2 = HL.gl_bundle(ctx_ref["p_host"].astype(np.float64),
                              ctx_ref["wi_host"].astype(np.float64), Wmat, s_env)
        P_ref = ctx_ref["P_host"] if ctx_ref["P_host"] is not None else P2
        p_agree = {"maxabs_P": float(np.abs(P2 - P_ref).max()),
                   "maxabs_D": float(np.abs(D2 - ctx_ref["D_host"]).max())}
        ok, tplane, Uc, Vc = XL.inside(P2, D2, el)
        inside2 = np.asarray(ok, bool)
        p_agree["inside_agree"] = bool(np.array_equal(inside2, ctx_ref["inside"]))
        du = D2 @ el["u"]
        r2 = (Uc / el["a"]) ** 2 + (Vc / el["b"]) ** 2
        outside2 = ~inside2
        fwd_out = outside2 & (du > 1e-6) & (tplane > 0) & (r2 > 1.0)
        rest_out = outside2 & ~fwd_out
        aux = chunked_aux(qc, qcfg, P2, D2, e0, HL.NEAR_FIRST, near_weights_torch, HL)
        L_A, L_J, L_N = L_src["A"], L_src["J"], L_src["N"]
        T = T_ref
        # T*(N-baseline) sums per subclass and baseline
        plane_classes = {"in_obj": inside2 & ctx_ref["obj_comp"],
                         "in_cam": inside2 & ~ctx_ref["obj_comp"],
                         "out_fwd_r_gt1": fwd_out, "out_rest": rest_out}
        hit_classes = {"near_hit": aux["near_valid_hit"],
                       "shell_only_hit": (~aux["near_valid_hit"]) & aux["shell_hit"],
                       "no_valid_hit": ~aux["valid_any"]}
        class_masks = {}
        for pn, pm in plane_classes.items():
            if pn.startswith("out_"):
                for hn, hm in hit_classes.items():
                    class_masks[f"{pn}|{hn}"] = pm & hm
            else:
                class_masks[pn] = pm
        pix = ctx_ref["pix"]
        inr = ctx_ref["inrange"]
        boxw = ctx_ref["boxw"]
        counts = np.maximum(ctx_ref["counts"], 1).astype(np.float64)
        fg_flat = mask.reshape(-1)
        r_A = raw_by["A"].astype(np.float64).reshape(-1, 3) - gt.reshape(-1, 3)
        r_J = raw_by["J"].astype(np.float64).reshape(-1, 3) - gt.reshape(-1, 3)
        sub_rec = {}
        img_cls = {}
        img_cls_J = {}

        def add_img_chunk(acc, sel, diff, base_scale):
            # acc: (HW,3) float64
            p = pix[sel]
            ir = inr[sel]
            bw = boxw[sel]
            w = base_scale[sel] * diff[sel] * bw[:, None]
            for c in range(3):
                acc[:, c] += np.bincount(p[ir], weights=w[ir, c], minlength=HW)

        for cname, cm in class_masks.items():
            sel = np.flatnonzero(cm)
            n = int(len(sel))
            rec = {"n": n,
                   "keep_false_near_rows": int((cm & aux["keep_false_near"]).sum()),
                   "fallback_rows": int((cm & aux["fallback"]).sum()),
                   "near_valid_hit": int((cm & aux["near_valid_hit"]).sum()),
                   "shell_hit": int((cm & aux["shell_hit"]).sum()),
                   "valid_any": int((cm & aux["valid_any"]).sum())}
            if n:
                # A vs J equality on this class
                dAJ = np.abs(L_A[sel].astype(np.float64) - L_J[sel].astype(np.float64))
                rec["A_vs_J"] = {
                    "rel_l1": float(dAJ.sum() / max(np.abs(L_A[sel].astype(np.float64)).sum(), 1e-300)),
                    "max_abs": float(dAJ.max()),
                    "diff_nonzero_frac": float((dAJ > 0).any(1).mean()),
                }
                for bname, Lb in (("A", L_A), ("J", L_J)):
                    d = (T[sel].astype(np.float64) * (L_N[sel].astype(np.float64) -
                                                      Lb[sel].astype(np.float64)))
                    yd = d @ Y
                    rec[f"T_x_Nminus{bname}"] = {
                        "abs_rgb": np.abs(d).sum(0).tolist(),
                        "signed_rgb": d.sum(0).tolist(),
                        "Y_abs": float(np.abs(yd).sum()), "Y_signed": float(yd.sum()),
                    }
                    # per-pixel image contribution & SSE linear terms
                    acc = np.zeros((HW, 3), np.float64)
                    CH = 1 << 21
                    for st in range(0, n, CH):
                        en = min(st + CH, n)
                        s_ = sel[st:en]
                        p = pix[s_]
                        ir = inr[s_]
                        bw = boxw[s_]
                        w = (T[s_].astype(np.float64) *
                             (L_N[s_].astype(np.float64) - Lb[s_].astype(np.float64)) *
                             bw[:, None])
                        for c in range(3):
                            acc[:, c] += np.bincount(p[ir], weights=w[ir, c], minlength=HW)
                    img = acc / counts[:, None]
                    if bname == "A":
                        img_cls[cname] = img
                        rr = r_A
                        r0 = raw_by["A"].astype(np.float64).reshape(-1, 3)
                    else:
                        img_cls_J[cname] = img
                        rr = r_J
                        r0 = raw_by["J"].astype(np.float64).reshape(-1, 3)
                    dl = img[fg_flat]
                    rl = rr[fg_flat]
                    rec[f"img_T_x_Nminus{bname}"] = {
                        "Y_signed_sum": float((img @ Y).sum()),
                        "Y_abs_sum": float(np.abs(img @ Y).sum()),
                        "sse_linear_2_re_rgb": float(2 * (rl * dl).sum()),
                        "sse_delta_rgb": float(((rl + dl) ** 2 - rl ** 2).sum()),
                        "sse_terms_rgb": float(2 * (rl * dl).sum() + (dl * dl).sum()),
                        "mean_abs_rgb": float(np.abs(img).mean()),
                    }
            sub_rec[cname] = rec
        # image closure: sum of class images == raw_N - raw_A (and baseline J)
        closure_img = {}
        for bname, imgs, rn in (("A", img_cls, raw_by["A"]), ("J", img_cls_J, raw_by["J"])):
            tot = np.zeros((HW, 3), np.float64)
            for k, im in imgs.items():
                tot += im
            tot_img = tot.reshape(512, 512, 3)
            diff = raw_by["N"].astype(np.float64) - rn.astype(np.float64)
            closure_img[bname] = {
                "rel_l1_full": rel_l1(tot_img, diff),
                "rel_l1_fg": rel_l1(tot_img[mask], diff[mask]),
                "max_abs_full": float(np.abs(tot_img - diff).max()),
                "max_abs_fg": float(np.abs(tot_img[mask] - diff[mask]).max()),
                "den_full": float(np.abs(diff).sum()),
                "den_fg": float(np.abs(diff[mask]).sum()),
                "sum_check_vs_in_class_totals": {
                    "classes_total_Y_signed": float(sum(
                        sub_rec[k][f"img_T_x_Nminus{bname}"]["Y_signed_sum"]
                        for k in imgs) if imgs else 0.0),
                    "image_total_Y_signed": float((tot_img @ Y).sum()),
                },
            }
        # ---- checks ----
        checks = {
            "fingerprints_all_fields_consistent": bool(all(fp_cons.values())),
            "film_fingerprints_consistent": bool(all(film_cons.values())),
            "raw_identity_M+N=ME+MC_full_le_1e4": bool(ids["M+N=ME+MC"]["rel_l1_full"] <= 1e-4),
            "raw_identity_M+N=ME+MC_fg_le_1e4": bool(ids["M+N=ME+MC"]["rel_l1_fg"] <= 1e-4),
            "raw_identity_J+JEC=JE+JC_full_le_1e4":
                bool(ids["J+JEC=JE+JC"]["rel_l1_full"] <= 1e-4),
            "raw_identity_J+JEC=JE+JC_fg_le_1e4":
                bool(ids["J+JEC=JE+JC"]["rel_l1_fg"] <= 1e-4),
            "film_recon_all_modes_full_le_1e4": bool(all(
                mode_rec[m]["film_recon"]["rel_l1_full"] <= 1e-4 for m in MODES)),
            "film_recon_all_modes_fg_le_1e4": bool(all(
                mode_rec[m]["film_recon"]["rel_l1_fg"] <= 1e-4 for m in MODES)),
            "route_light_row_rel_l1_le_1e6": bool(all(
                mode_rec[m].get("route_vs_sources", {"rel_l1": 0})["rel_l1"] <= 1e-6
                for m in MODES)),
            "subset_N_vs_full_N_maxabs_zero": bool(all(
                (mode_rec[m].get("subset_N_vs_full_N", {}).get("max_abs", 0.0) <= 1e-6)
                for m in MODES)),
            "source_rows_match_regions_all": bool(all(
                mode_rec[m].get("source_rows_match_regions") is True for m in MODES)),
            "strategy_mismatch_zero": bool(all(stats_by[m]["strategy_mismatch"] == 0
                                               for m in MODES)),
            "partition_counts_equal_across_modes": bool(all(
                stats_by[m]["regions"] == stats_by["N"]["regions"] for m in MODES)),
            "image_closure_A_full_le_1e4": bool(closure_img["A"]["rel_l1_full"] <= 1e-4),
            "image_closure_J_full_le_1e4": bool(closure_img["J"]["rel_l1_full"] <= 1e-4),
            "p_agree_inside": bool(p_agree["inside_agree"]),
            "all_checks_pass": False,
        }
        checks["all_checks_pass"] = bool(all(
            v for k, v in checks.items()
            if isinstance(v, bool) and k != "all_checks_pass"))
        rec_frame = {
            "group": float(rots[j]), "wall_s": time.time() - t_unit,
            "identities": ids, "fingerprint_consistency": fp_cons,
            "film_consistency": film_cons, "raw_film_closure": closure_img,
            "subclasses": sub_rec, "p_agree": p_agree,
            "modes": mode_rec, "checks": checks,
        }
        out["frames"][stem] = rec_frame
        out["checks"][stem] = checks
        with open(os.path.join(args.outdir, f"closure510_{args.host}.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"[closure {args.host} {stem}] checks {checks}", flush=True)
        # free per-frame arrays
        del raw_by, L_src, T_ref, ctx_ref, img_cls, img_cls_J, sub_rec
        gc.collect()
        torch.cuda.empty_cache()

    # ---------------- rejection tests (gs host) ----------------
    if args.host == "gs" and not args.skip_reject:
        rej = {"shuffled_indices": {}, "wrong_direction_key": {}, "wrong_camera_index": {}}
        stem = PRIMARY[0]
        j = stem2j[stem]
        idx_img = int(dm.cached_train[j].get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx_img)
        rot.apply_mi_sensor(sensor, idx_img)
        # ensure no direction kernel is left installed from the last probe mode
        qc2 = getattr(env.gs_env, "_shell_cuda", None)
        if qc2 is not None and qc2.dir_key is not None:
            qc2.clear_direction()
        # 1. shuffled compressed indices
        try:
            M510.MIX["reject"] = "shuffled_idx"
            M510.begin_unit(args.host, stem, 1, cache=None)
            M510.set_tag("M", expected_dir_key=None, dir_kind=None,
                         capture_fp=False, capture_film=False, ledger=False, nocache=True)
            render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                             power_of_two=False, seed=1, denoise_no_gbuffer=False,
                             params=pipeline.params)
            torch.cuda.synchronize()
            rej["shuffled_indices"] = {"raised": False}
        except Exception as exc:
            rej["shuffled_indices"] = {"raised": True, "error": repr(exc)[:200]}
        finally:
            M510.MIX["reject"] = None
            qc2 = getattr(env.gs_env, "_shell_cuda", None)
            if qc2 is not None and qc2.dir_key is not None:
                qc2.clear_direction()
        # 2. wrong direction key (J installed, expected bogus)
        try:
            D59.install_dir(env, Jpath)
            M510.begin_unit(args.host, stem, 1, cache=None)
            M510.set_tag("JE", expected_dir_key="0" * 64, dir_kind="J",
                         capture_fp=False, capture_film=False, ledger=False, nocache=True)
            render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                             power_of_two=False, seed=1, denoise_no_gbuffer=False,
                             params=pipeline.params)
            torch.cuda.synchronize()
            rej["wrong_direction_key"] = {"raised": False}
        except Exception as exc:
            rej["wrong_direction_key"] = {"raised": True, "error": repr(exc)[:200]}
        finally:
            qc2 = getattr(env.gs_env, "_shell_cuda", None)
            if qc2 is not None and qc2.dir_key is not None:
                qc2.clear_direction()
        # 3. wrong camera index in cached fingerprint
        try:
            cache = {"entries": {}}
            M510.begin_unit(args.host, stem, 1, cache=cache)
            M510.set_tag("M", expected_dir_key=None, dir_kind=None,
                         capture_fp=False, capture_film=False, ledger=False, nocache=False)
            render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                             power_of_two=False, seed=1, denoise_no_gbuffer=False,
                             params=pipeline.params)
            torch.cuda.synchronize()
            ent0 = list(cache["entries"].values())[0]
            fp = list(ent0["fp"])
            fp[5] = int(fp[5]) + 9999
            ent0["fp"] = tuple(fp)
            raised = False
            err = None
            try:
                M510.begin_unit(args.host, stem, 1, cache=cache)
                M510.set_tag("ME", expected_dir_key=None, dir_kind=None,
                             capture_fp=False, capture_film=False, ledger=False, nocache=False)
                render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                                 power_of_two=False, seed=1, denoise_no_gbuffer=False,
                                 params=pipeline.params)
                torch.cuda.synchronize()
            except Exception as exc:
                raised = True
                err = repr(exc)[:200]
            rej["wrong_camera_index"] = {"raised": raised, "error": err,
                                         "note": "cached N fingerprint camera_idx corrupted"}
        except Exception as exc:
            rej["wrong_camera_index"] = {"raised": False, "setup_error": repr(exc)[:200]}
        rej["all_raised"] = bool(all(rej[k].get("raised") for k in
                                     ("shuffled_indices", "wrong_direction_key",
                                      "wrong_camera_index")))
        with open(os.path.join(args.outdir, "reject510.json"), "w") as fh:
            json.dump(rej, fh, indent=1)
        print("[reject510]", rej, flush=True)
    out["elapsed_s"] = time.time() - t_probe
    with open(os.path.join(args.outdir, f"closure510_{args.host}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[closure510 {args.host}] DONE elapsed {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
