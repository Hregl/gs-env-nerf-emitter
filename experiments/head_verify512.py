"""§5.12 native closure probe and diagnostic route verification (both hosts).

For frames 0004,0078,0116,0128 seed 1, one 64-spp native batch renders modes
J, JC, CT, CZ, UC, UO with the ledger hook on head_mix512.  Verifies:
  * pre-light T, labels, active indices, film counts exact across modes;
  * CT/CZ partition of C (literal w>0 & T!=0; 1e-12 sensitivity reported),
    joint exactness with JC rows, C_blocked decomposition, touch columns;
  * UC/UO disjoint partition of all rows and exact emission replacement;
  * raw film reconstruction from per-row T*L, algebraic J+JC=CT+CZ closure;
  * per-label actual rows and signed/absolute Y, square sums;
  * optional cached vs no-cache exactness in the same process.
Outputs results/head_shared_512/validation/verify512_{host}_{tag}.json.
"""
import argparse, gc, hashlib, json, os, sys, time
import cv2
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
Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
HW = 512 * 512
MODES = ["J", "JC", "CT", "CZ", "UC", "UO"]
LEDGER = ["I_obj", "I_cam", "B", "R_shell", "R_other",
          "C_blocked", "C_shell", "C_other"]
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
NEAR_FIRST = 4605


def rel_l1(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def film_recon(ctx, raw_native):
    T = np.asarray(ctx["pre_T_active"])
    L = np.asarray(ctx["L_active"])
    pix = np.asarray(ctx["pix"]).astype(np.int64)
    inr = np.asarray(ctx["inrange"])
    boxw = np.asarray(ctx["boxw"]).astype(np.float64)
    counts = np.asarray(ctx["counts"]).astype(np.float64)
    acc = np.zeros((HW, 3), np.float64)
    CH = 1 << 21
    n = len(T)
    for st in range(0, n, CH):
        en = min(st + CH, n)
        m = inr[st:en]
        if not m.any():
            continue
        p = pix[st:en][m]
        w = (T[st:en][m].astype(np.float64) * L[st:en][m].astype(np.float64)
             * boxw[st:en][m, None])
        for c in range(3):
            acc[:, c] += np.bincount(p, weights=w[:, c], minlength=HW)
    rec = (acc / np.maximum(counts, 1)[:, None]).reshape(512, 512, 3)
    rn = raw_native.astype(np.float64)
    return {"rel_l1_full": rel_l1(rec, rn),
            "rel_l1_fg": None,
            "max_abs_full": float(np.abs(rec - rn).max()),
            "den_full": float(np.abs(rn).sum()),
            "counts": {k: ctx.get(k) for k in ()}}


def row_stats(ctx, mask):
    """Per-label actual rows, signed/abs Y, RGB/square sums in image space D=T*(Lout-LJ)."""
    T = np.asarray(ctx["pre_T_active"], np.float64)
    LJ = np.asarray(ctx["L_J"], np.float64)
    LO = np.asarray(ctx["L_active"], np.float64)
    labels = np.asarray(ctx["labels"]).astype(np.int64)
    D = T * (LO - LJ)
    yd = D @ Y
    pix = np.asarray(ctx["pix"]).astype(np.int64)
    inr = np.asarray(ctx["inrange"])
    counts = np.asarray(ctx["counts"]).astype(np.int64)
    out = {}
    for li, name in enumerate(LEDGER):
        m = labels == li
        if not m.any():
            out[name] = {"n": 0, "selected": 0, "deposited_pixels": 0,
                         "signedY": 0.0, "absY": 0.0, "sumsqY": 0.0,
                         "sumsq_rgb": 0.0}
            continue
        Dm = D[m]; ydm = yd[m]
        selected = int((mask[m]).sum())
        mp = m & inr
        ppix = np.unique(pix[mp]) if mp.any() else np.array([], np.int64)
        dep = {}
        if mp.any():
            # deposited per-pixel image D_p = mean over samples deposited in p
            acc = np.zeros((HW, 3), np.float64)
            pp = pix[mp]
            Dp = Dm[inr[m]]
            for c in range(3):
                acc[:, c] = np.bincount(pp, weights=Dp[:, c], minlength=HW)
            cnt = counts.astype(np.float64)
            nz = counts > 0
            img = np.zeros((HW, 3), np.float64)
            img[nz] = acc[nz] / cnt[nz, None]
            yi = img @ Y
            nzp = nz & (np.abs(img).sum(1) > 0)
            dep = {
                "n_pixels_nonzero": int(nzp.sum()),
                "sum_rgb": img.sum(0).tolist(),
                "sum_signed_Y": float(yi.sum()),
                "sum_abs_Y": float(np.abs(yi).sum()),
                "sum_Y_absrgb": float((np.abs(img) @ Y).sum()),
                "sumsq_rgb": float((img * img).sum()),
                "sumsq_Y": float((yi * yi).sum()),
            }
        out[name] = {
            "n": int(m.sum()), "selected": selected,
            "deposited_pixels": int(len(ppix)),
            "deposited_samples": int(counts[ppix].sum()) if len(ppix) else 0,
            "signedY": float(ydm.sum()), "absY": float(np.abs(ydm).sum()),
            "Y_absrgb": float((np.abs(Dm) @ Y).sum()),
            "abs_rgb": np.abs(Dm).sum(0).tolist(),
            "signed_rgb": Dm.sum(0).tolist(),
            "sumsq_rgb": float((Dm * Dm).sum()),
            "sumsqY": float((ydm * ydm).sum()),
            "n_nonzero_transport": int((np.any(T[m] != 0, axis=1) &
                                        np.any(Dm != 0, axis=1)).sum()),
            "n_nonzero_delta": int((np.any(Dm != 0, axis=1)).sum()),
            "deposited_image": dep,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--frames", default="0004,0078,0116,0128")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--out", default="")
    ap.add_argument("--compare-uncached", action="store_true")
    args = ap.parse_args()
    frames = [x.strip() for x in args.frames.split(",") if x.strip()]
    out_path = args.out or (ROOT + f"/results/head_shared_512/validation/"
                            f"verify512_{args.host}{'_uncached' if args.compare_uncached else ''}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    t0 = time.time()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import head_light59 as HL
    import head_dir59 as D59
    import head_mix512 as M
    import regions512 as R512
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator

    lock = json.load(open(ROOT + "/results/head_shared_512/lights512.lock.json", encoding="utf-8"))
    e_su = np.load(lock["lights"]["SU"]["e_path"], allow_pickle=False)
    e_j = np.load(lock["lights"]["J"]["e_path"], allow_pickle=False)
    delta_su = np.zeros((len(e_j) + 13, 3), np.float64)
    delta_su[:len(e_su)] = e_su - e_j
    active_cols = np.load(ROOT + "/results/head_shared_512/blocks/active_cols.npy",
                          allow_pickle=False)
    active_any = active_cols.any(0)

    d = HL.setup_host(args.host, HL.LIGHT, attach_nerf=(args.host == "gs"))
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    if int(d["step"]) != 2319:
        raise SystemExit("host step")
    M.install(env, HL.TABLE)
    M.set_su_delta(delta_su)
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    Jpath = ROOT + "/results/head_direction_59/lights/J.npz"
    info = D59.install_dir(env, Jpath)
    if info["kind"] != "J" or info["key"] != JKEY:
        raise SystemExit("J direction binding")
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    out = {"host": args.host, "seed": args.seed, "spp": args.spp,
           "frames": frames, "step": int(d["step"]),
           "compare_uncached": bool(args.compare_uncached),
           "records": {}, "checks": {}}

    def run_pass(frame, use_cache):
        j = stem2j[frame]
        idx_img = int(dm.cached_train[j].get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx_img)
        rot.apply_mi_sensor(sensor, idx_img)
        mask = HL.load_mask(frame, dm, cv2)
        cache = {"entries": {}} if use_cache else None
        M.begin_unit(args.host, frame, args.seed, cache=cache)
        raws, ctxs, stats = {}, {}, {}
        for mode in MODES:
            sink = []
            M.set_tag(mode, expected_dir_key=JKEY, dir_kind="J",
                      capture_fp=False, capture_film=False, ledger=True,
                      nocache=not use_cache, ledger_sink=sink.append)
            t = time.perf_counter()
            raw = render_aggregate(scene, sensor=sensor, spp=args.spp,
                                   spp_per_batch=args.spp, power_of_two=False,
                                   seed=args.seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            tw = time.perf_counter() - t
            if len(sink) != 1:
                raise SystemExit(f"expected one ctx {frame} {mode} got {len(sink)}")
            ctx = sink[0]
            st = json.loads(json.dumps(M.MIX["stats"], default=str))
            rn = np.asarray(raw, np.float32)[..., :3]
            raws[mode] = rn
            ctxs[mode] = ctx
            stats[mode] = st
            print(f"[verify512 {args.host} {frame} cache={use_cache}] {mode} "
                  f"wall={tw:.1f}s raw_mean={rn.mean():.6f}", flush=True)
            del raw
            gc.collect()
            torch.cuda.empty_cache()
        return raws, ctxs, stats, mask

    def analyze(frame, raws, ctxs, stats, mask):
        rec = {"group": rots[stem2j[frame]], "modes": {}, "checks": {}}
        base = ctxs["J"]
        T0 = np.asarray(base["pre_T_active"])
        LJ0 = np.asarray(base["L_J"])
        lab0 = np.asarray(base["labels"])
        inside0 = np.asarray(base["inside"], bool)
        obj0 = np.asarray(base["obj"], bool)
        pix0 = np.asarray(base["pix"]).astype(np.int64)
        inr0 = np.asarray(base["inrange"], bool)
        box0 = np.asarray(base["boxw"], bool)
        cnt0 = np.asarray(base["counts"])
        idx0 = None if base.get("idx") is None else np.asarray(base["idx"])
        touch_lit = np.asarray(ctxs["CT"]["touch_lit"], bool)
        touch_12 = np.asarray(ctxs["CT"]["touch_1e12"], bool)
        Tnz = np.any(T0 != 0, axis=1)
        Tnz12 = np.max(np.abs(T0), axis=1) > 1e-12
        C = lab0 >= 5
        exp_sel = {
            "J": np.zeros(len(lab0), bool),
            "JC": C.copy(),
            "CT": C & touch_lit & Tnz,
            "CZ": C & ~(touch_lit & Tnz),
            "UC": ~obj0,
            "UO": obj0.copy(),
        }
        # label/transport/film consistency and exact routes for all modes
        for mode in MODES:
            ctx = ctxs[mode]; st = stats[mode]
            T = np.asarray(ctx["pre_T_active"])
            lab = np.asarray(ctx["labels"])
            sel = np.asarray(ctx["sel_route"], bool)
            ex = (sel if mode in ("UC", "UO") else
                  np.asarray(ctx["expected_sel"], bool))
            elim = bool(np.array_equal(T, T0))
            leq = bool(np.array_equal(lab, lab0))
            pix_eq = bool(np.array_equal(np.asarray(ctx["pix"]).astype(np.int64), pix0))
            inr_eq = bool(np.array_equal(np.asarray(ctx["inrange"]), inr0))
            box_eq = bool(np.array_equal(np.asarray(ctx["boxw"]), box0))
            cnt_eq = bool(np.array_equal(np.asarray(ctx["counts"]), cnt0))
            idx_eq = (idx0 is None and ctx.get("idx") is None) or (
                idx0 is not None and ctx.get("idx") is not None and
                np.array_equal(np.asarray(ctx["idx"]), idx0))
            sel_ok = bool(np.array_equal(sel, ex) and
                          np.array_equal(sel, exp_sel[mode]))
            Lout = np.asarray(ctx["L_active"])
            LJ = np.asarray(ctx["L_J"])
            if np.any(~sel):
                uns_max = float(np.abs(
                    Lout[~sel].astype(np.float64) - LJ[~sel].astype(np.float64)).max())
                uns_bit = bool(np.array_equal(Lout[~sel], LJ[~sel]))
            else:
                uns_max, uns_bit = 0.0, True
            if mode in ("UC", "UO"):
                ds = np.asarray(ctx["su_delta_rows"], np.float64)
                got = Lout.astype(np.float64) - LJ.astype(np.float64)
                want = np.where(sel[:, None], ds, 0.0)
                sel_model_max = float(np.abs(got - want).max())
                exp_out_sel = (LJ[sel].astype(np.float64) + ds[sel]).astype(np.float32) if sel.any() else LJ[sel]
                sel_model_bit = bool(np.array_equal(Lout[sel], exp_out_sel) and
                                     np.array_equal(Lout[~sel], LJ[~sel]))
            else:
                sel_model_max, sel_model_bit = 0.0, True
            rec["modes"][mode] = {
                "raw_mean": float(np.asarray(raws[mode], np.float64).mean()),
                "film_recon": film_recon(ctx, raws[mode]),
                "source_rows": st.get("source_rows"),
                "source_calls": st.get("source_calls"),
                "selected_rows": int(st.get("selected_rows", 0)),
                "cache": st.get("cache"),
                "dir_calls": st.get("dir_calls"),
                "T_equal_J": elim, "labels_equal_J": leq,
                "pix_equal_J": pix_eq, "inrange_equal_J": inr_eq,
                "boxw_equal_J": box_eq, "counts_equal_J": cnt_eq,
                "idx_equal_J": idx_eq, "selection_exact": sel_ok,
                "unselected_vs_J_maxabs": uns_max,
                "unselected_vs_J_bitwise": uns_bit,
                "ucuo_model_vs_ctx_maxabs": sel_model_max,
                "ucuo_model_vs_ctx_bitwise": sel_model_bit,
                "row_stats": {m: row_stats(ctx, exp_sel[m]) for m in (mode,)},
                "diag": st.get("diag"),
                "partition511": st.get("partition511"),
                "detail": st.get("detail") if mode in ("J",) else None,
                "film_record": (st.get("film_batches") or [None])[0],
            }
        # cross-mode JC / CT / CZ row exactness
        Ljc = np.asarray(ctxs["JC"]["L_active"])
        Lct = np.asarray(ctxs["CT"]["L_active"])
        Lcz = np.asarray(ctxs["CZ"]["L_active"])
        Ljj = np.asarray(ctxs["J"]["L_J"])
        sel_jc, sel_ct, sel_cz = exp_sel["JC"], exp_sel["CT"], exp_sel["CZ"]
        cross = {
            "CT_CZ_disjoint": bool(not np.any(sel_ct & sel_cz)),
            "CT_union_CZ_eq_C": bool(np.array_equal(sel_ct | sel_cz, sel_jc)),
            "CT_subset_JC": bool(not np.any(sel_ct & ~sel_jc)),
            "CZ_subset_JC": bool(not np.any(sel_cz & ~sel_jc)),
            "CT_vs_JC_sel_maxabs": float(np.abs(
                Lct[sel_ct].astype(np.float64) - Ljc[sel_ct].astype(np.float64)).max()) if sel_ct.any() else 0.0,
            "CZ_vs_JC_sel_maxabs": float(np.abs(
                Lcz[sel_cz].astype(np.float64) - Ljc[sel_cz].astype(np.float64)).max()) if sel_cz.any() else 0.0,
            "CT_vs_JC_sel_bitwise": bool(np.array_equal(Lct[sel_ct], Ljc[sel_ct])),
            "CZ_vs_JC_sel_bitwise": bool(np.array_equal(Lcz[sel_cz], Ljc[sel_cz])),
        }
        # UC/UO disjoint full partition
        sel_uc, sel_uo = exp_sel["UC"], exp_sel["UO"]
        cross["UC_UO_disjoint"] = bool(not np.any(sel_uc & sel_uo))
        cross["UC_union_UO_all"] = bool((sel_uc | sel_uo).all())
        # C_blocked decomposition from base diag/detail and thresholds
        diag = stats["CT"].get("diag", {})
        cross["touch_cols_count"] = len(diag.get("touch_cols", []))
        tcols = np.asarray(diag.get("touch_cols", []), np.int64)
        cross["touch_cols_active_training"] = (
            int(active_any[tcols].sum()) if len(tcols) else 0)
        cross["touch_cols_all_active"] = bool(len(tcols) == 0 or active_any[tcols].all())
        cross["C_rows"] = int(C.sum())
        cross["CT_rows_from_ctx"] = int(sel_ct.sum())
        cross["CZ_rows_from_ctx"] = int(sel_cz.sum())
        cross["CT_1e12_rows_from_ctx"] = int((C & touch_12 & Tnz12).sum())
        cross["CZ_1e12_rows_from_ctx"] = int((C & ~(touch_12 & Tnz12)).sum())
        cross["diag_CT_rows"] = int(diag.get("CT_rows", 0))
        cross["diag_CZ_rows"] = int(diag.get("CZ_rows", 0))
        cross["diag_CT1e12_rows"] = int(diag.get("CT1e12_rows", 0))
        cross["diag_CZ1e12_rows"] = int(diag.get("CZ1e12_rows", 0))
        cross["ct_cz_1e12_threshold"] = {
            "CT_diff_vs_literal": int(diag.get("CT_rows", 0)) - int(diag.get("CT1e12_rows", 0)),
            "CZ_diff_vs_literal": int(diag.get("CZ_rows", 0)) - int(diag.get("CZ1e12_rows", 0)),
        }
        cbd = diag.get("C_blocked_detail", {})
        cross["C_blocked_detail"] = cbd
        cross["C_blocked_detail_sum_ok"] = bool(
            sum(int(cbd.get(k, 0)) for k in
                ("near_to_shell", "two_near", "cutoff", "zero_transport", "other"))
            == int(cbd.get("total", 0)))
        cross["C_blocked_matches_partition"] = bool(
            int(cbd.get("total", 0)) == int((stats["CT"].get("partition511") or {}).get("C_blocked", 0)))
        # algebraic raw closure J + JC = CT + CZ (regions512 convention: full=JC)
        clo_full = R512.closure(raws["J"], raws["JC"], raws["CT"], raws["CZ"],
                                np.ones((512, 512), bool))
        clo_fg = R512.closure(raws["J"], raws["JC"], raws["CT"], raws["CZ"], mask)
        cross["raw_closure_J_JC_eq_CT_CZ"] = {
            "full": clo_full, "fg": clo_fg,
            "recon_fg": {"J": rel_l1(raws["J"][mask], raws["J"][mask]),
                         "max_abs_full": float(np.abs((raws["J"].astype(np.float64) +
                          raws["JC"].astype(np.float64)) - (raws["CT"].astype(np.float64) +
                          raws["CZ"].astype(np.float64))).max())},
        }
        rec["cross"] = cross
        rec["checks"] = {
            "all_T_equal": all(rec["modes"][m]["T_equal_J"] for m in MODES),
            "all_labels_equal": all(rec["modes"][m]["labels_equal_J"] for m in MODES),
            "all_film_same": all(rec["modes"][m][k] for m in MODES for k in
                                 ("pix_equal_J", "inrange_equal_J", "boxw_equal_J",
                                  "counts_equal_J", "idx_equal_J")),
            "all_selection_exact": all(rec["modes"][m]["selection_exact"] for m in MODES),
            "all_unselected_bitwise_J": all(rec["modes"][m]["unselected_vs_J_bitwise"] for m in MODES),
            "ucuo_model_exact": all(rec["modes"][m]["ucuo_model_vs_ctx_bitwise"]
                                    for m in ("UC", "UO")),
            "ct_cz_exact": bool(cross["CT_CZ_disjoint"] and cross["CT_union_CZ_eq_C"] and
                                cross["CT_vs_JC_sel_bitwise"] and cross["CZ_vs_JC_sel_bitwise"]),
            "uc_uo_partition_exact": bool(cross["UC_UO_disjoint"] and cross["UC_union_UO_all"]),
            "cblock_decomp_ok": bool(cross["C_blocked_detail_sum_ok"] and
                                     cross["C_blocked_matches_partition"]),
            "diag_counts_match": bool(cross["CT_rows_from_ctx"] == cross["diag_CT_rows"] and
                                      cross["CZ_rows_from_ctx"] == cross["diag_CZ_rows"]),
            "raw_closure_full_le_1e4": bool(clo_full["base_rel"] <= 1e-4),
            "raw_closure_fg_le_1e4": bool(clo_fg["base_rel"] <= 1e-4),
            "film_recon_ok": all(
                (rec["modes"][m]["film_recon"]["rel_l1_full"] is not None and
                 rec["modes"][m]["film_recon"]["rel_l1_full"] <= 1e-4) for m in MODES),
        }
        rec["all_ok"] = bool(all(rec["checks"].values()))
        return rec

    all_ok = True
    for frame in frames:
        raws, ctxs, stats, mask = run_pass(frame, use_cache=True)
        rec = analyze(frame, raws, ctxs, stats, mask)

        def h16(a):
            return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]

        sig = {}
        for m in MODES:
            sig[m] = {
                "sel_sha16": h16(np.asarray(ctxs[m]["sel_route"], np.uint8)),
                "sel_n": int(np.asarray(ctxs[m]["sel_route"], bool).sum()),
                "T_sha16": h16(np.asarray(ctxs[m]["pre_T_active"], np.float32)),
            }
        del ctxs
        gc.collect(); torch.cuda.empty_cache()
        if args.compare_uncached:
            raw2, ctx2, st2, _ = run_pass(frame, use_cache=False)
            unc = {}
            for m in MODES:
                a = np.asarray(raws[m], np.float64)
                b = np.asarray(raw2[m], np.float64)
                sel_h = h16(np.asarray(ctx2[m]["sel_route"], np.uint8))
                T_h = h16(np.asarray(ctx2[m]["pre_T_active"], np.float32))
                unc[m] = {
                    "raw_rel_l1": rel_l1(a, b),
                    "raw_max_abs": float(np.abs(a - b).max()),
                    "raw_bitwise": bool(np.array_equal(raws[m], raw2[m])),
                    "sel_equal": bool(sel_h == sig[m]["sel_sha16"] and
                                      int(np.asarray(ctx2[m]["sel_route"], bool).sum()) == sig[m]["sel_n"]),
                    "T_equal": bool(T_h == sig[m]["T_sha16"]),
                    "T_sha16": T_h,
                    "source_rows_equal": stats[m].get("source_rows") == st2[m].get("source_rows"),
                    "cache_disabled": not bool(st2[m].get("cache", {}).get("enabled", False)),
                }
            rec["uncached"] = unc
            rec["checks"]["uncached_exact"] = bool(all(
                v["raw_rel_l1"] is not None and v["raw_rel_l1"] <= 1e-4 and
                v["raw_max_abs"] <= 1e-5 and v["cache_disabled"] and v["sel_equal"] and
                v["T_equal"] for v in unc.values()))
            rec["uncached_bitwise_all"] = bool(all(v["raw_bitwise"] for v in unc.values()))
            rec["all_ok"] = bool(all(rec["checks"].values()))
            del raw2, ctx2, st2
            gc.collect(); torch.cuda.empty_cache()
        out["records"][frame] = rec
        all_ok = all_ok and rec["all_ok"]
        print(f"[verify512 {args.host} {frame}] all_ok={rec['all_ok']} "
              f"checks={rec['checks']}", flush=True)
        del raws, stats
        gc.collect(); torch.cuda.empty_cache()
    out["all_ok"] = bool(all_ok)
    out["elapsed_s"] = float(time.time() - t0)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"[verify512 {args.host}] DONE all_ok={all_ok} elapsed={out['elapsed_s']:.1f}s {out_path}",
          flush=True)


if __name__ == "__main__":
    main()
