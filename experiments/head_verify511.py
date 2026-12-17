"""§5.11 native closure probe, B/R/C ledger and rejection tests.

For both hosts and the 8 probe frames (0004,0104,0128,0166 primary;
0041,0054,0116,0078 extended), seed 1, one 64-spp batch, renders natively in
modes A, N, J, JB, JR, JE, JC, JBC, JRC, JEC with ledger capture, exact pre-light
T and actual route outputs.  The in-process row cache is shared across modes
within the same unit (validated separately uncached on 4 frames x 2 hosts).
Outputs results/head_partition_511/closure511_{gs,nerf}.json and reject511.json.
"""
import argparse
import gc
import json
import os
import sys
import time

import av  # noqa: F401,E402
import cv2
import numpy as np
import torch

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")

Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
Y32 = Y.astype(np.float32)
HW = 512 * 512
PRIMARY = ["0004", "0104", "0128", "0166"]
EXTENDED = ["0041", "0054", "0116", "0078"]
MODES = ["A", "N", "J", "JB", "JR", "JE", "JC", "JBC", "JRC", "JEC"]
MIXED = ["JB", "JR", "JE", "JC", "JBC", "JRC", "JEC"]
NEAR_FIRST = 4605
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
LEDGER = ["I_obj", "I_cam", "B", "R_shell", "R_other",
          "C_blocked", "C_shell", "C_other"]
OLD_OUTSIDE = {
    "gs": {"near_rows": 1960393, "keep_false": 1960393, "overlap_shell": 80061},
    "nerf": {"near_rows": 1928597, "keep_false": 1928597, "overlap_shell": 85175},
}


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def film_recon(ctx, raw_native, mask):
    """Reconstruct raw linear image from per-row T*L with box weights and
    deposited per-pixel counts (GPU float32 scatter; CPU double fallback)."""
    T = ctx["pre_T_active"]
    L = ctx["L_active"]
    pix = ctx["pix"]
    inr = ctx["inrange"]
    boxw = ctx["boxw"]
    counts = ctx["counts"]
    fr = ctx["film_record"]
    try:
        dev = "cuda"
        Tg = torch.from_numpy(np.ascontiguousarray(T)).to(dev)
        Lg = torch.from_numpy(np.ascontiguousarray(L)).to(dev)
        pixg = torch.from_numpy(np.ascontiguousarray(pix.astype(np.int64))).to(dev)
        inrg = torch.from_numpy(np.ascontiguousarray(inr)).to(dev)
        bwg = torch.from_numpy(np.ascontiguousarray(boxw.astype(np.float32))).to(dev)
        acc = torch.zeros((3, HW), dtype=torch.float32, device=dev)
        CH = 1 << 21
        n = len(T)
        for st in range(0, n, CH):
            en = min(st + CH, n)
            w = (Tg[st:en] * Lg[st:en]) * bwg[st:en, None]
            m = inrg[st:en]
            pp = pixg[st:en][m]
            ww = w[m]
            for c in range(3):
                acc[c].scatter_add_(0, pp, ww[:, c])
        cnt = torch.from_numpy(np.maximum(counts, 1).astype(np.float32)).to(dev)
        rec = (acc / cnt[None, :]).T.cpu().numpy().reshape(512, 512, 3).astype(np.float64)
        del Tg, Lg, pixg, inrg, bwg, acc, cnt
    except Exception:
        acc = np.zeros((HW, 3), np.float64)
        CH = 1 << 21
        n = len(T)
        for st in range(0, n, CH):
            en = min(st + CH, n)
            w = (T[st:en].astype(np.float64) * L[st:en].astype(np.float64)
                 * boxw[st:en].astype(np.float64)[:, None])
            m = inr[st:en]
            p = pix[st:en][m]
            for c in range(3):
                acc[:, c] += np.bincount(p, weights=w[m, c], minlength=HW)
        cnt = np.maximum(counts, 1).astype(np.float64)[:, None]
        rec = (acc / cnt).reshape(512, 512, 3)
    rn = raw_native.astype(np.float64)
    return {
        "rel_l1_full": rel_l1(rec, rn), "rel_l1_fg": rel_l1(rec[mask], rn[mask]),
        "max_abs_full": float(np.abs(rec - rn).max()),
        "max_abs_fg": float(np.abs(rec[mask] - rn[mask]).max()),
        "den_full": float(np.abs(rn).sum()), "den_fg": float(np.abs(rn[mask]).sum()),
        "counts": {k: fr.get(k) for k in (
            "count_min", "count_max", "count_ne_64", "count_zero",
            "out_of_range", "uv_mismatch", "box_weight_not_one",
            "rw_not_one", "inrange", "uv_sha16", "counts_sha16")},
    }


def select_mask(tag, labels):
    import split511
    p = {"E": (labels >= 2) & (labels <= 4),
         "B": labels == 2, "R": (labels == 3) | (labels == 4),
         "C": labels >= 5}
    return split511.select_N(tag, p)


def ledger_rows(T, LJ, Lout, labels):
    """Per-label light/path aggregates (GPU float32 compute, float64 accum)."""
    import torch
    dev = "cuda"
    Tg = torch.from_numpy(np.ascontiguousarray(T)).to(dev)
    LJg = torch.from_numpy(np.ascontiguousarray(LJ)).to(dev)
    Loutg = torch.from_numpy(np.ascontiguousarray(Lout)).to(dev)
    lab_g = torch.from_numpy(np.ascontiguousarray(labels)).to(dev)
    Yt = torch.tensor(Y32, dtype=torch.float32, device=dev)
    out = {}
    CH = 1 << 21
    present = [int(x) for x in np.unique(labels) if int(x) < 8]
    acc = {li: {
        "n": 0, "J_absY": 0.0, "J_signedY": 0.0, "J_abs_rgb": [0.0, 0.0, 0.0],
        "absY": 0.0, "signedY": 0.0, "Y_absrgb": 0.0,
        "abs_rgb": [0.0, 0.0, 0.0], "signed_rgb": [0.0, 0.0, 0.0],
        "sumsq_rgb": 0.0, "sumsq_Y": 0.0,
        "J_sumsq_Y": 0.0, "T_absY": 0.0, "T_signedY": 0.0,
        "n_nonzero_delta": 0, "n_nonzero_T": 0,
    } for li in present}
    n = len(labels)
    for st in range(0, n, CH):
        en = min(st + CH, n)
        tc = Tg[st:en]
        ljc = LJg[st:en]
        loc = Loutg[st:en]
        D = tc * (loc - ljc)
        yd = D @ Yt
        TJ = tc * ljc
        yj = TJ @ Yt
        TY = tc @ Yt
        labs = lab_g[st:en]
        for li in present:
            m = labs == int(li)
            cnt = int(m.sum().item())
            if cnt == 0:
                continue
            Dm = D[m]
            ydm = yd[m]
            absD = Dm.abs()
            lJm = ljc[m]
            yjm = yj[m]
            Tm = tc[m]
            ytm = TY[m]
            vals = torch.stack([
                torch.tensor(float(cnt), dtype=torch.float32, device=dev),
                yjm.abs().sum(), yjm.sum(),
                lJm.abs().sum(0)[0], lJm.abs().sum(0)[1], lJm.abs().sum(0)[2],
                ydm.abs().sum(), ydm.sum(), (absD @ Yt).sum(),
                absD.sum(0)[0], absD.sum(0)[1], absD.sum(0)[2],
                Dm.sum(0)[0], Dm.sum(0)[1], Dm.sum(0)[2],
                (Dm * Dm).sum(), (ydm * ydm).sum(), (yjm * yjm).sum(),
                ytm.abs().sum(), ytm.sum(),
                torch.any(Dm != 0, dim=1).float().sum(),
                torch.any(Tm != 0, dim=1).float().sum(),
            ]).double().cpu().tolist()
            r = acc[li]
            r["n"] += int(vals[0])
            r["J_absY"] += float(vals[1])
            r["J_signedY"] += float(vals[2])
            r["J_abs_rgb"] = [r["J_abs_rgb"][c] + float(vals[3 + c]) for c in range(3)]
            r["absY"] += float(vals[6])
            r["signedY"] += float(vals[7])
            r["Y_absrgb"] += float(vals[8])
            r["abs_rgb"] = [r["abs_rgb"][c] + float(vals[9 + c]) for c in range(3)]
            r["signed_rgb"] = [r["signed_rgb"][c] + float(vals[12 + c]) for c in range(3)]
            r["sumsq_rgb"] += float(vals[15])
            r["sumsq_Y"] += float(vals[16])
            r["J_sumsq_Y"] += float(vals[17])
            r["T_absY"] += float(vals[18])
            r["T_signedY"] += float(vals[19])
            r["n_nonzero_delta"] += int(vals[20])
            r["n_nonzero_T"] += int(vals[21])
            del Dm, ydm, absD, lJm, yjm, Tm, ytm, vals
        del D, yd, TJ, yj, TY, tc, ljc, loc, labs
    del Tg, LJg, Loutg, lab_g, Yt
    for li in present:
        out[LEDGER[li]] = acc[li]
    return out


def mode_region_from_labels(labels):
    out = {}
    for i, name in enumerate(LEDGER):
        out[name] = int((labels == i).sum())
    out["E"] = out["B"] + out["R_shell"] + out["R_other"]
    out["C"] = out["C_blocked"] + out["C_shell"] + out["C_other"]
    out["EU"] = out["E"] + out["C"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--frames", default=",".join(PRIMARY + EXTENDED))
    ap.add_argument("--outdir", default=ROOT + "/results/head_partition_511")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip-reject", action="store_true")
    args = ap.parse_args()
    frames = [x.strip() for x in args.frames.split(",") if x.strip()]
    t_probe = time.time()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import head_light59 as HL
    import head_dir59 as D59
    import head_mix511 as M511
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq

    d = HL.setup_host(args.host, HL.LIGHT, attach_nerf=(args.host == "gs"))
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    M511.install(env, HL.TABLE)
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    Jpath = os.path.join(HL.OUT, "lights", "J.npz")
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    out = {"host": args.host, "step": int(d["step"]), "spp": args.spp,
           "seed": args.seed, "frames": {}, "aggregate": {}, "checks": {}}
    agg_part = {name: 0 for name in LEDGER}
    old_near = 0
    old_overlap = 0
    old_B_overlap = 0
    old_keepfalse = 0

    def reset_direction():
        qc2 = getattr(env.gs_env, "_shell_cuda", None)
        if qc2 is not None and qc2.dir_key is not None:
            qc2.clear_direction()

    for stem in frames:
        t_unit = time.time()
        j = stem2j[stem]
        idx_img = int(dm.cached_train[j].get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx_img)
        rot.apply_mi_sensor(sensor, idx_img)
        obs = dm.cached_train[j]["image"].float().numpy()[..., :3]
        mask = HL.load_mask(stem, dm, cv2)
        raw_by = {}
        rec_by = {}
        fp_by = {}
        film_by = {}
        st_by = {}
        detail_J = None
        base_ref = None
        L_N = None
        L_A = None
        outside_j = None
        cache = {"entries": {}}
        M511.begin_unit(args.host, stem, args.seed, cache=cache)
        dir_state = None
        for mode in MODES:
            if mode in ("A", "N"):
                reset_direction()
                key, kind = None, None
            else:
                if dir_state is None:
                    info = D59.install_dir(env, Jpath)
                    if info["kind"] != "J" or info["key"] != JKEY:
                        raise SystemExit("J direction binding check failed")
                    dir_state = (info["key"], "J")
                key, kind = dir_state
            sink = []
            M511.MIX["reject"] = None
            M511.set_tag(mode, expected_dir_key=key, dir_kind=kind,
                         capture_fp=False, capture_film=False, ledger=True,
                         nocache=False, ledger_sink=sink.append)
            t0 = time.perf_counter()
            raw = render_aggregate(scene, sensor=sensor, spp=args.spp,
                                   spp_per_batch=args.spp, power_of_two=False,
                                   seed=args.seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            tw = time.perf_counter() - t0
            rn = np.asarray(raw, np.float32)[..., :3]
            if len(sink) != 1:
                raise SystemExit(f"expected one ctx per mode, got {len(sink)}")
            ctx = sink[0]
            st = json.loads(json.dumps(M511.MIX["stats"], default=str))
            if len(st.get("fingerprints", [])) != 1:
                raise SystemExit("missing fingerprint")
            fp = st["fingerprints"][0]
            raw_by[mode] = rn
            fp_by[mode] = fp
            st_by[mode] = st
            film_by[mode] = (st.get("film_batches") or [None])[0]
            T = ctx.get("pre_T_active")
            Lout = ctx.get("L_active")
            rec = {"wall_s": tw, "raw_mean": float(rn.mean()),
                   "source_rows": st.get("source_rows"),
                   "source_calls": st.get("source_calls"),
                   "regions": st.get("regions"),
                   "partition511": st.get("partition511"),
                   "cache": st.get("cache"), "dir_calls": st.get("dir_calls"),
                   "strategy_mismatch": st.get("strategy_mismatch"),
                   "region_mismatch": st.get("region_mismatch"),
                   "film_recon": film_recon(ctx, rn, mask),
                   "fp": fp, "film_record": film_by[mode]}
            if mode in ("J", "JClear") or mode in MIXED:
                labels = np.asarray(ctx.get("labels"))
                if base_ref is None:
                    if mode != "J":
                        raise SystemExit("J reference missing before mixed modes")
                    base_ref = {
                        "labels": labels.copy(), "T": np.asarray(T).copy(),
                        "LJ": np.asarray(ctx["L_J"]).copy(),
                        "inside": np.asarray(ctx["inside"]).copy(),
                        "obj": np.asarray(ctx["obj"]).copy(),
                        "pix": np.asarray(ctx["pix"]).copy(),
                        "inrange": np.asarray(ctx["inrange"]).copy(),
                        "boxw": np.asarray(ctx["boxw"]).copy(),
                        "counts": np.asarray(ctx["counts"]).copy(),
                        "idx": (np.asarray(ctx["idx"]).copy()
                                if ctx.get("idx") is not None else None),
                    }
                    detail_J = st.get("detail")
                    # exact outside near/keepfalse/overlap from actual J aux
                    ids = np.asarray(ctx["ids_j"])
                    valid = np.asarray(ctx["valid_j"]).astype(bool)
                    keep = np.asarray(ctx["keep"]).astype(bool)
                    near_hit = valid & (ids >= NEAR_FIRST)
                    shell_hit = valid & (ids < NEAR_FIRST) & (ids != 0) | (
                        valid & (ids >= 0) & (ids < NEAR_FIRST))
                    shell_hit = valid & (ids >= 0) & (ids < NEAR_FIRST)
                    outside = labels >= 2
                    kf_near = outside & (~keep) & near_hit.any(1)
                    ov = kf_near & shell_hit.any(1)
                    b_mask = labels == 2
                    cb_mask = labels == 5
                    outside_j = {
                        "near_rows_keepfalse": int(kf_near.sum()),
                        "overlap_shell": int(ov.sum()),
                        "B_overlap_shell": int((ov & b_mask).sum()),
                        "C_blocked_overlap_shell": int((ov & cb_mask).sum()),
                        "B_total": int(b_mask.sum()),
                        "C_blocked_total": int(cb_mask.sum()),
                        "near_rows_keepfalse_B": int((kf_near & b_mask).sum()),
                        "near_rows_keepfalse_C": int((kf_near & cb_mask).sum()),
                        "keep_false_all_outside": int((outside & ~keep).sum()),
                        "keep_true_outside": int((outside & keep).sum()),
                    }
                labels_eq = bool(np.array_equal(labels, base_ref["labels"]))
                T_eq = bool(np.array_equal(np.asarray(T), base_ref["T"]))
                selN = select_mask(mode, base_ref["labels"])
                nsel = int(selN.sum())
                if mode == "J":
                    rec["route"] = {"n_selected": 0}
                else:
                    if L_N is None:
                        raise SystemExit("N reference missing before mixed modes")
                    expected = np.where(selN[:, None], L_N, base_ref["LJ"])
                    dlt = np.abs(np.asarray(Lout, np.float64) - expected.astype(np.float64))
                    rec["route"] = {
                        "n_selected": nsel,
                        "rel_l1": float(dlt.sum() /
                                        max(np.abs(expected.astype(np.float64)).sum(), 1e-300)),
                        "max_abs": float(dlt.max()) if dlt.size else 0.0,
                        "bitwise_frac": float((np.asarray(Lout) == expected).mean())}
                    sel_d = np.abs(np.asarray(Lout[selN], np.float64) -
                                   L_N[selN].astype(np.float64))
                    un_d = np.abs(np.asarray(Lout[~selN], np.float64) -
                                  base_ref["LJ"][~selN].astype(np.float64))
                    rec["route"]["selected_vs_N_maxabs"] = float(sel_d.max()) if sel_d.size else 0.0
                    rec["route"]["unselected_vs_J_maxabs"] = float(un_d.max()) if un_d.size else 0.0
                    rec["route"]["selected_bitwise_frac"] = (
                        float((np.asarray(Lout[selN]) == L_N[selN]).mean()) if nsel else 1.0)
                    rec["route"]["unselected_bitwise_frac"] = float(
                        (np.asarray(Lout[~selN]) == base_ref["LJ"][~selN]).mean())
                rec["labels_equal_J"] = labels_eq
                rec["T_equal_J"] = T_eq
                rec["ledger"] = ledger_rows(base_ref["T"], base_ref["LJ"],
                                            np.asarray(Lout), base_ref["labels"])
                rec["region_counts_from_labels"] = mode_region_from_labels(base_ref["labels"])
            elif mode in ("A", "N"):
                rec["pure_source"] = mode
                if mode == "N":
                    L_N = np.asarray(Lout).copy()
                else:
                    L_A = np.asarray(Lout).copy()
            rec_by[mode] = rec
            print(f"[probe511 {args.host} {stem}] {mode} wall {tw:.1f}s "
                  f"recon_fg {rec['film_recon']['rel_l1_fg']:.2e} "
                  f"route {rec.get('route', {}).get('max_abs')} "
                  f"labels_eq {rec.get('labels_equal_J')}", flush=True)
            del ctx, sink, raw
            gc.collect()
            torch.cuda.empty_cache()

        id_rec = {}
        for name, a, b, c, d_ in (
                ("J+JE=JB+JR", "J", "JE", "JB", "JR"),
                ("JC+JEC=JBC+JRC", "JC", "JEC", "JBC", "JRC")):
            lhs = raw_by[a].astype(np.float64) + raw_by[b].astype(np.float64)
            rhs = raw_by[c].astype(np.float64) + raw_by[d_].astype(np.float64)
            id_rec[name] = {
                "rel_l1_full": rel_l1(lhs, rhs),
                "rel_l1_fg": rel_l1(lhs[mask], rhs[mask]),
                "max_abs_full": float(np.abs(lhs - rhs).max()),
                "max_abs_fg": float(np.abs(lhs[mask] - rhs[mask]).max()),
                "den_full": float(np.abs(rhs).sum()),
                "den_fg": float(np.abs(rhs[mask]).sum())}
        same = {}
        for name, lhs_mode, rhs_mode, base_lhs, base_rhs in (
                ("JBC-JB == JC-J", "JBC", "JB", "JC", "J"),
                ("JRC-JR == JC-J", "JRC", "JR", "JC", "J"),
                ("JEC-JE == JC-J", "JEC", "JE", "JC", "J"),
                ("JBC-JB == JEC-JE", "JBC", "JB", "JEC", "JE")):
            lhs = raw_by[lhs_mode].astype(np.float64) - raw_by[rhs_mode].astype(np.float64)
            rhs = raw_by[base_lhs].astype(np.float64) - raw_by[base_rhs].astype(np.float64)
            same[name] = {
                "rel_l1_vs_actual_change": float(
                    np.abs(lhs - rhs).sum() / max(np.abs(rhs).sum(), 1e-300)),
                "rel_l1_full": rel_l1(lhs, rhs),
                "max_abs_full": float(np.abs(lhs - rhs).max()),
                "max_abs_fg": float(np.abs(lhs[mask] - rhs[mask]).max()),
                "effect_den_full": float(np.abs(rhs).sum()),
                "effect_den_fg": float(np.abs(rhs[mask]).sum())}
        fields = ["batch", "n_active", "active_sha16", "p_sha16", "wi_sha16",
                  "valid_sha16", "inside_sha16", "pre_T_sha16", "gw_sha16",
                  "camera_idx", "W_sha16", "scale", "strategy_sha16"]
        fp_cons = {k: bool(len({fp_by[m].get(k) for m in MODES}) == 1)
                   for k in fields}
        fp_cons["idx_unique"] = all(st_by[m].get("idx_unique_all") for m in MODES)
        film_fields = ["counts_sha16", "count_min", "count_max", "count_ne_64",
                       "out_of_range", "uv_mismatch", "box_weight_not_one",
                       "rw_not_one", "inrange"]
        film_cons = {k: bool(len({film_by[m].get(k) for m in MODES}) == 1)
                     for k in film_fields}
        part = st_by["J"].get("partition511") or {}
        for name in LEDGER:
            agg_part[name] += int(part.get(name, 0))
        old_near += int(outside_j["near_rows_keepfalse"])
        old_overlap += int(outside_j["overlap_shell"])
        old_B_overlap += int(outside_j["B_overlap_shell"])
        old_keepfalse += int(outside_j["near_rows_keepfalse"])
        jd = detail_J or {}
        checks = {
            "fingerprints_consistent": bool(all(fp_cons.values())),
            "film_fingerprints_consistent": bool(all(film_cons.values())),
            "raw_identity_J_JE_JB_JR_full": bool(id_rec["J+JE=JB+JR"]["rel_l1_full"] <= 1e-4),
            "raw_identity_J_JE_JB_JR_fg": bool(id_rec["J+JE=JB+JR"]["rel_l1_fg"] <= 1e-4),
            "raw_identity_JC_JEC_JBC_JRC_full": bool(
                id_rec["JC+JEC=JBC+JRC"]["rel_l1_full"] <= 1e-4),
            "raw_identity_JC_JEC_JBC_JRC_fg": bool(
                id_rec["JC+JEC=JBC+JRC"]["rel_l1_fg"] <= 1e-4),
            "film_recon_all_full": bool(all(
                rec_by[m]["film_recon"]["rel_l1_full"] <= 1e-4 for m in MODES)),
            "film_recon_all_fg": bool(all(
                rec_by[m]["film_recon"]["rel_l1_fg"] <= 1e-4 for m in MODES)),
            "route_all_exact": bool(all(
                rec_by[m].get("route", {}).get("max_abs", 0.0) == 0.0 for m in MIXED)),
            "labels_equal_all": bool(all(
                rec_by[m].get("labels_equal_J") for m in MIXED)),
            "T_equal_all": bool(all(rec_by[m].get("T_equal_J") for m in MIXED)),
            "strategy_mismatch_zero": bool(all(
                int(st_by[m].get("strategy_mismatch", 0)) == 0 for m in MODES)),
            "same_path_residual_le_1e4": bool(all(
                v["rel_l1_vs_actual_change"] <= 1e-4 for v in same.values())),
        }
        checks["all_checks_pass"] = bool(all(checks.values()))
        rec_frame = {
            "group": rots[j], "wall_s": time.time() - t_unit,
            "identities": id_rec, "same_path": same,
            "fingerprint_consistency": fp_cons,
            "film_consistency": film_cons,
            "outside": dict(outside_j, detail_J=jd,
                            regions=rec_by["J"].get("regions"),
                            partition=part),
            "modes": rec_by, "checks": checks,
        }
        out["frames"][stem] = rec_frame
        print(f"[probe511 {args.host} {stem}] checks {checks}", flush=True)
        del raw_by, rec_by, fp_by, st_by, film_by, base_ref, L_N, L_A
        gc.collect()
        torch.cuda.empty_cache()

    out["aggregate"] = {
        "partition_total": agg_part,
        "outside_near_rows_sum": int(old_near),
        "outside_keep_false_sum": int(old_keepfalse),
        "overlap_shell_sum": int(old_overlap),
        "B_overlap_shell_sum": int(old_B_overlap),
        "old_reference": OLD_OUTSIDE[args.host],
        "near_rows_match_old": bool(old_near == OLD_OUTSIDE[args.host]["near_rows"]),
        "overlap_match_old": bool(old_overlap == OLD_OUTSIDE[args.host]["overlap_shell"]),
    }

    if args.host == "gs" and not args.skip_reject:
        rej = {}
        stem = PRIMARY[0]
        j = stem2j[stem]
        idx_img = int(dm.cached_train[j].get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx_img)
        rot.apply_mi_sensor(sensor, idx_img)
        reset_direction()
        info = D59.install_dir(env, Jpath)
        jkey = info["key"]

        def run_case(name, tag, key, kind, reject, cache_obj, nocache=False):
            M511.MIX["reject"] = reject
            try:
                M511.begin_unit(args.host, stem, 1, cache=cache_obj)
                M511.set_tag(tag, expected_dir_key=key, dir_kind=kind,
                             capture_fp=False, capture_film=False, ledger=False,
                             nocache=nocache, ledger_sink=None)
                render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                                 power_of_two=False, seed=1, denoise_no_gbuffer=False,
                                 params=pipeline.params)
                torch.cuda.synchronize()
                return {"raised": False}
            except Exception as exc:
                return {"raised": True, "error": repr(exc)[:300]}
            finally:
                M511.MIX["reject"] = None

        rej["shuffled_idx"] = run_case("shuffled_idx", "JB", jkey, "J",
                                       "shuffled_idx", None, nocache=True)
        rej["wrong_direction_key"] = run_case("wrong_direction_key", "JB", "0" * 64, "J",
                                              None, None, nocache=True)
        rej["B_R_overlap"] = run_case("B_R_overlap", "JB", jkey, "J",
                                      "B_R_overlap", None, nocache=True)
        rej["lost_rows"] = run_case("lost_rows", "JB", jkey, "J",
                                    "lost_rows", None, nocache=True)
        rej["tampered_keep"] = run_case("tampered_keep", "JB", jkey, "J",
                                        "tampered_keep", None, nocache=True)
        cache2 = {"entries": {}}
        rej["wrong_camera_setup"] = run_case("setup", "JB", jkey, "J", None,
                                             cache2, nocache=False)
        rej["wrong_camera"] = run_case("wrong_camera", "JR", jkey, "J",
                                       "wrong_camera", cache2, nocache=False)
        rej["wrong_camera_uncached_recompute"] = run_case(
            "recompute", "JR", jkey, "J", None, None, nocache=True)
        rej["all_raised"] = bool(all(
            rej[k].get("raised") for k in
            ("shuffled_idx", "wrong_direction_key", "B_R_overlap",
             "lost_rows", "tampered_keep", "wrong_camera")))
        rej["uncached_recompute_ok"] = bool(
            not rej["wrong_camera_uncached_recompute"].get("raised"))
        with open(os.path.join(args.outdir, "reject511.json"), "w") as fh:
            json.dump(rej, fh, indent=1)
        print("[reject511]", rej, flush=True)

    out["checks"]["all_frames_pass"] = bool(all(
        f["checks"]["all_checks_pass"] for f in out["frames"].values()))
    out["elapsed_s"] = time.time() - t_probe
    with open(os.path.join(args.outdir, f"closure511_{args.host}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[closure511 {args.host}] DONE elapsed {out['elapsed_s']:.1f}s "
          f"all={out['checks']['all_frames_pass']}", flush=True)


if __name__ == "__main__":
    main()
