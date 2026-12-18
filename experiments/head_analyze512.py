"""SS5.12 analysis: regions, L20, protection, diagnostics, near/far energy, timing."""
import argparse, json, os, sys, time
import cv2
import numpy as np
from scipy import sparse as sp
from scipy.ndimage import distance_transform_edt

ROOT = r"D:/projPaperNew"
OUT = ROOT + "/results/head_shared_512"
for _p in (ROOT + "/Head_5_12", ROOT + "/experiments", ROOT + "/tools",
           ROOT + "/Head_5_9/Head_5_9"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import regions512 as R512
from audit512 import FRAMES, HOSTS, SEEDS, TRAIN, MET, index, stats as a_stats

Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
DATA = ROOT + "/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
EVAL = OUT + "/eval"
TAGS = ["A", "S", "N", "J", "JC", "SL", "SB", "SF", "SU", "CT", "CZ", "UC", "UO"]
REGIONS = ["fg", "bg", "eroded_fg", "inner_fg", "pure_obj_fg", "mixed_fg",
           "cam_only_fg", "empty_fg", "mixed_bg", "cam_only_bg"]
L20_TAGS = ["A", "J", "SU", "SL", "SB", "SF", "N", "UC", "UO", "CT", "CZ", "JC", "S"]


def rd(p):
    return json.load(open(p, encoding="utf-8"))


def load_frames_gt():
    out = {}
    for f in FRAMES:
        img = cv2.imread(os.path.join(DATA, "images", f + ".exr"), cv2.IMREAD_UNCHANGED)
        gt = img[..., :3][..., ::-1].astype(np.float64)
        m = cv2.imread(os.path.join(DATA, "masks", f + ".png"), cv2.IMREAD_GRAYSCALE)
        if m.shape != gt.shape[:2]:
            m = cv2.resize(m, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
        fg = m > 127
        out[f] = {"gt": gt, "fg": fg, "lum": gt @ Y, "gt_srgb": R512.srgb(gt)}
    return out


def load_region_masks(gtdata):
    masks = {}
    info = {}
    for h in HOSTS:
        masks[h] = {}
        info[h] = {}
        for f in FRAMES:
            fg = gtdata[f]["fg"]
            for seed in SEEDS:
                mp = os.path.join(OUT, "masks", f"{h}_{f}_{seed}_masks.npz")
                if not os.path.exists(mp):
                    raise RuntimeError(f"missing mask {mp}")
                z = np.load(mp)
                co = z["cnt_obj"].astype(np.int64)
                cc = z["cnt_cam"].astype(np.int64)
                ca = z["cnt_all"].astype(np.int64)
                regs = R512.masks(fg, co, cc)
                masks[h][(f, seed)] = regs
                info[h][f"{f}_{seed}"] = {
                    "cnt_all_eq_sum": bool(np.array_equal(ca, co + cc)),
                    "cnt_min": int(ca.min()), "cnt_max": int(ca.max()),
                    "n_counts_ne_256": int((ca != 256).sum()),
                    "pixels": {k: int(v.sum()) for k, v in regs.items()},
                }
    return masks, info


def region_analysis(gtdata, masks):
    res = {"hosts": {}}
    for h in HOSTS:
        hres = {"region_summary": {}, "protection": {},
                "total_images": 0}
        for tag in TAGS:
            npz = np.load(os.path.join(EVAL, f"{h}_{tag}256_lin.npz"))
            tsum = {rk: {"n_pix": 0,
                         "raw": {k: 0.0 for k in
                                 ("lin_mse_sse", "lin_mae_sum", "srgb_mse_sse", "srgb_mae_sum")},
                         "den": {k: 0.0 for k in
                                 ("lin_mse_sse", "lin_mae_sum", "srgb_mse_sse", "srgb_mae_sum")},
                         "frame_seed_lin_mse": {k: [] for k in ("raw", "den")},
                         "frame_seed_srgb_mse": {k: [] for k in ("raw", "den")}}
                    for rk in REGIONS}
            prot = {"pure_obj_raw_srgb_mse": {}, "pure_obj_den_srgb_mse": {},
                    "bg_raw_srgb_mae": {}, "pure_obj_raw_lin_mse": {},
                    "pure_obj_den_lin_mse": {}}
            for f in FRAMES:
                g = gtdata[f]
                gt = g["gt"]; gts = g["gt_srgb"]
                seed_vals = {k: [] for k in prot}
                for seed in SEEDS:
                    regs = masks[h][(f, seed)]
                    raw = npz[f"{f}_{seed}_raw"].astype(np.float64)
                    den = npz[f"{f}_{seed}_den"].astype(np.float64)
                    raws = R512.srgb(raw); dens = R512.srgb(den)
                    dr_lin = raw - gt; dd_lin = den - gt
                    dr_srgb = raws - gts; dd_srgb = dens - gts
                    hres["total_images"] += 1
                    for rk in REGIONS:
                        m = regs[rk]
                        if not m.any():
                            continue
                        n = int(m.sum())
                        t = tsum[rk]
                        t["n_pix"] += n
                        for src, sse_key, mae_key, rk2 in (
                                (dr_lin, "lin_mse_sse", "lin_mae_sum", "raw"),
                                (dd_lin, "lin_mse_sse", "lin_mae_sum", "den")):
                            v = np.abs(src[m])
                            t[rk2][sse_key] += float((src[m] ** 2).sum())
                            t[rk2][mae_key] += float(v.sum())
                        for src, rk2 in ((dr_srgb, "raw"), (dd_srgb, "den")):
                            v = np.abs(src[m])
                            t[rk2]["srgb_mse_sse"] += float((src[m] ** 2).sum())
                            t[rk2]["srgb_mae_sum"] += float(v.sum())
                        t["frame_seed_lin_mse"]["raw"].append(float((dr_lin[m] ** 2).mean()))
                        t["frame_seed_lin_mse"]["den"].append(float((dd_lin[m] ** 2).mean()))
                        t["frame_seed_srgb_mse"]["raw"].append(float((dr_srgb[m] ** 2).mean()))
                        t["frame_seed_srgb_mse"]["den"].append(float((dd_srgb[m] ** 2).mean()))
                    po = regs["pure_obj_fg"]; bg = regs["bg"]
                    if po.any():
                        seed_vals["pure_obj_raw_srgb_mse"].append(
                            float((dr_srgb[po] ** 2).mean()))
                        seed_vals["pure_obj_den_srgb_mse"].append(
                            float((dd_srgb[po] ** 2).mean()))
                        seed_vals["pure_obj_raw_lin_mse"].append(
                            float((dr_lin[po] ** 2).mean()))
                        seed_vals["pure_obj_den_lin_mse"].append(
                            float((dd_lin[po] ** 2).mean()))
                    if bg.any():
                        seed_vals["bg_raw_srgb_mae"].append(
                            float(np.abs(dr_srgb[bg]).mean()))
                for k, v in seed_vals.items():
                    if len(v) != 2:
                        raise RuntimeError(f"missing protection seed {h} {tag} {f} {k}")
                    prot[k][f] = float(np.mean(v))
            rsum = {}
            for rk in REGIONS:
                t = tsum[rk]
                npx = max(t["n_pix"], 1)

                def agg(v):
                    arr = np.asarray(v, float).ravel()
                    return {"frame_equal_seed_mean": float(np.mean(arr)) if arr.size else None,
                            "n_images_nonempty": int(arr.size)}
                rsum[rk] = {
                    "n_pixels_total": int(t["n_pix"]),
                    "raw_lin_mse": float(t["raw"]["lin_mse_sse"] / npx),
                    "raw_lin_mae": float(t["raw"]["lin_mae_sum"] / npx),
                    "raw_srgb_mse": float(t["raw"]["srgb_mse_sse"] / npx),
                    "raw_srgb_mae": float(t["raw"]["srgb_mae_sum"] / npx),
                    "den_lin_mse": float(t["den"]["lin_mse_sse"] / npx),
                    "den_lin_mae": float(t["den"]["lin_mae_sum"] / npx),
                    "den_srgb_mse": float(t["den"]["srgb_mse_sse"] / npx),
                    "den_srgb_mae": float(t["den"]["srgb_mae_sum"] / npx),
                    "frame_equal": {
                        "raw_lin_mse": agg(t["frame_seed_lin_mse"]["raw"]),
                        "den_lin_mse": agg(t["frame_seed_lin_mse"]["den"]),
                        "raw_srgb_mse": agg(t["frame_seed_srgb_mse"]["raw"]),
                        "den_srgb_mse": agg(t["frame_seed_srgb_mse"]["den"]),
                    },
                }
            hres["region_summary"][tag] = rsum
            hres["protection"][tag] = prot
            npz.close()
            print(f"[analyze512] regions {h} {tag} done", flush=True)
        pr = {}
        for k in ("pure_obj_raw_srgb_mse", "pure_obj_den_srgb_mse",
                  "bg_raw_srgb_mae", "pure_obj_raw_lin_mse",
                  "pure_obj_den_lin_mse"):
            jf = np.array([hres["protection"]["J"][k][f] for f in FRAMES], float)
            sf = np.array([hres["protection"]["SU"][k][f] for f in FRAMES], float)
            pr[k] = {
                "J_frame_equal": float(jf.mean()),
                "SU_frame_equal": float(sf.mean()),
                "ratio_SU_over_J": float(sf.mean() / jf.mean()) if jf.mean() > 0 else None,
                "per_frame_SU_over_J": (sf / jf).tolist(),
                "per_frame_J": jf.tolist(), "per_frame_SU": sf.tolist(),
            }
        hres["protection_summary"] = pr
        res["hosts"][h] = hres
    return res


def l20_analysis(gtdata):
    mk = {}
    for f in FRAMES:
        g = gtdata[f]
        fg = g["fg"]; lum = g["lum"]
        core = (~fg) & (lum > 20.0)
        dil = cv2.dilate(core.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        ring15 = dil & ~core & ~fg
        dil5 = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ring5 = dil5 & ~core & ~fg
        mk[f] = {"core": core, "ring15": ring15, "ring5": ring5}
    out = {"hosts": {}, "nonempty_frames": {}}
    for reg in ("core", "ring15", "ring5"):
        out["nonempty_frames"][reg] = [f for f in FRAMES if mk[f][reg].any()]
    for h in HOSTS:
        ho = {}
        for tag in L20_TAGS:
            p = os.path.join(EVAL, f"{h}_{tag}256_lin.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            l20 = {}
            for reg in ("core", "ring15", "ring5"):
                vals = []
                per_frame = {}
                for f in FRAMES:
                    rm = mk[f][reg]
                    if not rm.any():
                        continue
                    lum_s = []
                    for seed in SEEDS:
                        rgb = z[f"{f}_{seed}_raw"].astype(np.float64)
                        lum_s.append((rgb @ Y)[rm])
                    pred = np.mean(lum_s, 0)
                    obs = gtdata[f]["lum"][rm]
                    mse = float(np.mean((pred - obs) ** 2))
                    vals.append(mse)
                    per_frame[f] = {"mse": mse, "n_pixels": int(rm.sum())}
                l20[reg] = {"mean_mse": float(np.mean(vals)) if vals else None,
                            "n_frames": len(vals), "per_frame": per_frame}
            ho[tag] = l20
            z.close()
        out["hosts"][h] = ho
        print(f"[analyze512] L20 {h} done", flush=True)
    return out


def max_error_pure_obj(gtdata, masks):
    tags = ["SU", "UC", "UO", "CT", "CZ"]
    out = {}
    bdist = {}
    for f in FRAMES:
        fg = gtdata[f]["fg"]
        bdist[f] = distance_transform_edt(fg).astype(np.float64)
    for h in HOSTS:
        zJ = np.load(os.path.join(EVAL, f"{h}_J256_lin.npz"))
        ho = {}
        for tag in tags:
            zT = np.load(os.path.join(EVAL, f"{h}_{tag}256_lin.npz"))
            raw_l1 = 0.0; den_l1 = 0.0; j_l1 = 0.0; j_den_l1 = 0.0; raw_n = 0
            best_raw = None; best_den = None
            for f in FRAMES:
                for seed in SEEDS:
                    mask = masks[h][(f, seed)]["pure_obj_fg"]
                    if not mask.any():
                        continue
                    jr = zJ[f"{f}_{seed}_raw"].astype(np.float64)
                    jd = zJ[f"{f}_{seed}_den"].astype(np.float64)
                    tr = zT[f"{f}_{seed}_raw"].astype(np.float64)
                    td = zT[f"{f}_{seed}_den"].astype(np.float64)
                    dr = tr - jr; dd = td - jd
                    raw_l1 += float(np.abs(dr[mask]).sum())
                    den_l1 += float(np.abs(dd[mask]).sum())
                    j_l1 += float(np.abs(jr[mask]).sum())
                    j_den_l1 += float(np.abs(jd[mask]).sum())
                    raw_n += int(mask.sum())
                    ar_pix = np.where(mask, np.abs(dr).sum(2), -1.0)
                    iy, ix = np.unravel_index(int(np.argmax(ar_pix)), ar_pix.shape)
                    v = float(ar_pix[iy, ix])
                    if best_raw is None or v > best_raw["abs_sum_rgb"]:
                        best_raw = {
                            "frame": f, "seed": seed, "y": int(iy), "x": int(ix),
                            "abs_sum_rgb": v,
                            "raw_tag_rgb": tr[iy, ix].tolist(),
                            "raw_J_rgb": jr[iy, ix].tolist(),
                            "raw_diff_rgb": dr[iy, ix].tolist(),
                            "den_diff_rgb": dd[iy, ix].tolist(),
                            "gt_rgb": gtdata[f]["gt"][iy, ix].tolist(),
                            "boundary_dist_px": float(bdist[f][iy, ix]),
                            "is_near_boundary_le2": bool(bdist[f][iy, ix] <= 2.0)}
                    ad_pix = np.where(mask, np.abs(dd).sum(2), -1.0)
                    iy2, ix2 = np.unravel_index(int(np.argmax(ad_pix)), ad_pix.shape)
                    v2 = float(ad_pix[iy2, ix2])
                    if best_den is None or v2 > best_den["abs_sum_rgb"]:
                        best_den = {
                            "frame": f, "seed": seed, "y": int(iy2), "x": int(ix2),
                            "abs_sum_rgb": v2,
                            "den_tag_rgb": td[iy2, ix2].tolist(),
                            "den_J_rgb": jd[iy2, ix2].tolist(),
                            "den_diff_rgb": dd[iy2, ix2].tolist(),
                            "raw_diff_rgb": dr[iy2, ix2].tolist(),
                            "gt_rgb": gtdata[f]["gt"][iy2, ix2].tolist(),
                            "boundary_dist_px": float(bdist[f][iy2, ix2]),
                            "is_near_boundary_le2": bool(bdist[f][iy2, ix2] <= 2.0)}
            ho[tag] = {
                "pure_obj_fg_raw_rel_l1_vs_J": float(raw_l1 / j_l1) if j_l1 > 0 else None,
                "pure_obj_fg_den_rel_l1_vs_J": float(den_l1 / j_den_l1) if j_den_l1 > 0 else None,
                "pure_obj_fg_raw_l1_vs_J": raw_l1,
                "pure_obj_fg_den_l1_vs_J": den_l1,
                "pure_obj_fg_J_l1": j_l1,
                "pure_obj_fg_den_J_l1": j_den_l1,
                "n_pixels_total": raw_n,
                "max_raw_change_pixel": best_raw,
                "max_den_change_pixel": best_den,
            }
            zT.close()
        zJ.close()
        out[h] = ho
    return out


def formal_diag_summary():
    out = {"hosts": {}, "checks": {}}
    for h in HOSTS:
        agg = {"C_rows": 0, "C_touch_lit": 0, "C_touch_1e12": 0,
               "CT_rows": 0, "CZ_rows": 0, "CT1e12_rows": 0,
               "CZ1e12_rows": 0, "C_blocked_detail": {
                   "near_to_shell": 0, "two_near": 0, "cutoff": 0,
                   "zero_transport": 0, "other": 0, "total": 0}}
        touch_cols = set()
        n_img_ct = 0; n_img_cz = 0
        per_fs = {}
        checks = {"CT_CZ_C_rows_equal": True, "selected_eq_diag_CT": True,
                  "selected_eq_diag_CZ": True, "decomp_sum_ok": True,
                  "decomp_total_matches_partition": True,
                  "CT_CZ_1e12_sums_equal": True}
        checks["CT_CZ_diag_equal"] = True
        for f in FRAMES:
            for seed in SEEDS:
                pair = {}
                for tag in ("CT", "CZ"):
                    d = rd(os.path.join(EVAL, f"{h}_{tag}256.json"))
                    st = d["frames"][f]["seeds"][str(seed)]["stats"]
                    dg = st.get("diag") or {}
                    pair[tag] = (st, dg)
                    if tag == "CT":
                        # CT/CZ JSON diag is the same full-row J partition; aggregate once
                        for k in ("C_rows", "C_touch_lit", "C_touch_1e12", "CT_rows",
                                  "CZ_rows", "CT1e12_rows", "CZ1e12_rows"):
                            agg[k] += int(dg.get(k, 0))
                        for k, v in (dg.get("C_blocked_detail") or {}).items():
                            agg["C_blocked_detail"][k] = agg["C_blocked_detail"].get(k, 0) + int(v)
                        tc = dg.get("touch_cols") or []
                        touch_cols.update(int(x) for x in tc)
                        n_img_ct += 1
                    else:
                        n_img_cz += 1
                    if int(st.get("selected_rows", -1)) != int(dg.get(f"{tag}_rows", -2)):
                        checks[f"selected_eq_diag_{tag}"] = False
                    part = st.get("partition511") or {}
                    cb = dg.get("C_blocked_detail") or {}
                    if int(cb.get("total", 0)) != int(part.get("C_blocked", 0)):
                        checks["decomp_total_matches_partition"] = False
                ct_st, ct_dg = pair["CT"]; cz_st, cz_dg = pair["CZ"]
                diag_keys = ("C_rows", "C_touch_lit", "C_touch_1e12", "CT_rows",
                             "CZ_rows", "CT1e12_rows", "CZ1e12_rows",
                             "C_blocked_detail", "touch_cols", "su_route_rows")
                if any(ct_dg.get(k) != cz_dg.get(k) for k in diag_keys) or \
                   (ct_st.get("partition511") != cz_st.get("partition511")):
                    checks["CT_CZ_diag_equal"] = False
                if int(ct_dg.get("C_rows", -1)) != int(cz_dg.get("C_rows", -2)):
                    checks["CT_CZ_C_rows_equal"] = False
                if int(ct_dg.get("CT_rows", 0)) + int(ct_dg.get("CZ_rows", 0)) != int(ct_dg.get("C_rows", 0)):
                    checks["decomp_sum_ok"] = False
                if (int(ct_dg.get("CT1e12_rows", 0)) + int(ct_dg.get("CZ1e12_rows", 0))
                        != int(ct_dg.get("C_rows", 0))):
                    checks["CT_CZ_1e12_sums_equal"] = False
                per_fs[f"{f}_{seed}"] = {"CT_rows": int(ct_dg.get("CT_rows", 0)),
                                         "CZ_rows": int(ct_dg.get("CZ_rows", 0)),
                                         "C_rows": int(ct_dg.get("C_rows", 0)),
                                         "CT1e12_rows": int(ct_dg.get("CT1e12_rows", 0)),
                                         "CZ1e12_rows": int(ct_dg.get("CZ1e12_rows", 0))}
        cbd = agg["C_blocked_detail"]
        checks["decomp_five_sum_eq_total"] = bool(
            sum(int(cbd.get(k, 0)) for k in
                ("near_to_shell", "two_near", "cutoff", "zero_transport", "other"))
            == int(cbd.get("total", 0)))
        active = np.load(OUT + "/blocks/active_cols.npy").any(0)
        tcols = np.array(sorted(touch_cols), dtype=np.int64)
        agg["touch_cols_count"] = int(len(tcols))
        agg["touch_cols_active_training"] = int(active[tcols].sum()) if len(tcols) else 0
        agg["touch_cols_all_active_training"] = bool(len(tcols) == 0 or active[tcols].all())
        agg["touch_cols_inactive_ids"] = [int(x) for x in tcols[~active[tcols]]]
        agg["n_images_CT"] = n_img_ct; agg["n_images_CZ"] = n_img_cz
        agg["threshold_1e12_sensitivity"] = {
            "CT_minus_CT1e12_rows": int(agg["CT_rows"] - agg["CT1e12_rows"]),
            "CZ_minus_CZ1e12_rows": int(agg["CZ_rows"] - agg["CZ1e12_rows"]),
            "fraction_CT_lost_on_1e12": (float((agg["CT_rows"] - agg["CT1e12_rows"]) / agg["CT_rows"])
                                         if agg["CT_rows"] else None)}
        agg["per_frame_seed"] = per_fs
        agg["checks"] = checks
        out["hosts"][h] = agg
        out["checks"][h] = bool(all(checks.values()))
    return out


def validation_summary():
    out = {"hosts": {}, "checks": {}}
    for h in HOSTS:
        p = os.path.join(OUT, f"validation/verify512_{h}.json")
        if not os.path.exists(p):
            out["hosts"][h] = {"missing": True}
            out["checks"][h] = False
            continue
        v = rd(p)
        rec = {"all_ok": v.get("all_ok"), "frames": v.get("frames"),
               "elapsed_s": v.get("elapsed_s"), "per_frame": {}}
        mode_checks = {}
        for f, fr in v["records"].items():
            rec["per_frame"][f] = {
                "all_ok": fr["all_ok"], "checks": fr["checks"],
                "cross": {k: fr["cross"][k] for k in (
                    "CT_CZ_disjoint", "CT_union_CZ_eq_C", "CT_vs_JC_sel_bitwise",
                    "CZ_vs_JC_sel_bitwise", "UC_UO_disjoint",
                    "UC_union_UO_all", "C_blocked_detail",
                    "C_blocked_detail_sum_ok", "C_blocked_matches_partition",
                    "touch_cols_count", "touch_cols_active_training",
                    "touch_cols_all_active_training", "C_rows",
                    "CT_rows_from_ctx", "CZ_rows_from_ctx",
                    "CT_1e12_rows_from_ctx", "CZ_1e12_rows_from_ctx",
                    "diag_CT_rows", "diag_CZ_rows",
                    "diag_CT1e12_rows", "diag_CZ1e12_rows",
                    "raw_closure_J_JC_eq_CT_CZ")},
                "row_stats": {m: fr["modes"][m]["row_stats"] for m in
                              ("J", "JC", "CT", "CZ", "UC", "UO")},
                "uncached": fr.get("uncached"),
            }
            for m, md in fr["modes"].items():
                mode_checks.setdefault(m, []).append({
                    "film_recon_ok": bool(md["film_recon"]["rel_l1_full"] is not None and
                                          md["film_recon"]["rel_l1_full"] <= 1e-4),
                    "selection_exact": md["selection_exact"],
                    "T_equal": md["T_equal_J"], "labels_equal": md["labels_equal_J"],
                    "counts_equal": md["counts_equal_J"]})
        rec["mode_checks_all"] = {m: bool(all(all(x.values()) for x in lst))
                                  for m, lst in mode_checks.items()}
        out["hosts"][h] = rec
        out["checks"][h] = bool(v.get("all_ok"))
    for h in HOSTS:
        p = os.path.join(OUT, f"validation/verify512_{h}_uncached.json")
        if os.path.exists(p):
            v = rd(p)
            out["hosts"][h]["uncached_run"] = {
                "all_ok": v.get("all_ok"), "checks": {
                    ff: v["records"][ff]["checks"] for ff in v["records"]},
                "uncached": {ff: v["records"][ff].get("uncached") for ff in v["records"]}}
        fp = os.path.join(OUT, f"validation/fastcheck512_{h}.json")
        if os.path.exists(fp):
            fv = rd(fp)
            out["hosts"][h]["fastcheck"] = {
                "all_ok": fv.get("all_ok"),
                "checks": {f: r.get("checks") for f, r in fv.get("records", {}).items()},
                "modes": {f: {m: {k: v for k, v in md.items()
                                  if k in ("raw_rel_l1", "raw_max_abs", "raw_bitwise",
                                           "diag_equal", "partition_equal",
                                           "selected_equal", "source_rows_equal",
                                           "source_calls_equal")}
                              for m, md in r.get("modes", {}).items()}
                          for f, r in fv.get("records", {}).items()}}
            out["checks"][f"fastcheck_{h}"] = bool(fv.get("all_ok"))
        else:
            out["checks"][f"fastcheck_{h}"] = False
    return out


def farfield_response_energy():
    meta = rd(OUT + "/blocks512.json")
    e0 = np.load(OUT + "/blocks/e0.npy", allow_pickle=False)
    eSU = np.load(OUT + "/fit/SU.npy", allow_pickle=False)
    eSL = np.load(OUT + "/fit/SL.npy", allow_pickle=False)
    dSU = eSU - e0; dSL = eSL - e0
    layers = ["bg_far", "bg_band", "fg_band", "fg_interior"]
    acc = {}

    def add(key, vals):
        a = acc.setdefault(key, {"n_pix": 0, "sum_shell_weight": 0.0,
                                 "sum_energy_J_rgb": [0.0, 0.0, 0.0],
                                 "sum_dSU_rgb": [0.0, 0.0, 0.0],
                                 "sum_dSL_rgb": [0.0, 0.0, 0.0]})
        a["n_pix"] += int(vals["n"])
        a["sum_shell_weight"] += vals["w"]
        for i in range(3):
            a["sum_energy_J_rgb"][i] += vals["eJ"][i]
            a["sum_dSU_rgb"][i] += vals["dSU"][i]
            a["sum_dSL_rgb"][i] += vals["dSL"][i]
    ones = np.ones(e0.shape[0], np.float64)
    for f in TRAIN:
        g = float(meta["frames"][f]["group"])
        for seed in (2001, 3001):
            p = os.path.join(OUT, "blocks", f"{f}_{seed}.npz")
            z = np.load(p)
            lay = z["group"].astype(np.int64)
            n = len(lay)
            Ms = []
            for c in range(3):
                Ms.append(sp.csr_matrix((z[f"data{c}"], z[f"indices{c}"],
                                         z[f"indptr{c}"]), shape=(n, e0.shape[0])))
            w = Ms[0] @ ones
            for li in range(4):
                m = lay == li
                cnt = int(m.sum())
                if cnt == 0:
                    continue
                eJ = []; dSUl = []; dSLl = []
                for c in range(3):
                    vJ = Ms[c] @ e0[:, c]
                    vSU = Ms[c] @ eSU[:, c]
                    vSL = Ms[c] @ eSL[:, c]
                    eJ.append(float(vJ[m].sum()))
                    dSUl.append(float((vSU - vJ)[m].sum()))
                    dSLl.append(float((vSL - vJ)[m].sum()))
                vals = {"n": cnt, "w": float(w[m].mean()), "eJ": eJ,
                        "dSU": dSUl, "dSL": dSLl}
                add((str(li), layers[li]), vals)
                add((str(g), f"rot_{int(g)}"), vals)
                add(("all", "all"), vals)
            z.close()
    out = {"e0_shape": list(e0.shape),
           "emission_only_sum": {
               "e0_shell_rgb_sum": e0.sum(0).tolist(),
               "eSU_shell_rgb_sum": eSU.sum(0).tolist(),
               "eSL_shell_rgb_sum": eSL.sum(0).tolist(),
               "dSU_emission_rgb_sum": dSU.sum(0).tolist(),
               "dSL_emission_rgb_sum": dSL.sum(0).tolist()},
           "groups": {}}
    for (gid, name), a in acc.items():
        n = max(a["n_pix"], 1)
        out["groups"].setdefault(gid, {})[name] = {
            "n_pixels": a["n_pix"],
            "shell_weight_mean": a["sum_shell_weight"] / n,
            "transport_weighted_shell_energy_J_rgb_mean": [x / n for x in a["sum_energy_J_rgb"]],
            "SU_minus_J_rgb_active_mean": [x / n for x in a["sum_dSU_rgb"]],
            "SL_minus_J_rgb_active_mean": [x / n for x in a["sum_dSL_rgb"]],
            "transport_weighted_shell_energy_J_rgb_sum": a["sum_energy_J_rgb"],
            "SU_minus_J_rgb_active_sum": a["sum_dSU_rgb"],
            "SL_minus_J_rgb_active_sum": a["sum_dSL_rgb"],
            "ratio_SU_over_SL_abs_sum": (
                float(np.abs(a["sum_dSU_rgb"]).sum() /
                      max(np.abs(a["sum_dSL_rgb"]).sum(), 1e-300)))}
    return out


def fit_residual_diagnostics():
    """Unweighted real linear RGB residual diagnostics on training response blocks."""
    meta = rd(OUT + "/blocks512.json")
    e0 = np.load(OUT + "/blocks/e0.npy", allow_pickle=False)
    arms = {a: np.load(OUT + f"/fit/{a}.npy", allow_pickle=False)
            for a in ("SL", "SB", "SF", "SU")}
    active = np.load(OUT + "/blocks/active_cols.npy", allow_pickle=False)
    layers = ["bg_far", "bg_band", "fg_band", "fg_interior"]
    buckets = [("all", "all")] + [("layer", x) for x in layers] + \
              [("seed", "2001"), ("seed", "3001")] + \
              [("rotation", f"rot_{g}") for g in (0, 90, 180, 270)]
    acc = {}
    preds = {}
    for arm in ("J", "SL", "SB", "SF", "SU"):
        acc[arm] = {b: {"n_rows": 0, "sumsq_rgb": 0.0, "sumabs_rgb": 0.0,
                        "sumsqY": 0.0, "sumabsY": 0.0, "sum_rgb": [0.0, 0.0, 0.0]}
                    for b in buckets}
        preds[arm] = {}
    for f in TRAIN:
        g = int(meta["frames"][f]["group"])
        blk = {}
        for seed in (2001, 3001):
            z = np.load(os.path.join(OUT, "blocks", f"{f}_{seed}.npz"))
            lay = z["group"].astype(np.int64)
            n = len(lay)
            Ms = [sp.csr_matrix((z[f"data{c}"], z[f"indices{c}"], z[f"indptr{c}"]),
                                shape=(n, e0.shape[0])) for c in range(3)]
            Jb = z["J"].astype(np.float64)
            Gb = z["gt"].astype(np.float64)
            target = Gb - Jb
            for arm in ("J", "SL", "SB", "SF", "SU"):
                if arm == "J":
                    delta = np.zeros((n, 3), np.float64)
                else:
                    ea = arms[arm]
                    delta = np.stack([Ms[c] @ (ea[:, c] - e0[:, c])
                                      for c in range(3)], 1)
                pred = delta
                resid = delta - target
                preds[arm][(f, seed)] = pred.astype(np.float32)
                ry = resid @ Y
                masks = {
                    ("all", "all"): np.ones(n, bool),
                    ("seed", str(seed)): np.ones(n, bool),
                    ("rotation", f"rot_{g}"): np.ones(n, bool),
                }
                for li, nm in enumerate(layers):
                    masks[("layer", nm)] = lay == li
                for bk, m in masks.items():
                    if not m.any():
                        continue
                    r = resid[m]
                    a = acc[arm][bk]
                    k = int(m.sum())
                    a["n_rows"] += k
                    a["sumsq_rgb"] += float((r * r).sum())
                    a["sumabs_rgb"] += float(np.abs(r).sum())
                    a["sum_rgb"][0] += float(r[:, 0].sum())
                    a["sum_rgb"][1] += float(r[:, 1].sum())
                    a["sum_rgb"][2] += float(r[:, 2].sum())
                    a["sumsqY"] += float((ry[m] ** 2).sum())
                    a["sumabsY"] += float(np.abs(ry[m]).sum())
            blk[seed] = True
            z.close()
            del Ms, Jb, Gb
    out = {"norm": "unweighted linear RGB residual on selected pixel rows (all 64 blocks)",
           "arms": {}, "active_columns": {}, "global_rgb_integral": {}}
    for arm in ("J", "SL", "SB", "SF", "SU"):
        oa = {}
        for bk in buckets:
            a = acc[arm][bk]
            k = max(a["n_rows"], 1)
            oa[f"{bk[0]}:{bk[1]}"] = {
                "n_rows": a["n_rows"],
                "mean_sq_rgb": a["sumsq_rgb"] / (3 * k),
                "mean_abs_rgb": a["sumabs_rgb"] / (3 * k),
                "mean_sqY": a["sumsqY"] / k,
                "mean_absY": a["sumabsY"] / k,
                "mean_bias_rgb": [x / k for x in a["sum_rgb"]],
            }
        # seed prediction/residual divergence on identical selected rows
        d_pred = 0.0; n_pred = 0; d_abs = 0.0
        for f in TRAIN:
            p1 = preds[arm][(f, 2001)].astype(np.float64)
            p2 = preds[arm][(f, 3001)].astype(np.float64)
            d = p1 - p2
            d_pred += float((d * d).sum())
            d_abs += float(np.abs(d).sum())
            n_pred += d.size
        oa["seed_prediction_divergence"] = {
            "mean_sq_rgb": d_pred / max(n_pred, 1),
            "mean_abs_rgb": d_abs / max(n_pred, 1)}
        out["arms"][arm] = oa
    any_act = active.any(0)
    never = np.flatnonzero(~any_act)
    out["active_columns"] = {
        "per_channel_nonzero": [int(active[c].sum()) for c in range(3)],
        "any_nonzero": int(any_act.sum()),
        "never_touched": int(len(never)),
        "never_touched_ids": [int(x) for x in never[:32]],
        "arm_change_on_never_touched_maxabs": {
            a: (float(np.abs(arms[a][never] - e0[never]).max()) if len(never) else 0.0)
            for a in ("SL", "SB", "SF", "SU")},
    }
    e0sum = e0.sum(0)
    out["global_rgb_integral"] = {
        "e0_sum_rgb": e0sum.tolist(),
        "arms": {a: {"e_sum_rgb": arms[a].sum(0).tolist(),
                     "delta_sum_rgb": (arms[a].sum(0) - e0sum).tolist(),
                     "delta_rel": ((arms[a].sum(0) - e0sum) / np.maximum(e0sum, 1e-12)).tolist()}
                 for a in ("SL", "SB", "SF", "SU")},
    }
    return out


def fit_summary():
    fit = rd(OUT + "/fit/fit512.json")
    lock = rd(OUT + "/lights512.lock.json")
    out = {"ridge": fit["ridge"], "train": fit["train"], "arms": {},
           "hash_c_order": fit.get("hash_c_order")}
    for arm in ("SL", "SB", "SF", "SU"):
        inf = fit["info"][arm]
        out["arms"][arm] = {
            "channels": inf,
            "total_cost_J": sum(float(x["cost_J"]) for x in inf),
            "total_fit": sum(float(x["fit"]) for x in inf),
            "total_penalty": sum(float(x["penalty"]) for x in inf),
            "total_cost_after": sum(float(x["cost_after"]) for x in inf),
            "fit_reduction_vs_J": float(1 - sum(float(x["cost_after"]) for x in inf) /
                                        max(sum(float(x["cost_J"]) for x in inf), 1e-300)),
            "light_sha256": lock["lights"][arm]["sha256"],
            "e_mean": lock["lights"][arm]["e_mean"],
            "e_zero_rows": lock["lights"][arm]["e_zero_rows"],
            "roundtrip_e_reload_maxabs": lock["lights"][arm].get("e_reload_maxabs")}
    out["lock_checks"] = {
        "all_ok": lock.get("all_ok"), "roundtrip": lock.get("roundtrip"),
        "negative_all_rejected": lock.get("negative", {}).get("all_rejected"),
        "host_verification_ok": {k: bool(v.get("ok") if "ok" in v else
                                         v.get("direct", {}).get("ok"))
                                 for k, v in lock.get("host_verification", {}).items()},
        "active_columns": lock.get("active_columns")}
    return out


def timing_summary():
    p = OUT + "/timing512.json"
    if not os.path.exists(p):
        return {"missing": True}
    t = rd(p)
    out = {"primary_source": t.get("primary_source"), "gates": t.get("gates"),
           "sections": {}}
    for key in ("clean4", "clean16"):
        if key not in t:
            continue
        sec = {"frames": t[key]["frames"], "ratios": t[key]["ratios"],
               "records": {}}
        for k, r in t[key]["records"].items():
            sec["records"][k] = {
                "complete": r["complete"], "stats": r["stats"],
                "process_peak_gpu_mib": r.get("process_peak_gpu_mib"),
                "process_peak_rss_mib": r.get("process_peak_rss_mib"),
                "cold_load_s": r.get("cold_load_s"),
                "cold_index_build_s": r.get("cold_index_build_s"),
                "cold_import_plus_load_s": r.get("cold_import_plus_load_s"),
                "nerf_queries_per_frame": r.get("nerf_queries_per_frame")}
        out["sections"][key] = sec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT + "/analysis512.json")
    ap.add_argument("--skip-regions", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    scores = rd(OUT + "/scores512.json")
    audit = rd(OUT + "/audit512.json")
    out = {"audit": {k: audit.get(k) for k in
                     ("n_records", "both_positive", "median_frame_min",
                      "R_over_E_host")},
           "scores_metrics_only": scores.get("metrics_only"),
           "score_means": scores.get("means"),
           "score_summary": scores.get("summary"),
           "fit": fit_summary(),
           "formal_diag": formal_diag_summary(),
           "validation": validation_summary(),
           "near_integral": rd(OUT + "/near512.json") if os.path.exists(OUT + "/near512.json") else {"missing": True},
           "pair_closure": ({k: rd(OUT + "/pairclosure512.json").get(k) for k in
                             ("all_ok", "worst", "checks")}
                            if os.path.exists(OUT + "/pairclosure512.json") else {"missing": True}),
           "reuse": ({k: rd(OUT + "/reuse512.json").get(k) for k in
                      ("all_ok", "checks")}
                     if os.path.exists(OUT + "/reuse512.json") else {"missing": True}),
           "reject": rd(OUT + "/reject512.json") if os.path.exists(OUT + "/reject512.json") else {"missing": True},
           "timing": timing_summary()}
    gtdata = load_frames_gt()
    masks, minfo = load_region_masks(gtdata)
    if not args.skip_regions:
        out["regions"] = region_analysis(gtdata, masks)
        out["regions"]["mask_info"] = minfo
    out["l20"] = l20_analysis(gtdata)
    out["max_error_pure_obj"] = max_error_pure_obj(gtdata, masks)
    out["farfield_energy"] = farfield_response_energy()
    out["fit_residuals"] = fit_residual_diagnostics()
    mp = OUT + "/validation/maskcheck512.json"
    out["maskcheck"] = rd(mp) if os.path.exists(mp) else {"missing": True}
    l20_ratios = {}
    for h in HOSTS:
        l20_ratios[h] = {}
        for reg in ("core", "ring15", "ring5"):
            a = out["l20"]["hosts"][h]["A"][reg]["mean_mse"]
            su = out["l20"]["hosts"][h]["SU"][reg]["mean_mse"]
            j = out["l20"]["hosts"][h]["J"][reg]["mean_mse"]
            l20_ratios[h][reg] = {
                "A": a, "SU": su, "J": j,
                "SU_over_A": float(su / a) if a else None,
                "J_over_A": float(j / a) if a else None,
                "f0128_A": out["l20"]["hosts"][h]["A"][reg]["per_frame"].get("0128", {}).get("mse"),
                "f0128_SU": out["l20"]["hosts"][h]["SU"][reg]["per_frame"].get("0128", {}).get("mse"),
                "f0128_J": out["l20"]["hosts"][h]["J"][reg]["per_frame"].get("0128", {}).get("mse")}
    out["l20_ratios_SU_over_A"] = l20_ratios
    out["elapsed_s"] = float(time.time() - t0)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("[analyze512] DONE", args.out, "elapsed", out["elapsed_s"], flush=True)
    print("[analyze512] L20 ratios", l20_ratios, flush=True)


if __name__ == "__main__":
    main()
