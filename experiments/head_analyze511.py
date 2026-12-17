"""§5.11 formal analysis: path decomposition, linear SSE, L20/core/ring,
region errors, JClear effects, timing and pre-registered decisions.

Reads results/head_partition_511/{eval,scores511.json,plan511.json,
jclear_calib.json,mask files} and writes analysis511.json + decisions511.json.
All uncertainty uses the shared 10000-resample seed-511 index of §5.10.
"""
import json
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_partition_511"
EVAL = NEW + "/eval"
sys.path.insert(0, ROOT + "/Head_5_11")
sys.path.insert(0, ROOT + "/experiments")
import audit511
import split511
import score511
import head_light59 as HL

FRAMES = audit511.FRAMES
SEEDS = audit511.SEEDS
HOSTS = audit511.HOSTS
MET = audit511.MET
Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
IDX = audit511.index(511)
TAGS_ALL = ["A", "S", "N", "J", "JB", "JR", "JE", "JC", "JBC", "JRC", "JEC", "JClear"]
OLD_TAGS = {"A", "S", "N", "J", "JE", "JC", "JEC"}
NEW_TAGS = {"JB", "JR", "JBC", "JRC", "JClear"}
LEDGER = list(split511.LEDGER)


def rd(path):
    return json.load(open(path, encoding="utf-8"))


def st_stats(x):
    x = np.asarray(x, np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite stats input")
    return audit511.stats(x, IDX)


def load_metrics():
    out = {}
    for h in HOSTS:
        out[h] = {}
        for t in TAGS_ALL:
            p = os.path.join(EVAL, f"{h}_{t}256.json")
            d = json.load(open(p, encoding="utf-8"))
            out[h][t] = audit511.check_eval(d, h, t)
    return out


def effects_all(mets):
    out = {}
    for mi, met in enumerate(MET):
        out[met] = {}
        for h in HOSTS:
            z = {t: mets[h][t][:, :, mi] for t in TAGS_ALL}
            out[met][h] = score511.effects(z)
        out[met]["H"] = {k: out[met]["nerf"][k] - out[met]["gs"][k]
                         for k in out[met]["gs"]}
    return out


def effect_stat(eff, met, h, key):
    return st_stats(eff[met][h][key])


def support_test(eff, met, h, a, b):
    A = eff[met][h][a]
    Bv = eff[met][h][b]
    st_a = st_stats(A)
    st_diff = st_stats(A - Bv)
    ok = bool(st_a["mean"] >= 0.50 and st_diff["ci"][0] > 0 and
              min(st_a["seeds"]) > 0 and sum(v > 0 for v in st_a["groups"]) >= 3)
    return {"main": st_a, "dominance_diff": st_diff, "passes": ok}


def path_stats_from_eval():
    """Aggregate formal path_stats rows/deposited summaries into series."""
    rows = {}
    for h in HOSTS:
        rows[h] = {}
        src = {}
        for t in ("JB", "JR", "JBC"):
            d = json.load(open(os.path.join(EVAL, f"{h}_{t}256.json"), encoding="utf-8"))
            src[t] = d
        series = {}
        dep = {}
        for t, labels in (("JB", ["B"]),
                          ("JR", ["R_shell", "R_other"]),
                          ("JBC", ["C_blocked", "C_shell", "C_other"])):
            for li, lab in enumerate(labels):
                for mi, f in enumerate(FRAMES):
                    for si, seed in enumerate(SEEDS):
                        st = src[t]["frames"][f]["seeds"][str(seed)]["stats"]
                        r = (st.get("path_stats", {}).get("rows") or {}).get(lab)
                        if r is None:
                            r = {"n": 0, "absY": 0.0, "signedY": 0.0,
                                 "Y_absrgb": 0.0, "abs_rgb": [0.0] * 3,
                                 "signed_rgb": [0.0] * 3, "sumsq_rgb": 0.0,
                                 "sumsq_Y": 0.0, "n_nonzero_transport": 0,
                                 "n_nonzero_delta": 0}
                        for k, v in r.items():
                            if isinstance(v, list):
                                continue
                            arr = series.setdefault((lab, k), np.zeros((16, 2)))
                            arr[mi, si] += float(v)
                        dr = (st.get("path_stats", {}).get("deposited_final") or {}).get(lab)
                        if dr:
                            for k in ("sum_signed_Y", "sum_abs_Y", "sum_Y_absrgb",
                                      "sumsq_Y", "sumsq_rgb"):
                                arr = dep.setdefault((lab, k), np.zeros((16, 2)))
                                arr[mi, si] += float(dr.get(k, 0.0))
        rows[h] = {"rows": series, "deposited": dep, "src": src}
    return rows


def aggregate_path(rows):
    out = {}
    host_inputs = {}
    for h in HOSTS:
        sr = rows[h]["rows"]
        dp = rows[h]["deposited"]
        p = {}
        def add(name, labels, key):
            arr = np.zeros((16, 2))
            for lab in labels:
                arr += sr.get((lab, key), np.zeros((16, 2)))
            return arr
        for name, labels in (("B", ["B"]),
                             ("R", ["R_shell", "R_other"]),
                             ("R_shell", ["R_shell"]),
                             ("R_other", ["R_other"]),
                             ("C", ["C_blocked", "C_shell", "C_other"]),
                             ("C_blocked", ["C_blocked"]),
                             ("C_shell", ["C_shell"]),
                             ("C_other", ["C_other"])):
            rec = {}
            for key in ("n", "absY", "signedY", "Y_absrgb", "sumsq_Y",
                        "sumsq_rgb", "n_nonzero_transport", "n_nonzero_delta"):
                arr = add(name, labels, key)
                rec[key] = {"values": arr.tolist(), "stats": st_stats(arr)}
            for key in ("sum_signed_Y", "sum_abs_Y", "sum_Y_absrgb",
                        "sumsq_Y", "sumsq_rgb"):
                arr = np.zeros((16, 2))
                for lab in labels:
                    arr += dp.get((lab, key), np.zeros((16, 2)))
                rec["dep_" + key] = {"values": arr.tolist(), "stats": st_stats(arr)}
            p[name] = rec
        # shares locked to E, C, EU denominators
        B = add("B", ["B"], "absY"); R = add("R", ["R_shell", "R_other"], "absY")
        C = add("C", ["C_blocked", "C_shell", "C_other"], "absY")
        Bd = add("B", ["B"], "signedY"); Rd = add("R", ["R_shell", "R_other"], "signedY")
        Cd = add("C", ["C_blocked", "C_shell", "C_other"], "signedY")
        nB = add("B", ["B"], "n"); nR = add("R", ["R_shell", "R_other"], "n")
        nC = add("C", ["C_blocked", "C_shell", "C_other"], "n")
        def ratio(a, b):
            return np.where(np.abs(b) > 1e-30, a / b, 0.0)
        shares = {
            "B_over_E_abs": ratio(B, B + R),
            "R_over_E_abs": ratio(R, B + R),
            "B_over_E_signed": ratio(Bd, Bd + Rd),
            "R_over_E_signed": ratio(Rd, Bd + Rd),
            "C_over_EU_abs": ratio(C, B + R + C),
            "B_over_EU_abs": ratio(B, B + R + C),
            "R_over_EU_abs": ratio(R, B + R + C),
            "C_over_EU_signed": ratio(Cd, Bd + Rd + Cd),
            "C_blocked_over_C_abs": ratio(add("Cb", ["C_blocked"], "absY"), C),
            "C_shell_over_C_abs": ratio(add("Cs", ["C_shell"], "absY"), C),
            "old_mix_near_over_outside_abs": ratio(
                add("near_all", ["B", "C_blocked"], "absY"), B + R + C),
            "rowcount_B_over_E": ratio(nB, nB + nR),
            "rowcount_C_over_EU": ratio(nC, nB + nR + nC),
            "B_Yabsrgb_over_absY": ratio(add("B", ["B"], "Y_absrgb"), B),
            "R_Yabsrgb_over_absY": ratio(add("R", ["R_shell", "R_other"], "Y_absrgb"), R),
            "C_Yabsrgb_over_absY": ratio(add("C", ["C_blocked", "C_shell", "C_other"], "Y_absrgb"), C),
        }
        # host contrasts of path absolute/signed/n
        host_contrast = {}
        for name, arr in (("B_absY", B), ("R_absY", R), ("C_absY", C),
                          ("B_signedY", Bd), ("R_signedY", Rd), ("C_signedY", Cd),
                          ("B_n", nB), ("R_n", nR), ("C_n", nC)):
            host_contrast[name] = arr  # fill outside host loop
        out[h] = {"paths": p,
                  "shares": {k: {"values": v.tolist(), "stats": st_stats(v),
                                 "mean": float(v.mean())}
                             for k, v in shares.items()},
                  "host_contrast": {}}
        host_inputs[h] = host_contrast
    # host contrasts nerf - gs (path and share)
    for h in HOSTS:
        for name in host_inputs[h]:
            d = host_inputs["nerf"][name] - host_inputs["gs"][name]
            out[h]["host_contrast"][name] = {
                "values": d.tolist(), "stats": st_stats(d)}
        for name in out[h]["shares"]:
            d = (np.asarray(out["nerf"]["shares"][name]["values"]) -
                 np.asarray(out["gs"]["shares"][name]["values"]))
            out[h].setdefault("share_host_contrast", {})[name] = {
                "values": d.tolist(), "stats": st_stats(d)}
    # partition totals and detail
    part = {}
    detail = {}
    for h in HOSTS:
        pt = {k: 0 for k in LEDGER}
        dt = {}
        zeros = {}
        for f in FRAMES:
            for seed in SEEDS:
                d = json.load(open(os.path.join(EVAL, f"{h}_JR256.json"), encoding="utf-8"))
                st = d["frames"][f]["seeds"][str(seed)]["stats"]
                for k in LEDGER:
                    pt[k] += int(st["partition511"][k])
                for k, v in (st.get("detail") or {}).items():
                    if isinstance(v, (int, float)):
                        dt[k] = dt.get(k, 0) + v
                for k, v in (st.get("zero") or {}).items():
                    if isinstance(v, (int, float)):
                        zeros[k] = zeros.get(k, 0) + v
        part[h] = pt
        detail[h] = dt
        out[h]["partition_total_JR"] = pt
        out[h]["detail_total_JR"] = dt
        out[h]["zero_total_JR"] = zeros
    return out


def sse_analysis():
    gt_raw, fg = {}, {}
    for f in FRAMES:
        exr = os.path.join(HL.DATA, "images", f + ".exr")
        img = cv2.imread(exr, cv2.IMREAD_UNCHANGED)
        gt_raw[f] = img[..., :3][..., ::-1].astype(np.float64)
        m = cv2.imread(os.path.join(HL.DATA, "masks", f + ".png"), cv2.IMREAD_GRAYSCALE)
        if m.shape != gt_raw[f].shape[:2]:
            m = cv2.resize(m, (gt_raw[f].shape[1], gt_raw[f].shape[0]),
                           interpolation=cv2.INTER_AREA)
        fg[f] = m > 127
    series = {"C0_J": ("J", "JB", "JR", "JE"),
              "C1_JC": ("JC", "JBC", "JRC", "JEC")}
    out = {"definitions": {
        "fg": "GT mask >127", "fg_eroded2": "fg eroded 5x5 square (2px inward)",
        "fg_inner2": "fg & ~fg_eroded2", "mixed_fg": "mixed_mask & fg",
        "mixed_bg": "mixed_mask & ~fg", "pure_obj_fg": "pure_obj_mask & fg",
        "pure_obj_all": "pure_obj_mask"}, "hosts": {}}
    for h in HOSTS:
        npzs = {t: np.load(os.path.join(EVAL, f"{h}_{t}256_lin.npz"))
                for t in ("J", "JB", "JR", "JE", "JC", "JBC", "JRC", "JEC")}
        agg = {}
        key_frames = {}
        for fi, f in enumerate(FRAMES):
            er = cv2.erode(fg[f].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            inner = fg[f] & ~er
            for si, seed in enumerate(SEEDS):
                mp = os.path.join(NEW, "masks", f"{h}_{f}_{seed}_masks.npz")
                if os.path.exists(mp):
                    mz = np.load(mp)
                    mixed = mz["mixed_mask"].astype(bool)
                    pure = mz["pure_obj_mask"].astype(bool)
                else:
                    mixed = np.zeros_like(fg[f])
                    pure = np.zeros_like(fg[f])
                regs = {"full": np.ones_like(fg[f]), "fg": fg[f],
                        "fg_eroded2": er, "fg_inner2": inner,
                        "mixed_fg": mixed & fg[f], "mixed_bg": mixed & ~fg[f],
                        "pure_obj_fg": pure & fg[f], "pure_obj_all": pure}
                raw = {t: npzs[t][f"{f}_{seed}_raw"].astype(np.float64)
                       for t in npzs}
                for sn, (ta, tb, tc, td) in series.items():
                    for rk, rm in regs.items():
                        if not rm.any():
                            continue
                        rr = split511.sse_split(raw[ta], raw[tb], raw[tc],
                                                raw[td], gt_raw[f], rm)
                        rec = agg.setdefault((sn, rk), {
                            "n_calls": 0, "n_pixels_sum": 0, "terms": {},
                            "relative_to_effect_max": 0.0,
                            "algebra_error_max": 0.0, "residual_L1_sum": 0.0,
                            "per_frame": []})
                        rec["n_calls"] += 1
                        rec["n_pixels_sum"] += int(rr["n_pixels"])
                        for k, v in rr.items():
                            if isinstance(v, (int, float)) and k != "n_pixels":
                                rec["terms"][k] = rec["terms"].get(k, 0.0) + float(v)
                        rec["relative_to_effect_max"] = max(
                            rec["relative_to_effect_max"], rr["relative_to_effect"])
                        rec["algebra_error_max"] = max(
                            rec["algebra_error_max"], abs(rr["algebra_error"]))
                        rec["residual_L1_sum"] += rr["residual_L1"]
                        if f in ("0116", "0128", "0041", "0054", "0078", "0104", "0166"):
                            rec["per_frame"].append({
                                "frame": f, "seed": seed,
                                "relative_to_effect": rr["relative_to_effect"],
                                "algebra_error": rr["algebra_error"],
                                "linear_B": rr["linear_B"], "square_B": rr["square_B"],
                                "linear_R": rr["linear_R"], "square_R": rr["square_R"],
                                "cross": rr["cross"], "correction": rr["correction"],
                                "delta": rr["delta"]})
        rec_h = {}
        for (sn, rk), rec in agg.items():
            npx = max(rec["n_pixels_sum"], 1)
            rec_h.setdefault(sn, {})[rk] = {
                "n_calls": rec["n_calls"], "n_pixels_total": rec["n_pixels_sum"],
                "mean_per_pixel": {k: v / npx for k, v in rec["terms"].items()},
                "sums": rec["terms"],
                "relative_to_effect_max": rec["relative_to_effect_max"],
                "algebra_error_max": rec["algebra_error_max"],
                "residual_L1_sum": rec["residual_L1_sum"],
                "key_frames": rec["per_frame"]}
        out["hosts"][h] = rec_h
        print("[analyze511] SSE done", h, flush=True)
    return out


def region_l20_analysis():
    """Raw/den region errors and L20 core/ring15/ring5 metrics."""
    def masks_for_host(h):
        mk = {}
        for f in FRAMES:
            exr = os.path.join(HL.DATA, "images", f + ".exr")
            img = cv2.imread(exr, cv2.IMREAD_UNCHANGED)
            raw = img[..., :3][..., ::-1].astype(np.float64)
            m = cv2.imread(os.path.join(HL.DATA, "masks", f + ".png"),
                           cv2.IMREAD_GRAYSCALE)
            if m.shape != raw.shape[:2]:
                m = cv2.resize(m, (raw.shape[1], raw.shape[0]),
                               interpolation=cv2.INTER_AREA)
            fg = m > 127
            lum = raw @ Y
            core = (~fg) & (lum > 20.0)
            dil = cv2.dilate(core.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            ring15 = dil & ~core & ~fg
            dil5 = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ring5 = dil5 & ~core & ~fg
            er = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            mk[f] = {"obs": raw, "lum": lum, "fg": fg, "er": er,
                     "inner": fg & ~er, "core": core,
                     "ring15": ring15, "ring5": ring5}
        return mk
    out = {"hosts": {}}
    for h in HOSTS:
        mk = masks_for_host(h)
        # add mixed/pure masks per frame/seed for region errors
        mixed = {}
        for f in FRAMES:
            for seed in SEEDS:
                mp = os.path.join(NEW, "masks", f"{h}_{f}_{seed}_masks.npz")
                if os.path.exists(mp):
                    z = np.load(mp)
                    mixed[(f, seed)] = (z["mixed_mask"].astype(bool),
                                        z["pure_obj_mask"].astype(bool))
        host_l20 = {}
        host_reg = {}
        for t in TAGS_ALL:
            p = os.path.join(EVAL, f"{h}_{t}256_lin.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            # L20: average raw luminance over seeds, per frame
            l20 = {}
            for reg in ("core", "ring15", "ring5"):
                vals = []
                per_frame = {}
                for f in FRAMES:
                    rm = mk[f][reg]
                    if not rm.any():
                        continue
                    ps = []
                    for seed in SEEDS:
                        k = f"{f}_{seed}_raw"
                        if k not in z.files:
                            ps = []
                            break
                        rgb = z[k].astype(np.float64)
                        ps.append((rgb @ Y)[rm])
                    if not ps:
                        continue
                    pred = np.mean(ps, 0)
                    obs = mk[f]["lum"][rm]
                    mse = float(np.mean((pred - obs) ** 2))
                    vals.append(mse)
                    per_frame[f] = {"mse": mse, "n_pixels": int(rm.sum())}
                l20[reg] = {"mean_mse": float(np.mean(vals)) if vals else None,
                            "n_frames": len(vals), "per_frame": per_frame}
            host_l20[t] = l20
            # region errors raw/den over all internal frames/seeds
            reg_err = {}
            for rk in ("fg", "fg_eroded2", "fg_inner2", "mixed_fg", "mixed_bg",
                       "pure_obj_fg", "pure_obj_all"):
                rec = {"n": 0, "raw_mse_sum": 0.0, "raw_mae_sum": 0.0,
                       "den_mse_sum": 0.0, "den_mae_sum": 0.0, "n_pixels_sum": 0}
                for f in FRAMES:
                    fg = mk[f]["fg"]
                    if rk == "fg":
                        rm = fg
                    elif rk == "fg_eroded2":
                        rm = mk[f]["er"]
                    elif rk == "fg_inner2":
                        rm = mk[f]["inner"]
                    else:
                        for seed in SEEDS:
                            pass
                    for seed in SEEDS:
                        if rk.startswith("mixed_") or rk.startswith("pure_obj"):
                            mz = mixed.get((f, seed))
                            if mz is None:
                                rm = np.zeros_like(fg)
                            else:
                                mixed_m, pure_m = mz
                                rm = ((mixed_m & fg) if rk == "mixed_fg" else
                                      (mixed_m & ~fg) if rk == "mixed_bg" else
                                      (pure_m & fg) if rk == "pure_obj_fg" else pure_m)
                        kraw = f"{f}_{seed}_raw"
                        kden = f"{f}_{seed}_den"
                        if not rm.any() or kraw not in z.files:
                            continue
                        g = mk[f]["obs"]
                        eraw = z[kraw].astype(np.float64) - g
                        eden = z[kden].astype(np.float64) - g
                        rec["n"] += 1
                        rec["n_pixels_sum"] += int(rm.sum())
                        rec["raw_mse_sum"] += float(np.sum(eraw[rm] ** 2))
                        rec["raw_mae_sum"] += float(np.sum(np.abs(eraw[rm])))
                        rec["den_mse_sum"] += float(np.sum(eden[rm] ** 2))
                        rec["den_mae_sum"] += float(np.sum(np.abs(eden[rm])))
                npx = max(rec["n_pixels_sum"], 1)
                reg_err[rk] = {
                    "n_calls": rec["n"], "n_pixels": rec["n_pixels_sum"],
                    "raw_mse": rec["raw_mse_sum"] / npx,
                    "raw_mae": rec["raw_mae_sum"] / npx,
                    "den_mse": rec["den_mse_sum"] / npx,
                    "den_mae": rec["den_mae_sum"] / npx,
                    "raw_psnr": float(10 * np.log10(1.0 / max(rec["raw_mse_sum"] / npx, 1e-12))),
                    "den_psnr": float(10 * np.log10(1.0 / max(rec["den_mse_sum"] / npx, 1e-12))),
                }
            host_reg[t] = reg_err
            print("[analyze511] region/L20", h, t, flush=True)
        out["hosts"][h] = {"l20": host_l20, "region_errors": host_reg}
    return out


def timing_summary():
    out = {}
    tdir = NEW + "/timing_clean"
    for h in HOSTS:
        hd = {}
        for t in ("A256", "J256", "JClear256", "N256"):
            p = os.path.join(tdir, f"{h}_{t}.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            walls, hots, pm, pf, rss = [], [], [], [], []
            for f, fr in d.get("frames", {}).items():
                for s, u in fr.get("seeds", {}).items():
                    walls.append(float(u["wall_s"]))
                    hots.append(float(u["hot_total_s"]))
                    pm.append(float(u["peak_mib"]))
                    pf.append(float(u["peak_full_mib"]))
                    if u.get("host_peak_rss_mib") is not None:
                        rss.append(float(u["host_peak_rss_mib"]))
            if not walls:
                continue
            hd[t] = {"n": len(walls), "wall_mean_s": float(np.mean(walls)),
                     "wall_sum_s": float(np.sum(walls)),
                     "hot_mean_s": float(np.mean(hots)),
                     "hot_sum_s": float(np.sum(hots)),
                     "peak_mib_max": float(np.max(pm)),
                     "peak_full_mib_max": float(np.max(pf)),
                     "host_peak_rss_mib_max": float(np.max(rss)) if rss else None,
                     "frames": sorted(d.get("frames", {}).keys())}
        if all(t in hd for t in ("A256", "J256", "JClear256", "N256")):
            hd["ratios"] = {
                "JClear_hot_over_A_hot": hd["JClear256"]["hot_mean_s"] / hd["A256"]["hot_mean_s"],
                "JClear_hot_over_J_hot": hd["JClear256"]["hot_mean_s"] / hd["J256"]["hot_mean_s"],
                "JClear_wall_over_A_wall": hd["JClear256"]["wall_mean_s"] / hd["A256"]["wall_mean_s"],
                "N_hot_over_JClear_hot": hd["N256"]["hot_mean_s"] / hd["JClear256"]["hot_mean_s"],
                "N_wall_over_JClear_wall": hd["N256"]["wall_mean_s"] / hd["JClear256"]["wall_mean_s"],
            }
        out[h] = hd
    return out


def main():
    plan = rd(os.path.join(NEW, "plan511.json"))
    mets = load_metrics()
    eff = effects_all(mets)
    scores = rd(os.path.join(NEW, "scores511.json"))
    rows = path_stats_from_eval()
    path = aggregate_path(rows)
    print("[analyze511] path stats done", flush=True)
    sse = sse_analysis()
    print("[analyze511] SSE done", flush=True)
    regl20 = region_l20_analysis()
    print("[analyze511] region/L20 done", flush=True)
    calib = rd(os.path.join(NEW, "jclear_calib.json"))
    jvalid = rd(os.path.join(NEW, "jclear_validation.json"))
    timing = timing_summary()
    light_split = (rd(os.path.join(NEW, "jclear_light_split.json"))
                   if os.path.exists(os.path.join(NEW, "jclear_light_split.json"))
                   else None)
    # path host contrasts computed inside aggregate_path; fix typo-safe
    # build per-metric summary for selected effects and hosts
    summary = {}
    for met in MET:
        summary[met] = {}
        for h in HOSTS + ["H"]:
            summary[met][h] = {}
            for k in eff[met][h]:
                arr = eff[met][h][k]
                summary[met][h][k] = st_stats(arr)
    # ---------------- decisions ----------------
    dec = {"prespecified": plan["decisions_preregistered"]}
    rule1 = {}
    for h in ("gs", "nerf"):
        rule1[h] = {k: effect_stat(eff, "psnr", h, k) for k in
                    ("B", "R", "C", "E", "IntBR", "BminusR",
                     "B_C0", "B_C1", "R_C0", "R_C1",
                     "IntBR_C0", "IntBR_C1")}
    # H host contrast
    rule1["H"] = {k: effect_stat(eff, "psnr", "H", k) for k in
                  ("B0_C0", "B1_C0", "B0_C1", "B1_C1", "R0_C0", "R1_C0",
                   "R0_C1", "R1_C1", "B", "R", "C", "E", "IntBR", "BminusR",
                   "IntBR_C0", "IntBR_C1", "B_C0", "B_C1", "R_C0", "R_C1",
                   "camera_shift_B", "camera_shift_R")}
    testB = {"main": rule1["H"]["B"], "dominance": st_stats(
        eff["psnr"]["H"]["B"] - eff["psnr"]["H"]["R"])}
    testB["passes"] = bool(
        testB["main"]["mean"] >= 0.50 and testB["dominance"]["ci"][0] > 0 and
        min(testB["main"]["seeds"]) > 0 and sum(v > 0 for v in testB["main"]["groups"]) >= 3 and
        testB["dominance"]["ci"][0] > 0)
    testR = {"main": rule1["H"]["R"], "dominance": st_stats(
        eff["psnr"]["H"]["R"] - eff["psnr"]["H"]["B"])}
    testR["passes"] = bool(
        testR["main"]["mean"] >= 0.50 and testR["dominance"]["ci"][0] > 0 and
        min(testR["main"]["seeds"]) > 0 and sum(v > 0 for v in testR["main"]["groups"]) >= 3 and
        testR["dominance"]["ci"][0] > 0)
    warnings = []
    for c in (0, 1):
        for j in (0, 1):
            x, y = [float(eff["psnr"]["H"][f"B{j}_C{c}"].mean()),
                    float(eff["psnr"]["H"][f"R{j}_C{c}"].mean())]
            if x * y < 0:
                warnings.append((f"order_reversal_H_B_or_R_j{j}_C{c}", x, y))
        if abs(float(eff["psnr"]["H"][f"IntBR_C{c}"].mean())) >= 0.50:
            warnings.append((f"large_IntBR_C{c}",
                             float(eff["psnr"]["H"][f"IntBR_C{c}"].mean())))
        for k in ("B", "R"):
            u, v = [float(eff["psnr"]["H"][f"{k}_C{c}"].mean()) for c in (0, 1)]
            if u * v < 0 or abs(u - v) >= 0.50:
                warnings.append((f"camera_setting_dependence_{k}", u, v))
    leader = "B" if testB["passes"] else ("R" if testR["passes"] else "unresolved")
    rule1.update({
        "B_dominance": testB, "R_dominance": testR,
        "conditional_warnings": warnings,
        "statistical_leader": leader,
        "score511_signal": scores.get("signal"),
        "R_other_total": {h: int(path[h]["partition_total_JR"]["R_other"])
                          for h in HOSTS},
        "B_total": {h: int(path[h]["partition_total_JR"]["B"]) for h in HOSTS},
        "R_shell_total": {h: int(path[h]["partition_total_JR"]["R_shell"]) for h in HOSTS},
        "shell_attribution_allowed": bool(all(
            path[h]["partition_total_JR"]["R_other"] == 0 for h in HOSTS)),
    })
    # Rule 2: JClear vs J both hosts
    r2 = {}
    for h in HOSTS:
        ps = effect_stat(eff, "psnr", h, "JClear-J")
        mae = effect_stat(eff, "fg_srgb_mae", h, "JClear-J")
        lp = effect_stat(eff, "lpips", h, "JClear-J")
        ps_gate = bool(ps["mean"] >= 0.20 and ps["ci"][0] > 0 and
                       min(ps["seeds"]) > 0 and
                       all(g >= -0.10 for g in ps["groups"]))
        mae_ok = bool(mae["mean"] < 0.0)
        lp_ok = bool(lp["mean"] <= 0.0)
        r2[h] = {"JClear-J": {"psnr": ps, "fg_srgb_mae": mae, "lpips": lp},
                 "psnr_gate": ps_gate, "mae_down": mae_ok, "lpips_not_up": lp_ok,
                 "pass": bool(ps_gate and mae_ok and lp_ok)}
    r2["pass_both_hosts"] = bool(all(r2[h]["pass"] for h in HOSTS))
    r2["decision"] = (
        "boundary_occlusion_rule_considered" if leader == "B" and r2["pass_both_hosts"]
        else ("JClear_failed_decompose_occupancy_attenuation_shell_mixed"
              if leader == "B" else
              "R_dominant_shell_calibration_route" if leader == "R"
              else "unresolved_report_residuals"))
    # Rule 3: camera JC-J
    r3 = {}
    for h in HOSTS:
        r3[h] = {k: effect_stat(eff, "psnr", h, k) for k in
                 ("JC-J", "C", "B", "R", "E")}
        r3[h]["fg_srgb_mae"] = effect_stat(eff, "fg_srgb_mae", h, "JC-J")
        r3[h]["lpips"] = effect_stat(eff, "lpips", h, "JC-J")
    obj_common = bool(all(r["B"]["mean"] > 0 or r["R"]["mean"] > 0
                          for r in (r3["gs"], r3["nerf"])))
    r3["camera_robust_both"] = bool(all(
        r3[h]["JC-J"]["mean"] > 0 and r3[h]["JC-J"]["ci"][0] > 0 and
        r3[h]["fg_srgb_mae"]["mean"] < 0 and r3[h]["lpips"]["mean"] <= 0
        for h in HOSTS))
    r3["object_common_gain"] = obj_common
    # Rule 4: JClear candidate vs A
    l20 = regl20["hosts"]
    r4 = {}
    for h in HOSTS:
        ps = effect_stat(eff, "psnr", h, "JClear-A")
        mae = effect_stat(eff, "fg_srgb_mae", h, "JClear-A")
        lp = effect_stat(eff, "lpips", h, "JClear-A")
        q_ok = bool(ps["mean"] >= 0.20 and ps["ci"][0] > 0 and
                    min(ps["seeds"]) > 0 and all(g >= -0.10 for g in ps["groups"]))
        mae_ok = bool(mae["mean"] < 0)
        lp_ok = bool(lp["mean"] <= 0)
        ratio20 = {}
        if h in l20 and l20[h].get("A") and l20[h].get("JClear"):
            for reg in ("core", "ring15"):
                a = l20[h]["A"][reg]["mean_mse"]
                b = l20[h]["JClear"][reg]["mean_mse"]
                ratio20[reg] = (b / a) if (a and b is not None) else None
        l20_ok = bool(all(v is not None and v <= 1.02 for v in ratio20.values())) if ratio20 else False
        r4[h] = {"JClear-A": {"psnr": ps, "fg_srgb_mae": mae, "lpips": lp},
                 "quality_gate": bool(q_ok and mae_ok and lp_ok),
                 "l20_ratio_vs_A": ratio20, "l20_ok": l20_ok,
                 "integral_main_ok": bool(calib["checks"]["main_le_1e5"]),
                 "integral_independent_ok": bool(calib["checks"]["independent_le_1pct"]),
                 "timing": timing.get(h, {}),
                 "timing_ok": None}
        rt = timing.get(h, {}).get("ratios")
        if rt:
            r4[h]["timing_ok"] = bool(
                rt["JClear_hot_over_A_hot"] <= 1.25 and rt["N_hot_over_JClear_hot"] >= 1.5)
        r4[h]["pass"] = bool(r4[h]["quality_gate"] and r4[h]["l20_ok"] and
                             r4[h]["integral_main_ok"] and
                             r4[h]["integral_independent_ok"] and
                             r4[h]["timing_ok"])
    r4["pass_both_hosts"] = bool(all(r4[h]["pass"] for h in HOSTS))
    dec.update({
        "rule1": rule1, "rule2": r2, "rule3": r3, "rule4": r4,
        "rule5": {
            "host_diff_E_H": rule1["H"]["E"],
            "host_diff_B_H": rule1["H"]["B"],
            "host_diff_R_H": rule1["H"]["R"],
            "host_diff_C_H": rule1["H"]["C"],
            "JClear_vs_J_both_hosts": r2["pass_both_hosts"],
            "JClear_candidate_pass": r4["pass_both_hosts"],
            "next_route": (
                "boundary_occlusion_rule" if r2["pass_both_hosts"] and leader == "B"
                else "shared_GS_representation_background_and_object_illumination"
                if r3["camera_robust_both"] and not obj_common
                else "JClear_decompose_and_do_not_tune_lamp_DC"
                if leader == "B" else
                "fixed_near_lamp_shell_calibration" if leader == "R"
                else "resolve_conditional_interaction"),
        },
    })
    # compact vs huge analysis output
    analysis = {
        "round": "5.11",
        "frames": FRAMES, "seeds": SEEDS, "hosts": HOSTS,
        "meta_note": "bootstrap shared 10000 seed 511; all intervals for these 16 frames only",
        "summary": summary,
        "score511_signal": scores.get("signal"),
        "paths": path,
        "sse": sse,
        "region_l20": regl20,
        "timing": timing,
        "jclear_calib": calib,
        "jclear_validation": jvalid,
        "jclear_light_split": light_split,
        "decisions": dec,
    }
    with open(NEW + "/analysis511.json", "w", encoding="utf-8") as fh:
        json.dump(analysis, fh, indent=1)
    with open(NEW + "/decisions511.json", "w", encoding="utf-8") as fh:
        json.dump(dec, fh, indent=1)
    print("[analyze511] wrote analysis511.json decisions511.json; leader", leader,
          "JClear pass both", r4["pass_both_hosts"], flush=True)


if __name__ == "__main__":
    main()
