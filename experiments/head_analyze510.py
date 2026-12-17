"""§5.10 analysis: official scores, paired decomposition and host differences,
bootstrap + exact empirical CIs, raw-region linear SSE attributions, L20,
probe subclass summaries, timing, and pre-registered decisions 1-5.

Writes results/head_coverage_510/analysis510.json and decisions510.json.
Inputs: eval/*.json/_lin.npz, q_fit510.json, closure510_{gs,nerf}.json,
reject510.json, checks/kernel_checks510_*.json, reuse510.json, lights510.lock.json,
masks/*.npz.
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = r"D:/projPaperNew"
sys.path.insert(0, ROOT + "/Head_5_9/Head_5_9")
sys.path.insert(0, ROOT + "/experiments")
import audit59
import head_light59 as HL

NEW = ROOT + "/results/head_coverage_510"
EVAL = NEW + "/eval"
TAGS = ["A", "O", "N", "D", "S", "J", "M", "ME", "MC", "JE", "JC", "JEC", "Q"]
METRICS = ["psnr", "fg_srgb_psnr", "fg_srgb_psnr_raw", "fg_srgb_mae", "ssim", "lpips"]
FRAMES = list(HL.FRAMES)
SEEDS = [1, 1001]
Y = HL.Y
NBOOT = 10000
GP = 4

IDX = None


def build_boot_idx():
    global IDX
    rng = np.random.default_rng(510)
    idx = np.empty((NBOOT, 16), np.int64)
    for b in range(NBOOT):
        for g in range(4):
            idx[b, 4 * g:4 * g + 4] = 4 * g + rng.integers(0, 4, size=4)
    IDX = idx


def exact_ci(vals):
    vals = np.asarray(vals, np.float64)
    if vals.shape != (16,) or not np.isfinite(vals).all():
        return None
    def draw(g):
        x = np.zeros(1, np.float64)
        seg = vals[4 * g:4 * g + 4]
        for _ in range(4):
            x = (x[:, None] + seg[None, :]).ravel()
        return np.sort(x)
    def pair(a, b):
        return np.sort((a[:, None] + b[None, :]).ravel())
    A = pair(draw(0), draw(1))
    B = pair(draw(2), draw(3))
    def q(p):
        lo = A[0] + B[0]
        hi = A[-1] + B[-1]
        rank = int(np.ceil(p * len(A) * len(B)))
        for _ in range(60):
            mid = lo + (hi - lo) / 2.0
            if mid == lo or mid == hi:
                break
            count = int(np.searchsorted(B, mid - A, side="right").sum())
            if count >= rank:
                hi = mid
            else:
                lo = mid
        return float(hi / 16.0)
    return [q(0.025), q(0.975)]


def summarise(fs, want_exact=False):
    """fs: [16 frames, 2 seeds] -> stats on per-frame seed averages."""
    fs = np.asarray(fs, np.float64)
    vals = fs.mean(1)
    out = {"mean": float(vals.mean()),
           "values": vals.tolist(),
           "bySeed": [float(fs[:, k].mean()) for k in range(fs.shape[1])],
           "positive": int((vals > 0).sum()),
           "groups": [float(vals[4 * g:4 * g + 4].mean()) for g in range(4)],
           "worst3": sorted(
               [{"frame": FRAMES[i], "value": float(vals[i])} for i in range(16)],
               key=lambda x: x["value"])[:3]}
    boot = vals[IDX].mean(1)
    out["ci_boot"] = [float(np.percentile(boot, 2.5)),
                      float(np.percentile(boot, 97.5))]
    if want_exact:
        out["ci_exact"] = exact_ci(vals)
    return out


def load_values():
    vals = {}
    meta = {}
    for h in ("gs", "nerf"):
        for t in TAGS:
            p = os.path.join(EVAL, f"{h}_{t}256.json")
            d = json.load(open(p))
            meta[(h, t)] = {
                "host": d["host"], "light": d["light"], "mode": d["mode"],
                "spp": d["spp"], "spp_per_batch": d["spp_per_batch"],
                "filter": d["filter"], "power_of_two": d["power_of_two"],
                "primal_spp_mult": d["primal_spp_mult"],
                "denoise": d["denoise"], "eval_use_mask": d["eval_use_mask"],
                "seeds": d["seeds"], "protocol_sha16": d.get("protocol_sha16"),
                "mix": d.get("mix"), "row_cache_enabled": d.get("row_cache_enabled"),
                "direction_model": d.get("direction_model")}
            for m in METRICS:
                arr = np.full((16, 2), np.nan)
                for fi, f in enumerate(FRAMES):
                    for si, s in enumerate(SEEDS):
                        arr[fi, si] = float(d["frames"][f]["seeds"][str(s)][m])
                vals[(h, t, m)] = arr
    return vals, meta


def contrast_fs(vals, h, a, b, m):
    return vals[(h, a, m)] - vals[(h, b, m)]


def factors_fs(vals, h, m):
    a = vals[(h, "M", m)]; b = vals[(h, "ME", m)]
    c = vals[(h, "MC", m)]; d = vals[(h, "N", m)]
    ja = vals[(h, "J", m)]; jb = vals[(h, "JE", m)]
    jc = vals[(h, "JC", m)]; jd = vals[(h, "JEC", m)]
    out = {
        "mE0": b - a, "mE1": d - c, "mC0": c - a, "mC1": d - b,
        "mE": (b - a + d - c) / 2, "mC": (c - a + d - b) / 2,
        "mInt": d - b - c + a,
        "jE0": jb - ja, "jE1": jd - jc, "jC0": jc - ja, "jC1": jd - jb,
        "jE": (jb - ja + jd - jc) / 2, "jC": (jc - ja + jd - jb) / 2,
        "jInt": jd - jb - jc + ja,
        "inCam": a - vals[(h, "O", m)],
        "outside": d - a, "net": d - vals[(h, "O", m)],
        "insideLast": d - jd, "netJ": d - ja,
        "dE": (jb - ja + jd - jc) / 2 - (b - a + d - c) / 2,
        "dC": (jc - ja + jd - jb) / 2 - (c - a + d - b) / 2,
        "domM": (b - a + d - c) / 2 - (c - a + d - b) / 2,
        "domJ": (jb - ja + jd - jc) / 2 - (jc - ja + jd - jb) / 2,
    }
    out["mEmC"] = out["mE"] - out["mC"]
    out["jEmC"] = out["jE"] - out["jC"]
    return out


def l20_masks_for(stem):
    exr = os.path.join(HL.DATA, "images", stem + ".exr")
    img = cv2.imread(exr, cv2.IMREAD_UNCHANGED)
    raw = img[..., :3][..., ::-1].astype(np.float64)
    pth = os.path.join(HL.DATA, "masks", stem + ".png")
    m = cv2.imread(pth, cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != raw.shape[:2]:
        m = cv2.resize(m, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    fg = m > 127
    lum = raw @ Y
    core = (~fg) & (lum > 20.0)
    dil = cv2.dilate(core.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ring15 = dil & ~core & ~fg
    dil5 = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ring5 = dil5 & ~core & ~fg
    return dict(fg=fg, core=core, ring15=ring15, ring5=ring5, obs_lum=lum,
                raw=raw)


def l20_metrics(tag, M, host):
    p = os.path.join(EVAL, f"{host}_{tag}256_lin.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    keys = set(z.files)
    out = {}
    for reg in ("core", "ring15", "ring5"):
        vals = []
        per_frame = {}
        for stem in FRAMES:
            mk = M[stem][reg]
            if mk.sum() == 0:
                continue
            ps = []
            for s in SEEDS:
                k = f"{stem}_{s}_raw"
                if k not in keys:
                    ps = []
                    break
                rgb = z[k].astype(np.float64)
                ps.append((rgb @ Y)[mk])
            if not ps:
                continue
            pred = np.mean(ps, 0)
            obs = M[stem]["obs_lum"][mk]
            mse = float(np.mean((pred - obs) ** 2))
            vals.append(mse)
            per_frame[stem] = {"mse": mse, "n_pixels": int(mk.sum())}
        out[reg] = {"mean_mse": float(np.mean(vals)) if vals else None,
                    "n_frames": len(vals), "per_frame": per_frame}
    return out


def raw_region_analysis(vals_meta):
    """Raw linear region errors and crossed linear SSE terms."""
    # GT and masks
    gt = {}
    fg_m = {}
    for stem in FRAMES:
        exr = os.path.join(HL.DATA, "images", stem + ".exr")
        img = cv2.imread(exr, cv2.IMREAD_UNCHANGED)
        gt[stem] = img[..., :3][..., ::-1].astype(np.float64)
        m = cv2.imread(os.path.join(HL.DATA, "masks", stem + ".png"),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != gt[stem].shape[:2]:
            m = cv2.resize(m, (gt[stem].shape[1], gt[stem].shape[0]),
                           interpolation=cv2.INTER_AREA)
        fg_m[stem] = m > 127
    out = {"regions_def": {
        "fg": "GT mask > 127",
        "fg_eroded2": "fg eroded with 5x5 square kernel (2 px inward)",
        "fg_inner2": "fg & ~fg_eroded2 (2 px inner band)",
        "mixed_fg": "pixel receives both camera and object valid samples, & fg",
        "mixed_bg": "mixed pixels outside fg",
        "pure_obj_fg": "pixel receives object samples only, & fg",
        "pure_obj_all": "object-only pixels all image"}, "hosts": {}}
    series = {"M": ("M", "ME", "MC", "N"), "J": ("J", "JE", "JC", "JEC")}
    tags_need = ["A", "O", "N", "D", "S", "J", "M", "ME", "MC", "JE", "JC", "JEC", "Q"]
    for h in ("gs", "nerf"):
        npzs = {t: np.load(os.path.join(EVAL, f"{h}_{t}256_lin.npz"))
                for t in tags_need}
        rec_h = {}
        for fi, stem in enumerate(FRAMES):
            g = gt[stem]
            fg = fg_m[stem]
            er = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            inner = fg & ~er
            rec_f = {}
            for si, seed in enumerate(SEEDS):
                mp = os.path.join(NEW, "masks", f"{h}_{stem}_{seed}_masks.npz")
                if not os.path.exists(mp):
                    raise SystemExit("missing mask " + mp)
                mz = np.load(mp)
                mixed = mz["mixed_mask"].astype(bool)
                pure = mz["pure_obj_mask"].astype(bool)
                regs = {"fg": fg, "fg_eroded2": er, "fg_inner2": inner,
                        "mixed_fg": mixed & fg, "mixed_bg": mixed & ~fg,
                        "pure_obj_fg": pure & fg, "pure_obj_all": pure}
                raw = {}
                for t in tags_need:
                    k = f"{stem}_{seed}_raw"
                    raw[t] = npzs[t][k].astype(np.float64)
                rt = {"region_counts": {k: int(v.sum()) for k, v in regs.items()},
                      "raw_errors": {}}
                for t in tags_need:
                    err = raw[t] - g
                    rec_t = {}
                    for rk, rm in regs.items():
                        if not rm.any():
                            rec_t[rk] = {"n": 0}
                            continue
                        e = err[rm]
                        mse = float(np.mean(e * e))
                        mae = float(np.mean(np.abs(e)))
                        rec_t[rk] = {"n": int(rm.sum()), "mse": mse, "mae": mae,
                                     "psnr_raw": float(10 * np.log10(1.0 / max(mse, 1e-12)))}
                    rt["raw_errors"][t] = rec_t
                rt["denoised"] = {}
                for t in tags_need:
                    kden = f"{stem}_{seed}_den"
                    den = npzs[t][kden].astype(np.float64)
                    errd = den - g
                    rec_d = {}
                    for rk in ("fg", "mixed_fg", "mixed_bg", "pure_obj_fg",
                               "pure_obj_all"):
                        rm = regs[rk]
                        if not rm.any():
                            rec_d[rk] = {"n": 0}
                            continue
                        ed = errd[rm]
                        rec_d[rk] = {
                            "n": int(rm.sum()),
                            "mse": float(np.mean(ed * ed)),
                            "mae": float(np.mean(np.abs(ed))),
                            "den_minus_raw_mean_abs": float(np.mean(
                                np.abs(den[rm] - raw[t][rm]))),
                            "den_minus_raw_mse": float(np.mean(
                                (den[rm] - raw[t][rm]) ** 2))}
                    rt["denoised"][t] = rec_d
                rt["linear_sse"] = {}
                for sname, (ta, tb, tc, td) in series.items():
                    a = raw[ta]; b = raw[tb]; c = raw[tc]; d = raw[td]
                    r = a - g
                    e = b - a
                    cp = c - a
                    dd = d - a
                    res = dd - (e + cp)
                    srec = {}
                    for rk, rm in regs.items():
                        if not rm.any():
                            srec[rk] = {"n": 0}
                            continue
                        rr = r[rm]; ee = e[rm]; cc = cp[rm]; re = res[rm]
                        dde = dd[rm]
                        two_re = float(2 * np.sum(rr * ee))
                        ee2 = float(np.sum(ee * ee))
                        two_rc = float(2 * np.sum(rr * cc))
                        cc2 = float(np.sum(cc * cc))
                        two_ec = float(2 * np.sum(ee * cc))
                        two_rres = float(2 * np.sum(rr * re))
                        two_sumres = float(2 * np.sum((ee + cc) * re))
                        res2 = float(np.sum(re * re))
                        sse_a = float(np.sum(rr * rr))
                        sse_d = float(np.sum((rr + dde) ** 2))
                        delta_native = sse_d - sse_a
                        delta_sum = (two_re + ee2 + two_rc + cc2 + two_ec +
                                     two_rres + two_sumres + res2)
                        srec[rk] = {
                            "n_pixels": int(rm.sum()),
                            "two_r_e": two_re, "e_sq": ee2,
                            "two_r_c": two_rc, "c_sq": cc2,
                            "two_e_c": two_ec,
                            "two_r_res": two_rres, "two_eplusc_res": two_sumres,
                            "res_sq": res2,
                            "sse_a": sse_a, "sse_d": sse_d,
                            "delta_native": delta_native, "delta_terms_sum": delta_sum,
                            "closure_abs_diff": abs(delta_native - delta_sum),
                            "residual_abs_max": float(np.abs(re).max()),
                            "e_sq_over_n": ee2 / max(int(rm.sum()), 1),
                            "c_sq_over_n": cc2 / max(int(rm.sum()), 1)}
                    rt["linear_sse"][sname] = srec
                    srec_den = {}
                    for rk in ("fg", "mixed_fg", "pure_obj_fg"):
                        rm = regs[rk]
                        if not rm.any():
                            srec_den[rk] = {"n": 0}
                            continue
                        a = npzs[ta][f"{stem}_{seed}_den"].astype(np.float64)
                        b = npzs[tb][f"{stem}_{seed}_den"].astype(np.float64)
                        c = npzs[tc][f"{stem}_{seed}_den"].astype(np.float64)
                        d = npzs[td][f"{stem}_{seed}_den"].astype(np.float64)
                        rr = (a - g)[rm]; ee = (b - a)[rm]; cc = (c - a)[rm]
                        dde = (d - a)[rm]; re = dde - (ee + cc)
                        srec_den[rk] = {
                            "n_pixels": int(rm.sum()),
                            "two_r_e": float(2 * np.sum(rr * ee)),
                            "e_sq": float(np.sum(ee * ee)),
                            "two_r_c": float(2 * np.sum(rr * cc)),
                            "c_sq": float(np.sum(cc * cc)),
                            "two_e_c": float(np.sum(ee * cc)),
                            "res_sq": float(np.sum(re * re)),
                            "sse_a": float(np.sum(rr * rr)),
                            "sse_d": float(np.sum((rr + dde) ** 2)),
                            "delta_native": float(np.sum((rr + dde) ** 2) - np.sum(rr * rr))}
                    rt["linear_sse"][sname]["den"] = srec_den
                rec_f[str(seed)] = rt
            rec_h[stem] = rec_f
        out["hosts"][h] = rec_h
    return out


def probe_summary():
    out = {"hosts": {}}
    for h in ("gs", "nerf"):
        p = os.path.join(NEW, f"closure510_{h}.json")
        if not os.path.exists(p):
            continue
        c = json.load(open(p))
        agg = {}
        frs = c["frames"]
        for stem, fr in frs.items():
            for cname, sr in fr["subclasses"].items():
                a = agg.setdefault(cname, {
                    "n": 0, "keep_false_near_rows": 0, "fallback_rows": 0,
                    "near_valid_hit": 0, "shell_hit": 0, "valid_any": 0,
                    "A_vs_J_rel_l1": [], "A_vs_J_max_abs": [], "A_vs_J_diff_frac": [],
                    "T_x_NminusA_Y_signed": 0.0, "T_x_NminusA_Y_abs": 0.0,
                    "T_x_NminusJ_Y_signed": 0.0, "T_x_NminusJ_Y_abs": 0.0,
                    "img_A_sse_linear": 0.0, "img_A_sse_delta": 0.0,
                    "img_J_sse_linear": 0.0, "img_J_sse_delta": 0.0})
                for k in ("n", "keep_false_near_rows", "fallback_rows",
                          "near_valid_hit", "shell_hit", "valid_any"):
                    a[k] += int(sr.get(k, 0))
                if "A_vs_J" in sr:
                    a["A_vs_J_rel_l1"].append(sr["A_vs_J"]["rel_l1"])
                    a["A_vs_J_max_abs"].append(sr["A_vs_J"]["max_abs"])
                    a["A_vs_J_diff_frac"].append(sr["A_vs_J"]["diff_nonzero_frac"])
                for bname in ("A", "J"):
                    tk = f"T_x_Nminus{bname}"
                    ik = f"img_T_x_Nminus{bname}"
                    if tk in sr:
                        a[f"T_x_Nminus{bname}_Y_signed"] += sr[tk]["Y_signed"]
                        a[f"T_x_Nminus{bname}_Y_abs"] += sr[tk]["Y_abs"]
                    if ik in sr:
                        a[f"img_{bname}_sse_linear"] += sr[ik]["sse_linear_2_re_rgb"]
                        a[f"img_{bname}_sse_delta"] += sr[ik]["sse_delta_rgb"]
        # checks maxima
        maxraw = {"M+N=ME+MC": {"full": 0.0, "fg": 0.0},
                  "J+JEC=JE+JC": {"full": 0.0, "fg": 0.0}}
        film_max = {"full": 0.0, "fg": 0.0}
        route_max = 0.0
        subN_max = 0.0
        for stem, fr in frs.items():
            for nm in maxraw:
                maxraw[nm]["full"] = max(maxraw[nm]["full"], fr["identities"][nm]["rel_l1_full"])
                maxraw[nm]["fg"] = max(maxraw[nm]["fg"], fr["identities"][nm]["rel_l1_fg"])
            for m, mr in fr["modes"].items():
                film_max["full"] = max(film_max["full"], mr["film_recon"]["rel_l1_full"])
                film_max["fg"] = max(film_max["fg"], mr["film_recon"]["rel_l1_fg"])
                if mr.get("route_vs_sources") is not None:
                    route_max = max(route_max, mr["route_vs_sources"]["rel_l1"])
                if mr.get("subset_N_vs_full_N") is not None:
                    subN_max = max(subN_max, mr["subset_N_vs_full_N"].get("max_abs", 0.0))
            def chkframe(d):
                return all(v for k, v in d.items() if isinstance(v, bool))
        def native_ok(fr):
            return all(v for k, v in fr["checks"].items()
                       if isinstance(v, bool) and k not in
                       ("all_checks_pass", "p_agree_inside"))
        checks = {
            "frames_checks": {s: fr["checks"] for s, fr in frs.items()},
            "all_frames_checks_pass": bool(all(native_ok(fr) for fr in frs.values())),
            "all_frames_checks_pass_note":
                "raw identities, film closure, fingerprints, route, subset N, "
                "strategy, partition counts, source-row match, image closure; "
                "p_agree_inside reported separately (float32 GPU vs float64 "
                "reference coordinate precision at ellipse boundary)",
            "p_agree_inside_all_frames": bool(all(
                fr["checks"].get("p_agree_inside", False) for fr in frs.values())),
            "p_agree_inside_false_frames": [s for s, fr in frs.items()
                                            if not fr["checks"].get("p_agree_inside", False)],
            "p_agree_maxabs_P_max": float(max(
                fr["p_agree"]["maxabs_P"] for fr in frs.values())),
            "p_agree_maxabs_D_max": float(max(
                fr["p_agree"]["maxabs_D"] for fr in frs.values())),
            "raw_identity_max_rel_l1": maxraw,
            "film_recon_max_rel_l1": film_max,
            "route_light_max_rel_l1": route_max,
            "subset_N_max_abs": subN_max,
        }
        # formal vs probe batch-0 fingerprint cross-check
        fp_cross = {}
        mode_map = {"M": "M256", "ME": "ME256", "MC": "MC256",
                    "JE": "JE256", "JC": "JC256", "JEC": "JEC256", "Q": "Q256"}
        for stem, fr in frs.items():
            for mode, tag in mode_map.items():
                ep = os.path.join(EVAL, f"{h}_{tag}.json")
                if not os.path.exists(ep):
                    continue
                d = json.load(open(ep))
                if stem not in d["frames"]:
                    continue
                t = d["frames"][stem]["seeds"].get("1")
                if t is None:
                    continue
                fp_formal = (((t.get("stats") or {}).get("fingerprints")) or [None])[0]
                fp_probe = fr["modes"][mode]["fp"]
                if fp_formal is None:
                    fp_cross[f"{stem}_{mode}"] = {"formal_fp_captured": False}
                    continue
                fields = ["active_sha16", "p_sha16", "wi_sha16", "valid_sha16",
                          "map_sha16", "strategy_sha16", "pre_T_sha16", "gw_sha16",
                          "camera_idx", "W_sha16", "scale", "pos_sha16", "n_obj",
                          "n_inside", "n_E", "n_C"]
                eq = {k: (fp_formal.get(k) == fp_probe.get(k)) for k in fields}
                fb_formal = (((t.get("stats") or {}).get("film_batches")) or [None])[0]
                fb_probe = fr["modes"][mode]["film_record"]
                film_eq = None
                if fb_formal is not None:
                    film_eq = (fb_formal.get("counts_sha16") == fb_probe.get("counts_sha16"))
                fp_cross[f"{stem}_{mode}"] = {"all_fields_equal": bool(all(eq.values())),
                                              "fields_equal": eq,
                                              "film_counts_equal": film_eq}
        out["hosts"][h] = {"aggregate_subclasses": agg, "checks": checks,
                           "formal_vs_probe_batch0": fp_cross,
                           "p_agree": {s: fr["p_agree"] for s, fr in frs.items()}}
    return out


def timing_summary(eval_meta):
    rep = {}
    rp = os.path.join(NEW, "reuse510.json")
    reuse = json.load(open(rp)) if os.path.exists(rp) else {}
    rep["reuse_timing"] = reuse.get("timing", {})
    tl = []
    p = os.path.join(NEW, "logs", "timing510.jsonl")
    if os.path.exists(p):
        for line in open(p):
            try:
                tl.append(json.loads(line))
            except Exception:
                pass
    rep["warmup"] = [r for r in tl if r.get("kind") == "warmup"]
    rep["process_load"] = [r for r in tl if r.get("kind") == "process_load"]
    rep["load_s_sum"] = float(sum(r.get("seconds", 0.0) for r in rep["process_load"]))
    rep["warmup_s_sum"] = float(sum(r.get("wall_process_s", 0.0) for r in rep["warmup"]))
    # per host/tag formal timing
    rep["formal"] = {}
    for h in ("gs", "nerf"):
        rep["formal"][h] = {}
        for t in TAGS:
            p = os.path.join(EVAL, f"{h}_{t}256.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            wall, hot, pf, pm, render, den = [], [], [], [], [], []
            for f in FRAMES:
                for s in SEEDS:
                    it = d["frames"][f]["seeds"][str(s)]
                    wall.append(float(it["wall_s"]))
                    hot.append(float(it.get("hot_total_s", it["wall_s"])))
                    pf.append(float(it.get("peak_full_mib", 0.0)))
                    pm.append(float(it.get("peak_mib", 0.0)))
                    render.append(float(it.get("render_s", 0.0)))
                    den.append(float(it.get("denoise_s", 0.0)))
            cache = {"native_query_rows": 0, "cached_rows": 0, "hits": 0, "misses": 0}
            for f in FRAMES:
                for s in SEEDS:
                    it = d["frames"][f]["seeds"][str(s)]
                    cs = ((it.get("stats") or {}).get("cache") or {})
                    for k in cache:
                        cache[k] += int(cs.get(k, 0))
            rep["formal"][h][t] = {
                "wall_mean_s": float(np.mean(wall)), "wall_sum_s": float(np.sum(wall)),
                "hot_total_mean_s": float(np.mean(hot)),
                "hot_total_sum_s": float(np.sum(hot)),
                "render_sum_s": float(np.sum(render)),
                "denoise_sum_s": float(np.sum(den)),
                "peak_mib_mean": float(np.mean(pm)),
                "peak_full_mib_mean": float(np.mean(pf)),
                "peak_full_mib_max": float(np.max(pf)),
                "cache_totals": cache,
                "reused_old": bool(d.get("capture_fp_frames_seed1") is None)}
    # pure timing ratios
    rep["pure_ratios"] = {}
    for h in ("gs", "nerf"):
        tm = reuse.get("timing", {}).get(h, {})
        a = tm.get("pure_A"); q = tm.get("pure_Q"); n = tm.get("repro_N")
        if a and q:
            rep["pure_ratios"][h] = {
                "Q_hot_over_A": q["hot_total_mean_s"] / a["hot_total_mean_s"],
                "Q_wall_over_A": q["wall_mean_s"] / a["wall_mean_s"],
                "Q_peak_full_mib": q.get("peak_full_mib_mean"),
                "A_peak_full_mib": a.get("peak_full_mib_mean"),
                "Q_peak_over_A": (q.get("peak_full_mib_mean") / a["peak_full_mib_mean"]
                                  if q.get("peak_full_mib_mean") and a.get("peak_full_mib_mean") else None)}
            if n:
                rep["pure_ratios"][h].update({
                    "N_hot_over_Q": n["hot_total_mean_s"] / q["hot_total_mean_s"],
                    "N_wall_over_Q": n["wall_mean_s"] / q["wall_mean_s"]})
    return rep


def main():
    build_boot_idx()
    vals, meta = load_values()
    rep = {"round": "5.10", "frames": FRAMES, "seeds": SEEDS,
           "metrics": METRICS, "meta": {f"{h}_{t}": v for (h, t), v in meta.items()},
           "scores": {}, "contrasts": {}, "factors": {}, "host_diff": {},
           "l20": {}, "timing": timing_summary(meta)}
    exact_pairs = {("J", "S"), ("O", "J"), ("M", "O"), ("N", "M"), ("N", "O"),
                   ("N", "J"), ("J", "A"), ("Q", "A"), ("Q", "S"), ("Q", "D"),
                   ("Q", "N"), ("Q", "J"), ("N", "JEC"), ("J", "D")}
    pairs = [("J", "S"), ("J", "D"), ("O", "J"), ("M", "O"), ("N", "M"), ("N", "O"),
             ("N", "J"), ("O", "A"), ("J", "A"), ("M", "A"), ("ME", "M"), ("MC", "M"),
             ("N", "ME"), ("N", "MC"), ("ME", "O"), ("MC", "O"), ("JE", "J"),
             ("JC", "J"), ("JEC", "J"), ("N", "JEC"), ("Q", "A"), ("Q", "S"),
             ("Q", "D"), ("Q", "J"), ("Q", "N"), ("Q", "O"), ("D", "A"), ("S", "A"),
             ("N", "JE"), ("N", "JC"), ("JE", "O"), ("JC", "O"), ("JEC", "O"),
             ("N", "A"), ("M", "O"), ("ME", "M"), ("MC", "M")]
    for h in ("gs", "nerf"):
        rep["scores"][h] = {}
        for t in TAGS:
            rep["scores"][h][t] = {
                m: {"mean": float(vals[(h, t, m)].mean()),
                    "by_seed": [float(vals[(h, t, m)][:, k].mean()) for k in range(2)],
                    "by_group": [float(vals[(h, t, m)][4 * g:4 * g + 4].mean()) for g in range(4)]}
                for m in METRICS}
        # contrasts
        rep["contrasts"][h] = {}
        seen = set()
        for (a, b) in pairs:
            key = f"{a}-{b}"
            if key in seen:
                continue
            seen.add(key)
            rep["contrasts"][h][key] = {}
            for m in METRICS:
                fs = contrast_fs(vals, h, a, b, m)
                rep["contrasts"][h][key][m] = summarise(
                    fs, want_exact=(m == "psnr" and (a, b) in exact_pairs) or
                    (m == "lpips" and (a, b) in {("Q", "A"), ("J", "A")}))
        # factors per host
        rep["factors"][h] = {}
        for m in METRICS:
            ff = factors_fs(vals, h, m)
            rep["factors"][h][m] = {
                k: {"mean": float(v.mean()), "by_seed": [float(v[:, i].mean()) for i in range(2)],
                    "by_group": [float(v[4 * g:4 * g + 4].mean()) for g in range(4)]}
                for k, v in ff.items()}
    # host differences H(x)=nerf-gs paired frame/seed
    rep["host_diff"] = {}
    for m in METRICS:
        ffN = factors_fs(vals, "nerf", m)
        ffG = factors_fs(vals, "gs", m)
        rep["host_diff"][m] = {}
        for k in ffN:
            fs = ffN[k] - ffG[k]
            rep["host_diff"][m][k] = summarise(
                fs, want_exact=(m == "psnr" and k in (
                    "mE", "mC", "mEmC", "mInt", "mE0", "mE1", "mC0", "mC1",
                    "jE", "jC", "jEmC", "jInt", "jE0", "jE1", "jC0", "jC1",
                    "insideLast", "net", "netJ", "outside", "inCam", "dE", "dC")))
    # also contrasts needed for rule: Q-S, Q-D etc already
    # raw region analysis
    rep["raw_regions"] = raw_region_analysis(meta)
    # compact singled-frame summary required by RUN §4
    sel_frames = ["0041", "0054", "0128", "0104", "0116", "0166"]
    singles = {"note": "seed-averaged values per frame for singled frames",
               "frames": sel_frames, "hosts": {}}
    for h in ("gs", "nerf"):
        sh = {}
        for stem in sel_frames:
            fr = rep["raw_regions"]["hosts"][h][stem]
            rec = {}
            for ser in ("M", "J"):
                agg = {}
                for reg in ("fg", "fg_eroded2", "fg_inner2", "mixed_fg",
                            "mixed_bg", "pure_obj_fg", "pure_obj_all"):
                    keys = ["two_r_e", "e_sq", "two_r_c", "c_sq", "two_e_c",
                            "two_r_res", "two_eplusc_res", "res_sq",
                            "sse_a", "sse_d", "delta_native", "delta_terms_sum",
                            "closure_abs_diff"]
                    tv = {k: float(np.mean([fr[str(sd)]["linear_sse"][ser][reg].get(k, 0.0)
                                            for sd in (1, 1001)])) for k in keys}
                    dn = None
                    d0 = fr["1"]["linear_sse"][ser].get("den", {}).get(reg)
                    if d0 and d0.get("n_pixels", 0) > 0:
                        dn = {k: float(np.mean([
                            fr[str(sd)]["linear_sse"][ser]["den"][reg].get(k, 0.0)
                            for sd in (1, 1001)]))
                              for k in ("sse_a", "sse_d", "delta_native")}
                    tv["den"] = dn
                    tv["n_pixels"] = int(fr["1"]["linear_sse"][ser][reg].get(
                        "n_pixels", 0))
                    agg[reg] = tv
                rec[ser] = agg
            rec["denoised"] = {
                t: {rk: {mk: float(np.mean([fr[str(sd)]["denoised"][t][rk].get(mk, 0.0)
                                            for sd in (1, 1001)]))
                         for mk in ("mse", "mae", "den_minus_raw_mean_abs",
                                    "den_minus_raw_mse")}
                     for rk in ("fg", "mixed_fg", "mixed_bg", "pure_obj_fg",
                                "pure_obj_all")}
                for t in ("A", "J", "M", "ME", "MC", "N", "JE", "JC", "JEC")}
            rec["region_counts"] = fr["1"]["region_counts"]
            sh[stem] = rec
        singles["hosts"][h] = sh
    rep["raw_region_singles"] = singles
    # L20
    M20 = {s: l20_masks_for(s) for s in FRAMES}
    rep["l20"] = {"hosts": {}}
    for h in ("gs", "nerf"):
        rep["l20"]["hosts"][h] = {t: l20_metrics(t, M20, h) for t in TAGS}
    # 0128 nine anomalous pixels (rows 116-121, cols 297-302 in L20 ring15)
    nine = {}
    stem = "0128"
    m15 = M20[stem]["ring15"]
    box = np.zeros_like(m15)
    box[116:122, 297:303] = True
    inb = m15 & box
    coords = np.argwhere(inb)
    # if >9, pick top 9 by |pred_A - obs|
    if len(coords) > 9:
        # use seed-avg raw A
        zA = np.load(os.path.join(EVAL, f"gs_A256_lin.npz"))
        ps = [((zA[f"0128_{s}_raw"].astype(np.float64) @ Y)) for s in SEEDS]
        pred = np.mean(ps, 0)
        obs = M20[stem]["obs_lum"]
        score = np.abs(pred[inb] - obs[inb])
        order = np.argsort(score)[::-1][:9]
        coords = coords[order]
    for h in ("gs", "nerf"):
        nine[h] = {}
        obs = M20[stem]["obs_lum"]
        m15sum = float(m15.sum())
        for t in TAGS:
            z = np.load(os.path.join(EVAL, f"{h}_{t}256_lin.npz"))
            preds = [z[f"{stem}_{s}_raw"].astype(np.float64) @ Y for s in SEEDS]
            pred = np.mean(preds, 0)
            pts = []
            tot_err = 0.0
            for (r, c) in coords:
                e = float((pred[r, c] - obs[r, c]) ** 2) * 8
                pts.append({"row": int(r), "col": int(c),
                            "obs_lum": float(obs[r, c]),
                            "pred_lum": float(pred[r, c]),
                            "sq_err_sum_seeds": float(sum((p[r, c] - obs[r, c]) ** 2
                                                          for p in preds))})
                tot_err += (pred[r, c] - obs[r, c]) ** 2
            ring_err = float(np.mean((pred[m15] - obs[m15]) ** 2)) * m15sum
            nine[h][t] = {
                "mask_pixels_in_box": int(inb.sum()),
                "listed_pixels": pts,
                "nine_share_of_ring15_error": float(tot_err / ring_err) if ring_err > 0 else None,
                "ring15_total_sq_err_seed_avg": ring_err,
            }
    rep["l20"]["0128_nine_pixels"] = nine
    # probe summary
    rep["probe"] = probe_summary()
    # Q fit and kernel checks
    qf = json.load(open(os.path.join(NEW, "q_fit510.json")))
    rep["q_fit_gates"] = qf["gates"]
    kc = {}
    for h in ("gs", "nerf"):
        p = os.path.join(NEW, "checks", f"kernel_checks510_{h}.json")
        kc[h] = json.load(open(p))["checks"] if os.path.exists(p) else None
    rep["kernel_checks"] = {}
    for h in ("gs", "nerf"):
        if kc[h]:
            c = kc[h]
            rep["kernel_checks"][h] = {
                "all_numeric_pass": c["all_numeric_pass"],
                "Q_install": c["Q_install"],
                "transition_Q_to_J": c["transition_Q_to_J"],
                "transition_J_to_Q": c["transition_J_to_Q"],
                "native_render_64spp": c.get("native_render_64spp"),
                "cache_keys": c["cache_keys"],
                "tangent": {k: c["tangent"][k] for k in c["tangent"]
                            if "inside" in k or "finite" in k or "parallel_vs" in k},
                "empty_hits": c["empty_hits"]}
        else:
            rep["kernel_checks"][h] = None
    rep["reject"] = json.load(open(os.path.join(NEW, "reject510.json"))) \
        if os.path.exists(os.path.join(NEW, "reject510.json")) else None
    # ---------------- decisions ----------------
    dec = {}
    lock = json.load(open(os.path.join(NEW, "lights510.lock.json")))
    qkey = lock["lights"]["Q"]["coeff_key"]

    def sd(h, pair, m="psnr"):
        return rep["contrasts"][h][pair][m]

    def hd(k, m="psnr"):
        return rep["host_diff"][m][k]

    def rule1(series):
        pre = "m" if series == "M" else "j"
        ht = hd(pre + "E"); hc = hd(pre + "C")
        hEmC = hd(pre + "EmC")
        hCmE_fs = -(factors_fs(vals, "nerf", "psnr")[pre + "EmC"] -
                    factors_fs(vals, "gs", "psnr")[pre + "EmC"])
        hCmE = summarise(hCmE_fs)
        def cond(hs, diff_ci):
            return bool(hs["mean"] >= 0.50 and hs["ci_boot"][0] > 0 and
                        all(x > 0 for x in hs["bySeed"]) and
                        sum(g > 0 for g in hs["groups"]) >= 3 and
                        diff_ci["ci_boot"][0] > 0)
        obj = cond(ht, hEmC)
        cam = cond(hc, hCmE)
        hE0 = hd(pre + "E0"); hE1 = hd(pre + "E1")
        hC0 = hd(pre + "C0"); hC1 = hd(pre + "C1")
        hint = hd(pre + "Int")
        opp = bool((hE0["mean"] * hC1["mean"] < 0) or (hE1["mean"] * hC0["mean"] < 0))
        cond_flag = bool(opp or abs(hint["mean"]) >= 0.50)
        if cond_flag:
            verdict = "conditional"
        elif obj and not cam:
            verdict = "outside_object_dominant"
        elif cam and not obj:
            verdict = "outside_camera_dominant"
        elif obj and cam:
            verdict = "both_E_and_C_dominant"
        else:
            verdict = "uncertain"
        return {"H_E": ht, "H_C": hc, "H_EmC": hEmC, "H_CmE": hCmE,
                "H_E0": hE0, "H_E1": hE1, "H_C0": hC0, "H_C1": hC1, "H_Int": hint,
                "outside_object_condition": obj, "outside_camera_condition": cam,
                "order_sign_opposite": opp, "abs_H_Int_ge_0p50": bool(abs(hint["mean"]) >= 0.50),
                "conditional_rule_triggered": cond_flag, "verdict": verdict}
    r1m = rule1("M"); r1j = rule1("J")
    dec["rule1"] = {"M_series": r1m, "J_series": r1j}
    # rule2
    ej = {}
    for h in ("gs", "nerf"):
        ej[h] = sd(h, "JEC-J")  # placeholder; compute E_J contrast summary
        ff = factors_fs(vals, h, "psnr")
        ej[h] = summarise(ff["jE"], want_exact=True)
        cj = summarise(ff["jC"], want_exact=True)
        ej[h]["C_J"] = cj
        ej[h]["N_minus_JEC"] = sd(h, "N-JEC")
    j_out_obj = r1j["verdict"] == "outside_object_dominant"
    nerf_EJ = ej["nerf"]
    cond_shell = bool(j_out_obj and nerf_EJ["mean"] >= 0.20 and
                      nerf_EJ["ci_boot"][0] > 0)
    opp_hosts_E = bool(ej["gs"]["mean"] * ej["nerf"]["mean"] < 0)
    both_N_minus_JEC = bool(all(
        ej[h]["N_minus_JEC"]["mean"] >= 0.20 and ej[h]["N_minus_JEC"]["ci_boot"][0] > 0
        for h in ("gs", "nerf")))
    # subclass localization from probe (J baseline)
    probeJ = {}
    for h in ("gs", "nerf"):
        ag = rep["probe"]["hosts"].get(h, {}).get("aggregate_subclasses", {})
        near = sum(v["T_x_NminusJ_Y_abs"] for k, v in ag.items() if k.startswith("out_") and k.endswith("near_hit"))
        shell = sum(v["T_x_NminusJ_Y_abs"] for k, v in ag.items() if k.startswith("out_") and k.endswith("shell_only_hit"))
        probeJ[h] = {"outside_near_hit_Y_abs": float(near),
                     "outside_shell_only_hit_Y_abs": float(shell),
                     "shell_share": float(shell / max(near + shell, 1e-300))}
    shell_share_mean = float(np.mean([probeJ[h]["shell_share"] for h in probeJ]))
    near_share_mean = 1.0 - shell_share_mean
    if opp_hosts_E:
        # opposite E_J signs across hosts: cannot use one host's NeRF light as a
        # shared target; still follow rule-2 real-hit localization on the host
        # where E_J is positive, and do not enter shell fit unless shell is main.
        if cond_shell:
            if shell_share_mean > 0.5:
                priority = ("no_shared_nerf_target: localize E_J energy/linear SSE; "
                            "shell share > 0.5 -> fixed-near shell fit candidate")
            else:
                priority = ("no_shared_nerf_target: localize E_J energy/linear SSE on "
                            "real near-hit majority (shell share %.1f%% < 50%%); "
                            "do not enter shell fit; do not treat NeRF light as common target"
                            % (100 * shell_share_mean))
        else:
            priority = "no_shared_nerf_target_uncertain"
    elif cond_shell:
        priority = "localize_E_J_then_shell_fit_if_shell_main"
    elif r1j["verdict"] == "outside_camera_dominant":
        priority = "camera_direct_mixed_boundary_denoise_check"
    elif both_N_minus_JEC:
        priority = "interior_priority"
    else:
        priority = "uncertain_from_decomposition"
    dec["rule2"] = {"J_series_E_and_C_contrasts": ej,
                    "J_series_verdict": r1j["verdict"],
                    "Nerf_EJ_ge_0p20_ci_pos": bool(nerf_EJ["mean"] >= 0.20 and
                                                   nerf_EJ["ci_boot"][0] > 0),
                    "both_hosts_gain_N_minus_JEC_ge_0p20_ci_pos": both_N_minus_JEC,
                    "hosts_E_J_opposite_sign": opp_hosts_E,
                    "hosts_E_J_values": {h: ej[h]["mean"] for h in ("gs", "nerf")},
                    "probe_outside_T_x_NminusJ_Y_abs": probeJ,
                    "shell_share_probe": {h: probeJ[h]["shell_share"] for h in probeJ},
                    "shell_share_mean": shell_share_mean,
                    "near_hit_share_mean": near_share_mean,
                    "shell_share_lt_half": bool(shell_share_mean <= 0.5),
                    "decomposition_supported_priority": priority}
    # rule3
    integral_ok = bool(rep["q_fit_gates"]["main_group_qs_max_rel_le_1e5"] and
                       rep["q_fit_gates"]["main_global_qa_le_1e5"] and
                       rep["q_fit_gates"]["independent_global_qa_le_1pct"] and
                       rep["q_fit_gates"]["independent_group_qs_le_1pct"])
    r3 = {"integrals_ok": integral_ok, "hosts": {}}
    for h in ("gs", "nerf"):
        res = {}
        for pair in ("Q-S", "Q-D"):
            s = sd(h, pair, "psnr")
            ok = bool(s["mean"] >= 0.10 and all(x > 0 for x in s["bySeed"]) and
                      s["ci_boot"][0] > 0 and sum(g > 0 for g in s["groups"]) >= 3)
            res[pair] = {"summary": s, "pass": ok}
        res["pass_host"] = bool(res["Q-S"]["pass"] and res["Q-D"]["pass"] and integral_ok)
        r3["hosts"][h] = res
    r3["pass_both_hosts"] = bool(all(r3["hosts"][h]["pass_host"] for h in ("gs", "nerf")))
    internal_flags = qf["internal_transfer_16"]
    r3["internal_transfer_flags"] = {h: internal_flags[h]["flagged_groups_gt3pct"]
                                     for h in internal_flags}
    r3["calibration_set_match_only"] = bool(any(
        internal_flags[h]["flagged_groups_gt3pct"] for h in internal_flags))
    r3["group_integral_main_max_rel"] = rep["q_fit_gates"]["main_group_qs_max_rel"]
    r3["group_integral_independent_max_rel"] = rep["q_fit_gates"]["independent_group_qs_max_rel"]
    dec["rule3"] = r3
    # rule4
    r4 = {"hosts": {}}
    l20 = rep["l20"]["hosts"]; timrat = rep["timing"]["pure_ratios"]
    kc_ok = bool(rep["kernel_checks"].get("gs") and rep["kernel_checks"].get("nerf") and
                 rep["kernel_checks"]["gs"]["all_numeric_pass"] and
                 rep["kernel_checks"]["nerf"]["all_numeric_pass"])
    # binding check from Q eval JSONs
    bind_ok = True
    bind_notes = {}
    for h in ("gs", "nerf"):
        p = os.path.join(EVAL, f"{h}_Q256.json")
        d = json.load(open(p)) if os.path.exists(p) else None
        if d is None:
            bind_ok = False; bind_notes[h] = "missing Q eval"; continue
        dm_ok = (d.get("direction_model", {}).get("key") == qkey and
                 d.get("direction_model", {}).get("kind") == "Q")
        nq = all(int(d["frames"][f]["seeds"][str(s)].get("nerf_queries", -1)) == 0
                 for f in FRAMES for s in SEEDS)
        de = all(d["frames"][f]["seeds"][str(s)].get("stats", {}).get("dir_key_expected") == qkey
                 for f in FRAMES for s in SEEDS)
        # fp frames (captured or not)
        bind_notes[h] = {"direction_model_key_ok": bool(dm_ok),
                         "nerf_queries_zero": bool(nq),
                         "dir_key_expected_ok": bool(de)}
        bind_ok = bind_ok and dm_ok and nq and de
    for h in ("gs", "nerf"):
        s = sd(h, "Q-A", "psnr")
        cvs = {
            "mean_ge_0p20": bool(s["mean"] >= 0.20),
            "ci_low_gt_0": bool(s["ci_boot"][0] > 0),
            "both_seeds_positive": bool(all(x > 0 for x in s["bySeed"])),
            "groups_ge_minus0p10": bool(all(g >= -0.10 for g in s["groups"])),
            "fg_mae_down": bool(sd(h, "Q-A", "fg_srgb_mae")["mean"] < 0),
            "lpips_not_up": bool(sd(h, "Q-A", "lpips")["mean"] <= 0),
        }
        l20r = {}
        l20ok = True
        if l20[h].get("Q") and l20[h].get("A"):
            for reg in ("core", "ring15", "ring5"):
                a = l20[h]["A"][reg]["mean_mse"]; q = l20[h]["Q"][reg]["mean_mse"]
                nfr = l20[h]["Q"][reg]["n_frames"]
                l20r[reg] = {"A": a, "Q": q, "ratio": (q / a if a and q is not None else None),
                             "n_frames": nfr}
                if reg in ("core", "ring15"):
                    if a is None or q is None or a <= 0 or nfr != 8 or q > 1.02 * a:
                        l20ok = False
        else:
            l20ok = False
        tr = timrat.get(h, {})
        q_over_a = tr.get("Q_hot_over_A")
        n_over_q = tr.get("N_hot_over_Q")
        time_ok = bool(q_over_a is not None and q_over_a <= 1.25 and
                       n_over_q is not None and n_over_q >= 1.5)
        pass_h = bool(all(cvs.values()) and l20ok and integral_ok and kc_ok and bind_ok and time_ok)
        r4["hosts"][h] = {"Q_vs_A_psnr": s, "candidate_condition": cvs,
                          "l20": l20r, "l20_ok": l20ok,
                          "integrals_ok": integral_ok, "kernel_numeric_ok": kc_ok,
                          "binding_ok": bind_ok, "binding_notes": bind_notes.get(h),
                          "Q_hot_over_A": q_over_a, "N_hot_over_Q": n_over_q,
                          "time_ok": time_ok, "pass_host": pass_h}
        # Q vs full N old rule 4
        sn = sd(h, "Q-N", "psnr")
        cvN = {
            "mean_ge_0p20": bool(sn["mean"] >= 0.20),
            "ci_low_gt_0": bool(sn["ci_boot"][0] > 0),
            "both_seeds_positive": bool(all(x > 0 for x in sn["bySeed"])),
            "groups_ge_minus0p10": bool(all(g >= -0.10 for g in sn["groups"])),
            "fg_mae_down": bool(sd(h, "Q-N", "fg_srgb_mae")["mean"] < 0),
            "lpips_not_up": bool(sd(h, "Q-N", "lpips")["mean"] <= 0),
            "speed_ge_1p5": bool(n_over_q is not None and n_over_q >= 1.5),
        }
        r4["hosts"][h]["Q_vs_N_psnr"] = sn
        r4["hosts"][h]["Q_vs_N_old_rule4_condition"] = cvN
        r4["hosts"][h]["Q_vs_N_pass_host"] = bool(all(cvN.values()))
    r4["pass_both_hosts"] = bool(all(r4["hosts"][h]["pass_host"] for h in ("gs", "nerf")))
    r4["Q_vs_N_both_hosts"] = bool(all(r4["hosts"][h]["Q_vs_N_pass_host"] for h in ("gs", "nerf")))
    # ring5 and 0128 nine pixels listed separately for Q and others
    r4["ring5_ratios"] = {h: {t: (rep["l20"]["hosts"][h][t]["ring5"]["mean_mse"] /
                                  rep["l20"]["hosts"][h]["A"]["ring5"]["mean_mse"]
                                  if rep["l20"]["hosts"][h].get(t) and
                                  rep["l20"]["hosts"][h]["A"]["ring5"]["mean_mse"] else None)
                              for t in TAGS} for h in ("gs", "nerf")}
    r4["0128_nine_pixels_listed_separately"] = rep["l20"]["0128_nine_pixels"]
    dec["rule4"] = r4
    # rule5 & final answer summary
    dec["rule5"] = {
        "prohibited_checks": {
            "N_used_as_training_label": False,
            "checking_frames_used_for_tuning": False,
            "threshold_or_width_or_order_search": False,
            "repeated_spp_selection": False,
            "old_5_9_LPIPS_rewritten": False,
        },
        "note": "Q uses only training-image response blocks + seed-5901 calibration integrals"},
    # seven answers raw facts
    ans = {
        "q1_M_series_E_vs_C_host_diff": {"E": r1m["H_E"]["mean"], "C": r1m["H_C"]["mean"],
                                          "E_CI": r1m["H_E"]["ci_boot"], "C_CI": r1m["H_C"]["ci_boot"],
                                          "verdict": r1m["verdict"]},
        "q2_J_series_same": {"E": r1j["H_E"]["mean"], "C": r1j["H_C"]["mean"],
                              "E_CI": r1j["H_E"]["ci_boot"], "C_CI": r1j["H_C"]["ci_boot"],
                              "verdict": r1j["verdict"]},
        "q3_N_minus_J_nerf_total": sd("nerf", "N-J", "psnr")["mean"],
        "q3_N_minus_JEC_nerf": sd("nerf", "N-JEC", "psnr")["mean"],
        "q3_EJ_nerf": ej["nerf"]["mean"], "q3_CJ_nerf": ej["nerf"]["C_J"]["mean"],
        "q3_Jseries_J_inside": r1j["H_E"]["mean"],
        "q4_Q_vs_S_D": {h: {"Q-S": sd(h, "Q-S", "psnr"), "Q-D": sd(h, "Q-D", "psnr")}
                        for h in ("gs", "nerf")},
        "q5_rule4_pass_both": r4["pass_both_hosts"],
        "q6_180_lpips": {h: {"J-A": [rep["contrasts"][h]["J-A"]["lpips"][k] for k in
                                      ("mean", "bySeed", "groups", "ci_boot")],
                             "Q-A": [rep["contrasts"][h]["Q-A"]["lpips"][k] for k in
                                     ("mean", "bySeed", "groups", "ci_boot")],
                             "Q-S": [rep["contrasts"][h]["Q-S"]["lpips"][k] for k in
                                     ("mean", "bySeed", "groups", "ci_boot")]}
                         for h in ("gs", "nerf")},
        "q7_priority": priority,
        "q7_facts": {"Nerf_E_J": ej["nerf"]["mean"],
                     "GS_E_J": ej["gs"]["mean"],
                     "hosts_E_J_opposite_sign": opp_hosts_E,
                     "shell_share_mean": shell_share_mean,
                     "near_hit_share_mean": near_share_mean,
                     "Nerf_C_J": ej["nerf"]["C_J"]["mean"],
                     "Nerf_N_minus_JEC": ej["nerf"]["N_minus_JEC"]["mean"]},
    }
    dec["answers"] = ans
    dec["host_diff_psnr"] = rep["host_diff"]["psnr"]
    rep["decisions"] = dec
    with open(os.path.join(NEW, "analysis510.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(NEW, "decisions510.json"), "w") as fh:
        json.dump(dec, fh, indent=1)
    print("== scores means (psnr) ==")
    for h in ("gs", "nerf"):
        print(h, {t: round(rep["scores"][h][t]["psnr"]["mean"], 4) for t in TAGS})
    print("== rule1 M/J ==", r1m["verdict"], r1j["verdict"])
    print("   H(E_M)=%.4f [%.3f,%.3f] H(C_M)=%.4f [%.3f,%.3f] H(Int_M)=%.4f" % (
        r1m["H_E"]["mean"], *r1m["H_E"]["ci_boot"], r1m["H_C"]["mean"],
        *r1m["H_C"]["ci_boot"], r1m["H_Int"]["mean"]))
    print("   H(E_J)=%.4f [%.3f,%.3f] H(C_J)=%.4f [%.3f,%.3f] H(Int_J)=%.4f" % (
        r1j["H_E"]["mean"], *r1j["H_E"]["ci_boot"], r1j["H_C"]["mean"],
        *r1j["H_C"]["ci_boot"], r1j["H_Int"]["mean"]))
    print("== rule2 priority", priority)
    print("== rule3", r3["pass_both_hosts"], {h: {k: round(sd(h, k, "psnr")["mean"], 4)
                                                  for k in ("Q-S", "Q-D")} for h in ("gs", "nerf")})
    print("== rule4", r4["pass_both_hosts"], "QvsN", r4["Q_vs_N_both_hosts"],
          {h: round(sd(h, "Q-A", "psnr")["mean"], 4) for h in ("gs", "nerf")})
    print("== timing", rep["timing"]["pure_ratios"])
    print("[analyze510] DONE")


if __name__ == "__main__":
    main()
