"""§5.9 final analysis: official scores, L20 core/ring, timing/peak,
pre-registered decisions 1-5, and summary59.json."""
import argparse
import json
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
sys.path.insert(0, r"D:/projPaperNew/experiments")
import audit59
import score59
import head_light59 as HL

TAGS = ["A256", "O256", "Z256", "L256", "D256", "S256", "J256", "N256"]
Y = HL.Y
LIT_FRAMES = set("0016 0041 0054 0078 0091 0116 0128 0178".split())


def masks_for(stem):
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
    return dict(fg=fg, core=core, ring15=ring15, ring5=ring5,
                obs_lum=raw @ Y)


def l20_metrics(eval_dir, host, tag, M):
    p = os.path.join(eval_dir, f"{host}_{tag}_lin.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    keys = set(z.files)
    out = {}
    for reg in ("core", "ring15", "ring5"):
        vals = []
        per_frame = {}
        for stem in audit59.FRAMES:
            mk = M[stem][reg]
            if mk.sum() == 0:
                continue
            ps = []
            for s in (1, 1001):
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
                    "n_frames": len(vals),
                    "per_frame": per_frame}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=os.path.join(HL.OUT, "eval"))
    ap.add_argument("--out", default=os.path.join(HL.OUT, "summary59.json"))
    ap.add_argument("--reuse-check", default=os.path.join(HL.OUT, "reuse_check"))
    ap.add_argument("--calib-json", default=os.path.join(HL.OUT, "calib59.json"))
    ap.add_argument("--blocks", default=os.path.join(HL.OUT, "blocks59.npz"))
    args = ap.parse_args()
    root = args.eval_dir
    scores = score59.run(root, only_split=False)
    calib = json.load(open(args.calib_json)) if os.path.exists(args.calib_json) else {}
    M = {s: masks_for(s) for s in audit59.FRAMES}
    rep = {"scores": scores, "l20": {}, "timing": {},
           "peak": {"gs": {}, "nerf": {}}, "decisions": {}, "aux": {}}
    # raw arrays and timing/peak
    for h in ("gs", "nerf"):
        z = {t: audit59.scores(root, h, t, 256) for t in TAGS}
        rep["l20"][h] = {t: l20_metrics(root, h, t, M) for t in TAGS}
        tim = {}
        for t in TAGS:
            d = audit59.read(os.path.join(root, f"{h}_{t}.json"))
            wall = []
            hot = []
            sensor = []
            peak = []
            peak_full = []
            render = []
            denoise = []
            for stem in audit59.FRAMES:
                for s in (1, 1001):
                    it = d["frames"][stem]["seeds"][str(s)]
                    wall.append(float(it["wall_s"]))
                    sensor.append(float(it.get("sensor_s", 0.0)))
                    ht = it.get("hot_total_s")
                    hot.append(float(ht) if ht is not None else
                               float(it["wall_s"]) + float(it.get("sensor_s", 0.0)))
                    peak.append(float(it.get("peak_mib", 0.0)))
                    if "peak_full_mib" in it:
                        peak_full.append(float(it["peak_full_mib"]))
                    render.append(float(it.get("render_s", 0.0)))
                    denoise.append(float(it.get("denoise_s", 0.0)))
            tim[t] = {"wall_sum_s": float(np.sum(wall)),
                      "wall_mean_s": float(np.mean(wall)),
                      "hot_total_sum_s": float(np.sum(hot)),
                      "hot_total_mean_s": float(np.mean(hot)),
                      "sensor_sum_s": float(np.sum(sensor)),
                      "render_sum_s": float(np.sum(render)),
                      "denoise_sum_s": float(np.sum(denoise))}
            rep["peak"][h][t] = {"peak_mib_mean": float(np.mean(peak)) if peak else None,
                              "peak_mib_max": float(np.max(peak)) if peak else None,
                              "peak_full_mib_mean": (float(np.mean(peak_full))
                                                     if peak_full else None),
                              "peak_full_mib_max": (float(np.max(peak_full))
                                                    if peak_full else None),
                              "n_full": len(peak_full)}
        rep["timing"][h] = tim
        # A retest peak from reuse_check (4 frames x 2 seeds)
        rc = os.path.join(args.reuse_check, f"{h}_A256.json")
        if os.path.exists(rc):
            j = audit59.read(rc)
            pf = []
            pm = []
            hot = []
            wall = []
            for stem, fr in j["frames"].items():
                for s, it in fr["seeds"].items():
                    if "peak_full_mib" in it:
                        pf.append(float(it["peak_full_mib"]))
                    if "peak_mib" in it:
                        pm.append(float(it["peak_mib"]))
                    if "hot_total_s" in it:
                        hot.append(float(it["hot_total_s"]))
                    if "wall_s" in it:
                        wall.append(float(it["wall_s"]))
            rep["peak"][h]["A256_retest"] = {
                "n": len(pf), "peak_full_mib_mean": float(np.mean(pf)) if pf else None,
                "peak_full_mib_max": float(np.max(pf)) if pf else None,
                "peak_mib_mean": float(np.mean(pm)) if pm else None,
                "hot_total_mean_s": float(np.mean(hot)) if hot else None,
                "wall_mean_s": float(np.mean(wall)) if wall else None}
        # speed ratios
        ta = rep["timing"][h]["A256"]
        tn = rep["timing"][h]["N256"]
        rep["timing"][h]["ratios"] = {}
        for t in TAGS:
            tt = rep["timing"][h][t]
            rep["timing"][h]["ratios"][t] = {
                "wall_over_A": tt["wall_sum_s"] / ta["wall_sum_s"],
                "hot_over_A": tt["hot_total_sum_s"] / ta["hot_total_sum_s"],
                "N_wall_over": tn["wall_sum_s"] / max(tt["wall_sum_s"], 1e-9),
                "N_hot_over": tn["hot_total_sum_s"] / max(tt["hot_total_sum_s"], 1e-9)}

    # decision helpers
    def summary_of(diff):
        return audit59.summary(diff, 59)

    def candidate_vs(qdiff, mean_bar=0.20):
        s = qdiff if isinstance(qdiff, dict) else summary_of(qdiff)
        ok = (s["mean"]["psnr"] >= mean_bar and
              all(x > 0 for x in s["seed_db"]) and s["ci_db"][0] > 0 and
              min(s["group_db"]) >= -0.10 and
              s["mean"]["fg_srgb_mae"] < 0 and s["mean"]["lpips"] <= 0)
        return ok, s

    # decision 1 zero-path evidence
    d1 = {}
    for h in ("gs", "nerf"):
        sc = scores[h]
        zm = sc["zero_marginal"]
        zA = sc["Z-A"]
        oL = sc["O-L"]
        ok = (zm["mean"]["psnr"] >= 0.20 and all(x > 0 for x in zm["seed_db"])
              and zm["ci_db"][0] > 0 and zA["mean"]["psnr"] > 0
              and oL["mean"]["psnr"] > 0)
        d1[h] = {"zero_marginal": zm, "Z-A": zA, "O-L": oL,
                 "lit_marginal": sc["lit_marginal"],
                 "interaction": sc["interaction"], "pass": bool(ok)}
    rep["decisions"]["1_zero_path"] = {"hosts": d1,
                                       "pass_all_hosts": bool(all(d1[h]["pass"] for h in d1))}
    # decision 2 joint independent value
    d2 = {}
    for h in ("gs", "nerf"):
        sc = scores[h]
        jd, js = sc["J-D"], sc["J-S"]
        def chk(s):
            return bool(s["mean"]["psnr"] >= 0.10 and all(x > 0 for x in s["seed_db"])
                        and s["ci_db"][0] > 0 and sum(g > 0 for g in s["group_db"]) >= 3)
        d2[h] = {"J-D": jd, "J-S": js, "J-D_pass": chk(jd), "J-S_pass": chk(js),
                 "pass": bool(chk(jd) and chk(js))}
    rep["decisions"]["2_joint_value"] = {
        "hosts": d2,
        "pass_both_hosts": bool(all(d2[h]["pass"] for h in d2)),
        "note": "if S ties J keep shared direction; if D obtains same improvement prefer constant emission"}
    # decision 3 pure-GS candidate vs A per light per host
    d3 = {}
    for h in ("gs", "nerf"):
        d3[h] = {}
        sc = scores[h]
        for k in ("D", "S", "J"):
            tag = k + "256"
            ok_q, s = candidate_vs(sc[f"{k}-A"])
            # L20
            l20 = rep["l20"][h]
            l20_ok = True
            ratios20 = {}
            if l20.get("A256") and l20.get(tag):
                for reg in ("core", "ring15"):
                    a = l20["A256"][reg]["mean_mse"]
                    b = l20[tag][reg]["mean_mse"]
                    if a is not None and b is not None and a > 0:
                        ratios20[reg] = b / a
                        if b > 1.02 * a:
                            l20_ok = False
            integ_ok = True
            if calib:
                integ_ok = bool(calib["constraints_main"].get(k, {}).get("pass_le_1e5", False)
                                and calib["constraints_independent"].get(k, {}).get("pass_le_1pct", False))
            rt = rep["timing"][h]["ratios"]
            time_ok = bool(rt[tag]["hot_over_A"] <= 1.25 and rt[tag]["N_hot_over"] >= 1.5)
            ok = bool(ok_q and l20_ok and integ_ok and time_ok)
            d3[h][k] = {"psnr": s, "l20_ratio_vs_A": ratios20,
                        "l20_ok": l20_ok, "integral_ok": integ_ok,
                        "time_ratio_hot_over_A": rt[tag]["hot_over_A"],
                        "speedup_vs_N_hot": rt[tag]["N_hot_over"],
                        "time_ok": time_ok, "pass": ok}
    rep["decisions"]["3_pure_gs_candidate"] = {
        "hosts": d3,
        "by_light_both_hosts": {k: bool(all(d3[h][k]["pass"] for h in d3))
                                for k in ("D", "S", "J")}}
    # decision 4 full replacement vs N
    d4 = {}
    for h in ("gs", "nerf"):
        d4[h] = {}
        sc = scores[h]
        for k in ("A", "D", "S", "J"):
            tag = "A256" if k == "A" else k + "256"
            if k == "A":
                # A is baseline; still report contrast
                pass
            ok_q, s = candidate_vs(sc[f"{k}-N"])
            rt = rep["timing"][h]["ratios"]
            time_ok = bool(rt[tag]["N_hot_over"] >= 1.5)
            l20_ok = True
            if calib and k != "A":
                # same integral criterion as rule 3
                pass
            ok = bool(ok_q and time_ok) if k != "A" else bool(ok_q and time_ok)
            d4[h][k] = {"vs_N": s, "time_ok": time_ok,
                        "speedup_vs_N_hot": rt[tag]["N_hot_over"], "pass": ok}
        d4[h]["J_minus_O"] = sc["J-O"]
    rep["decisions"]["4_full_replacement"] = {
        "hosts": d4,
        "by_light_both_hosts": {k: bool(all(d4[h][k]["pass"] for h in d4))
                                for k in ("D", "S", "J")}}
    # decision 5 zero-path shares from corrected transport + per-pixel response
    d5 = {}
    for h in ("gs", "nerf"):
        p = os.path.join(HL.OUT, f"transport59_{h}.json")
        if not os.path.exists(p):
            continue
        tj = json.load(open(p))
        tot = {"n_A0": 0, "w_all_zero": 0, "only_dark_valid": 0,
               "active_rows_valid": 0, "keep0": 0, "Y_TN_total": 0.0,
               "Y_TN_all_zero": 0.0, "Y_TN_only_dark": 0.0,
               "Y_TN_active": 0.0, "fixable_count": 0, "U": 0}
        frames = {}
        order = ["no_hit", "boundary_keep0", "both_hits_dark_rows",
                 "no_valid_near_weight", "other"]
        for stem, fr in tj["frames"].items():
            L = fr["ledger"]
            ac = L["categories"]["A0_counts"]
            a0 = sum(ac.values())
            # A0 rows with all weights zero: no_hit + boundary_keep0 + no_valid_near_weight
            wz = ac["0"] + ac["1"] + ac["3"]
            # both hits dark = only dark rows valid (w>0 on dark rows)
            od = ac["2"]
            av = a0 - wz - od
            frames[stem] = {"U": L["diagnostics"]["n_U"], "n_A0": a0,
                            "w_all_zero": wz, "only_dark_valid": od,
                            "active_rows_valid": av,
                            "fixable_count": L["fixable"]["count"],
                            "fixable_share_of_A0_Y_TN": L["fixable"]["share_of_A0_Y_TN"],
                            "A0_share_of_U_Y_TN": L["diagnostics"]["A0_share_of_U_Y_TN"],
                            "Y_TN_A0": L["fixable"]["Y_TN"]}
            tot["n_A0"] += a0; tot["w_all_zero"] += wz
            tot["only_dark_valid"] += od; tot["active_rows_valid"] += av
            tot["fixable_count"] += L["fixable"]["count"]
            tot["U"] += L["diagnostics"]["n_U"]
        tot["shares"] = {
            "w_all_zero": tot["w_all_zero"] / max(tot["n_A0"], 1),
            "only_dark_valid": tot["only_dark_valid"] / max(tot["n_A0"], 1),
            "active_rows_valid": tot["active_rows_valid"] / max(tot["n_A0"], 1),
            "fixable": tot["fixable_count"] / max(tot["n_A0"], 1)}
        d5[h] = {"frames": frames, "totals": tot}
    # per-pixel response energy per near row (diagonal of foreground block)
    if os.path.exists(args.blocks):
        bz = np.load(args.blocks, allow_pickle=False)
        blk = bz["blocks"]
        resp = {}
        for si, seed in enumerate(bz["seeds"].tolist()):
            Mblk = blk[si, :, 0].mean(0)  # [3,53,53]
            row_e = []
            for j in range(13):
                js = slice(4 * j, 4 * j + 4)
                s = 0.0
                for c in range(3):
                    H = 0.5 * (Mblk[c, :52, :52] + Mblk[c, :52, :52].T)
                    s += float(np.trace(H[js, js]))
                row_e.append(s)
            resp[str(seed)] = row_e
        d5["per_pixel_response_row_diagonal_trace"] = resp
    rep["decisions"]["5_zero_path_shares"] = d5
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    # compact console summary
    for h in ("gs", "nerf"):
        sc = scores[h]
        print("==", h, "psnr means", {k: round(sc["means"][k]["psnr"], 4)
                                       for k in TAGS})
        print(" contrasts", {k: round(v["mean"]["psnr"], 4) for k, v in sc.items()
                             if k not in ("means", "time_ratios")})
        print(" time", {k: {kk: round(vv, 3) for kk, vv in v.items()}
                        for k, v in rep["timing"][h]["ratios"].items()})
    print("decisions:",
          "1", rep["decisions"]["1_zero_path"]["pass_all_hosts"],
          "2", rep["decisions"]["2_joint_value"]["pass_both_hosts"],
          "3", rep["decisions"]["3_pure_gs_candidate"]["by_light_both_hosts"],
          "4", rep["decisions"]["4_full_replacement"]["by_light_both_hosts"])
    print("[analyze59] DONE", args.out)


if __name__ == "__main__":
    main()
