"""§5.10 report tables from analysis510.json + decisions510.json."""
import json
import os
import sys

NEW = r"D:/projPaperNew/results/head_coverage_510"
TAGS = ["A", "O", "N", "D", "S", "J", "M", "ME", "MC", "JE", "JC", "JEC", "Q"]
METRICS = ["psnr", "fg_srgb_psnr", "fg_srgb_psnr_raw", "fg_srgb_mae", "ssim", "lpips"]
PAIRS = ["J-S", "J-D", "O-J", "M-O", "N-M", "N-O", "N-J", "O-A", "J-A", "M-A",
         "ME-M", "MC-M", "N-ME", "N-MC", "JE-J", "JC-J", "JEC-J", "N-JEC",
         "Q-A", "Q-S", "Q-D", "Q-J", "Q-N", "Q-O", "D-A", "S-A", "N-A"]
FACTORS = ["mE0", "mE1", "mC0", "mC1", "mE", "mC", "mInt", "jE", "jC", "jInt",
           "inCam", "outside", "net", "insideLast", "netJ", "dE", "dC"]


def main():
    an = json.load(open(os.path.join(NEW, "analysis510.json")))
    dec = json.load(open(os.path.join(NEW, "decisions510.json")))
    out = []

    def P(*a):
        line = " ".join(str(x) for x in a)
        out.append(line)
        print(line)

    P("## absolute official scores (16 frames, 2 seeds mean)")
    for h in ("gs", "nerf"):
        for t in TAGS:
            m = an["scores"][h][t]
            P(f"{h:4s} {t:3s}", " ".join(
                f"{k}={m[k]['mean']:.4f}" for k in ("psnr", "fg_srgb_psnr",
                                                   "fg_srgb_psnr_raw")))
            P(f"          fg_mae={m['fg_srgb_mae']['mean']:.5f} "
              f"ssim={m['ssim']['mean']:.4f} lpips={m['lpips']['mean']:.5f}")
    P("## paired contrasts per host (PSNR main; CI bootstrap; seeds; groups; wins)")
    for h in ("gs", "nerf"):
        P(f"### host {h}")
        for k in PAIRS:
            if k not in an["contrasts"][h]:
                continue
            v = an["contrasts"][h][k]
            p = v["psnr"]
            P(f"{h} {k:7s} psnr={p['mean']:+.4f} ci=[{p['ci_boot'][0]:+.4f},"
              f"{p['ci_boot'][1]:+.4f}] exact={p.get('ci_exact')} "
              f"seeds=[{p['bySeed'][0]:+.4f},{p['bySeed'][1]:+.4f}] "
              f"groups=[{','.join(f'{x:+.3f}' for x in p['groups'])}] pos={p['positive']}/16 "
              f"dmae={v['fg_srgb_mae']['mean']:+.5f} "
              f"dlpips={v['lpips']['mean']:+.6f} "
              f"dfgpsnr={v['fg_srgb_psnr']['mean']:+.4f}")
        for k in ("J-A", "Q-A"):
            if k in an["contrasts"][h]:
                l = an["contrasts"][h][k]["lpips"]
                P(f"{h} LPIPS {k}: mean={l['mean']:+.6f} ci={l['ci_boot']} "
                  f"seeds={l['bySeed']} groups={l['groups']}")
    P("## decomposition factors (per host and host difference H=nerf-gs)")
    for h in ("gs", "nerf"):
        P(f"host {h} factors:", {k: round(an["factors"][h]["psnr"][k]["mean"], 4)
                                 for k in FACTORS})
    for k in FACTORS:
        v = an["host_diff"]["psnr"][k]
        P(f"H {k:9s} = {v['mean']:+.4f} ci=[{v['ci_boot'][0]:+.4f},"
          f"{v['ci_boot'][1]:+.4f}] exact={v.get('ci_exact')} "
          f"seeds={[round(x,4) for x in v['bySeed']]} "
          f"groups={[round(x,3) for x in v['groups']]} pos={v['positive']}/16")
    P("## host diff other metrics means")
    for m in ("fg_srgb_mae", "fg_srgb_psnr", "lpips", "ssim"):
        P(m, {k: round(an["host_diff"][m][k]["mean"], 6) for k in
              ("mE", "mC", "mEmC", "mInt", "jE", "jC", "jEmC", "jInt",
               "insideLast", "net", "netJ", "outside", "inCam", "dE", "dC")})
    P("## L20 ratios to A (core/ring15/ring5)")
    for h in ("gs", "nerf"):
        for t in TAGS:
            l = an["l20"]["hosts"][h].get(t)
            a = an["l20"]["hosts"][h]["A"]
            if not l:
                continue
            rr = {}
            for reg in ("core", "ring15", "ring5"):
                x = l[reg]["mean_mse"]; y = a[reg]["mean_mse"]
                rr[reg] = round(x / y, 4) if (x is not None and y) else None
            P(f"{h} {t:3s} {rr}")
    P("## 0128 nine anomalous pixels (rows 116-121, cols 297-302 in ring15)")
    nine = an["l20"]["0128_nine_pixels"]
    for h in ("gs", "nerf"):
        P(h, {t: (nine[h][t]["mask_pixels_in_box"],
                  round(nine[h][t]["nine_share_of_ring15_error"] or 0, 4))
              for t in ("A", "S", "J", "D", "Q")})
        P(h, "A pixels", [(p["row"], p["col"], round(p["obs_lum"], 2),
                           round(p["pred_lum"], 2)) for p in nine[h]["A"]["listed_pixels"]])
    P("## probe checks")
    for h in ("gs", "nerf"):
        pr = an["probe"]["hosts"].get(h)
        if not pr:
            continue
        P(h, "checks", json.dumps(pr["checks"], indent=None)[:1500])
        P(h, "subclasses", {k: {"n": v["n"],
                                "T_x_NminusA_Y_abs": round(v["T_x_NminusA_Y_abs"], 3),
                                "T_x_NminusA_Y_signed": round(v["T_x_NminusA_Y_signed"], 3),
                                "T_x_NminusJ_Y_abs": round(v["T_x_NminusJ_Y_abs"], 3),
                                "T_x_NminusJ_Y_signed": round(v["T_x_NminusJ_Y_signed"], 3),
                                "near_valid_hit": v["near_valid_hit"],
                                "shell_hit": v["shell_hit"],
                                "keep_false_near_rows": v["keep_false_near_rows"],
                                "fallback_rows": v["fallback_rows"],
                                "A_vs_J_rel_l1_max": max(v["A_vs_J_rel_l1"]) if v["A_vs_J_rel_l1"] else None,
                                "img_A_sse_delta": round(v["img_A_sse_delta"], 4)}
                            for k, v in pr["aggregate_subclasses"].items()})
        fpc = pr["formal_vs_probe_batch0"]
        n_all = sum(1 for v in fpc.values() if v.get("all_fields_equal"))
        miss = [k for k, v in fpc.items() if v.get("formal_fp_captured") is False]
        fbad = [k for k, v in fpc.items()
                if v.get("formal_fp_captured", True) and not v.get("all_fields_equal")]
        P(h, "formal_vs_probe_batch0", f"{n_all}/{len(fpc)} equal, "
          f"formal_fp_not_captured={miss}, bad={fbad[:5]}")
    P("reject", an.get("reject"))
    P("kernel checks", {h: (an["kernel_checks"][h]["all_numeric_pass"]
                            if an["kernel_checks"].get(h) else None) for h in ("gs", "nerf")})
    P("q fit gates", an["q_fit_gates"])
    P("## timing")
    P("formal", json.dumps(an["timing"]["formal"], indent=1)[:8000])
    P("pure ratios", an["timing"]["pure_ratios"])
    P("load/warmup", an["timing"]["load_s_sum"], an["timing"]["warmup_s_sum"])
    P("reuse timing", json.dumps(an["timing"]["reuse_timing"], indent=1)[:4000])
    P("## decisions")
    P("rule1 M", dec["rule1"]["M_series"]["verdict"],
      "E=%.4f [%.4f,%.4f]" % (dec["rule1"]["M_series"]["H_E"]["mean"],
                              *dec["rule1"]["M_series"]["H_E"]["ci_boot"]),
      "C=%.4f [%.4f,%.4f]" % (dec["rule1"]["M_series"]["H_C"]["mean"],
                              *dec["rule1"]["M_series"]["H_C"]["ci_boot"]),
      "Int=%.4f" % dec["rule1"]["M_series"]["H_Int"]["mean"])
    P("rule1 J", dec["rule1"]["J_series"]["verdict"],
      "E=%.4f [%.4f,%.4f]" % (dec["rule1"]["J_series"]["H_E"]["mean"],
                              *dec["rule1"]["J_series"]["H_E"]["ci_boot"]),
      "C=%.4f [%.4f,%.4f]" % (dec["rule1"]["J_series"]["H_C"]["mean"],
                              *dec["rule1"]["J_series"]["H_C"]["ci_boot"]),
      "Int=%.4f" % dec["rule1"]["J_series"]["H_Int"]["mean"])
    P("rule2", dec["rule2"]["decomposition_supported_priority"],
      "shell_share", dec["rule2"]["shell_share_probe"])
    P("rule3", "pass_both", dec["rule3"]["pass_both_hosts"],
      {h: {p: round(dec["rule3"]["hosts"][h][p]["summary"]["mean"], 4)
           for p in ("Q-S", "Q-D")} for h in ("gs", "nerf")})
    P("rule4", "pass_both", dec["rule4"]["pass_both_hosts"],
      "QvsN_both", dec["rule4"]["Q_vs_N_both_hosts"])
    for h in ("gs", "nerf"):
        r = dec["rule4"]["hosts"][h]
        P(" ", h, "Q-A", round(r["Q_vs_A_psnr"]["mean"], 4),
          "cond", r["candidate_condition"], "l20_ok", r["l20_ok"],
          "time_ok", r["time_ok"], "pass", r["pass_host"],
          "Q_vs_N", round(r["Q_vs_N_psnr"]["mean"], 4),
          "QvsN_pass", r["Q_vs_N_pass_host"])
    P("answers", json.dumps(dec["answers"], indent=1))
    with open(os.path.join(NEW, "report510.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print("[report510] wrote report510.txt")


if __name__ == "__main__":
    main()
