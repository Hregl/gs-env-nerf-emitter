"""§5.11 report writer: report511.txt from analysis511/decisions511."""
import json
import os

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_partition_511"


def fmt_stat(s):
    return (f"mean={s['mean']:+.4f} CI=[{s['ci'][0]:+.4f},{s['ci'][1]:+.4f}] "
            f"seeds={[round(x, 4) for x in s['seeds']]} "
            f"groups={[round(x, 4) for x in s['groups']]}")


def main():
    an = json.load(open(NEW + "/analysis511.json", encoding="utf-8"))
    dec = json.load(open(NEW + "/decisions511.json", encoding="utf-8"))
    sc = json.load(open(NEW + "/scores511.json", encoding="utf-8"))
    L = []
    L.append("§5.11 Head near-lamp blockage vs remaining object-path host difference")
    L.append("Formal frames: 16 internal frames x 2 seeds x 2 hosts, 256 spp; "
             "shared bootstrap 10000 seed 511 (intervals describe these 16 frames only).")
    L.append("")
    L.append("1. Host contrast 3.145 dB path decomposition (PSNR dB, H = nerf - gs):")
    for k in ("E", "B", "R", "C", "IntBR", "BminusR"):
        L.append(f"  H({k}): {fmt_stat(dec['rule1']['H'][k])}")
    L.append(f"  statistical leader={dec['rule1']['statistical_leader']} "
             f"conditional warnings={dec['rule1']['conditional_warnings']}")
    L.append(f"  R_other totals={dec['rule1']['R_other_total']} "
             f"B totals={dec['rule1']['B_total']} "
             f"R_shell totals={dec['rule1']['R_shell_total']} "
             f"shell_attribution_allowed={dec['rule1']['shell_attribution_allowed']}")
    L.append("")
    L.append("2. Path transport statistics by host (formal path_stats rows):")
    for h in ("gs", "nerf"):
        p = an["paths"][h]["paths"]
        for name in ("B", "R", "C"):
            r = p[name]
            L.append(f"  {h} {name}: n={int(r['n']['stats']['mean'])} "
                     f"absY={fmt_stat(r['absY']['stats'])} "
                     f"signedY={fmt_stat(r['signedY']['stats'])} "
                     f"Y_absrgb={fmt_stat(r['Y_absrgb']['stats'])}")
        sh = an["paths"][h]["shares"]
        for k in ("B_over_E_abs", "R_over_E_abs", "C_over_EU_abs",
                  "C_blocked_over_C_abs", "old_mix_near_over_outside_abs",
                  "B_Yabsrgb_over_absY"):
            L.append(f"  {h} share {k}: {fmt_stat(sh[k]['stats'])}")
        L.append(f"  {h} partition totals={an['paths'][h]['partition_total_JR']}")
        L.append(f"  {h} detail totals={an['paths'][h]['detail_total_JR']}")
    L.append("")
    L.append("3. L20 core/ring ratios and region errors:")
    for h in ("gs", "nerf"):
        for tag in ("A", "J", "JClear", "JB", "JR", "JE", "JC", "JBC", "JRC", "JEC"):
            l = an["region_l20"]["hosts"][h]["l20"].get(tag)
            if l:
                L.append(f"  {h} {tag} L20 core={l['core']['mean_mse']:.6g} "
                         f"(n={l['core']['n_frames']}) "
                         f"ring15={l['ring15']['mean_mse']:.6g} "
                         f"ring5={l['ring5']['mean_mse']:.6g}")
    L.append("")
    L.append("4. Linear SSE decomposition (mean per pixel; C0=J,JB,JR,JE; C1=JC,JBC,JRC,JEC):")
    for h in ("gs", "nerf"):
        for sn in ("C0_J", "C1_JC"):
            for rk in ("fg", "fg_eroded2", "fg_inner2", "mixed_fg", "mixed_bg",
                       "pure_obj_fg", "pure_obj_all"):
                rec = an["sse"]["hosts"].get(h, {}).get(sn, {}).get(rk)
                if rec:
                    m = rec["mean_per_pixel"]
                    L.append(f"  {h} {sn} {rk}: linear_B={m.get('linear_B', 0):.6g} "
                             f"square_B={m.get('square_B', 0):.6g} "
                             f"linear_R={m.get('linear_R', 0):.6g} "
                             f"square_R={m.get('square_R', 0):.6g} "
                             f"cross={m.get('cross', 0):.6g} "
                             f"correction={m.get('correction', 0):.6g} "
                             f"rel_resid_max={rec['relative_to_effect_max']:.3e} "
                             f"alg_err_max={rec['algebra_error_max']:.3e}")
    L.append("")
    L.append("5. JClear vs J and candidate vs A:")
    L.append(f"  JClear validation pass={an['jclear_validation']['pass']} "
             f"keep_true_bitwise={an['jclear_validation']['keep_true_bitwise']} "
             f"keep_false_rel_l1={an['jclear_validation']['keep_false_output_rel_l1']:.3e}")
    L.append(f"  JClear calibration checks={an['jclear_calib']['checks']} "
             f"all_ok={an['jclear_calib'].get('all_ok')}")
    for h in ("gs", "nerf"):
        r2 = dec["rule2"][h]
        r4 = dec["rule4"][h]
        L.append(f"  {h} JClear-J PSNR {fmt_stat(r2['JClear-J']['psnr'])}")
        L.append(f"  {h} JClear-J MAE {r2['JClear-J']['fg_srgb_mae']['mean']:+.6f} "
                 f"LPIPS {r2['JClear-J']['lpips']['mean']:+.6f} pass={r2['pass']}")
        L.append(f"  {h} JClear-A PSNR {fmt_stat(r4['JClear-A']['psnr'])}")
        L.append(f"  {h} JClear-A MAE {r4['JClear-A']['fg_srgb_mae']['mean']:+.6f} "
                 f"LPIPS {r4['JClear-A']['lpips']['mean']:+.6f} pass={r4['pass']} "
                 f"l20={r4['l20_ratio_vs_A']} timing={r4.get('timing', {})}")
    L.append(f"  JClear-J pass both hosts={dec['rule2']['pass_both_hosts']} "
             f"candidate pass both hosts={dec['rule4']['pass_both_hosts']}")
    L.append("")
    L.append("6. Camera JC-J:")
    for h in ("gs", "nerf"):
        r3 = dec["rule3"][h]
        L.append(f"  {h} JC-J PSNR {fmt_stat(r3['JC-J'])} "
                 f"MAE {r3['fg_srgb_mae']['mean']:+.6f} "
                 f"LPIPS {r3['lpips']['mean']:+.6f} B={r3['B']['mean']:+.4f} "
                 f"R={r3['R']['mean']:+.4f}")
    L.append(f"  camera_robust_both={dec['rule3']['camera_robust_both']} "
             f"object_common_gain={dec['rule3']['object_common_gain']}")
    L.append("")
    L.append("7. Next route: " + str(dec["rule5"]["next_route"]))
    txt = "\n".join(L) + "\n"
    with open(NEW + "/report511.txt", "w", encoding="utf-8") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
