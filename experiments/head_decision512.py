"""SS5.12 pre-registered decisions written separately from score512 metrics."""
import argparse, json, os, sys

ROOT = r"D:/projPaperNew"
OUT = ROOT + "/results/head_shared_512"


def rd(p):
    return json.load(open(p, encoding="utf-8"))


def q_gate(v):
    p = v["psnr"]
    return bool(p["mean"] >= 0.20 and p["ci"][0] > 0 and min(p["seeds"]) > 0
                and min(p["groups"]) >= -0.10 and v["fg_srgb_mae"]["mean"] < 0
                and v["lpips"]["mean"] <= 0)


def mean_ok(v, thr):
    return bool(v["psnr"]["mean"] >= thr and min(v["psnr"]["seeds"]) > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT + "/decisions512.json")
    args = ap.parse_args()
    an = rd(OUT + "/analysis512.json")
    scores = rd(OUT + "/scores512.json")
    S = scores["summary"]
    hosts = ["gs", "nerf"]
    dec = {"round": "5.12", "rules": {}, "verification": {}}

    # ---------------- Rule 1 reachability ----------------
    r1 = {"per_host": {}}
    for h in hosts:
        sh = S[h]
        ct_j = sh["CT-J"]["psnr"]
        jc_cz = sh["JC-CZ"]["psnr"]
        cz_j = sh["CZ-J"]["psnr"]
        jc_ct = sh["JC-CT"]["psnr"]
        pred_ident = {
            "CT-J_equals_JC-CZ": float(abs(ct_j["mean"] - jc_cz["mean"])),
            "CZ-J_equals_JC-CT": float(abs(cz_j["mean"] - jc_ct["mean"])),
        }
        r1["per_host"][h] = {
            "CT_minus_J": ct_j, "JC_minus_CZ": jc_cz,
            "CZ_minus_J": cz_j, "JC_minus_CT": jc_ct,
            "CT_class_pass": bool(mean_ok(sh["CT-J"], 0.20) and mean_ok(sh["JC-CZ"], 0.20)),
            "CZ_class_candidate_pass": bool(mean_ok(sh["CZ-J"], 0.20) and mean_ok(sh["JC-CT"], 0.20)),
            "algebraic_identity_abs_diff": pred_ident,
            "reach_int_psnr": sh["reach_int"]["psnr"],
            "reach_CT_psnr": sh["reach_CT"]["psnr"],
            "reach_CZ_psnr": sh["reach_CZ"]["psnr"],
        }
    r1["common_CT_signal_visible"] = bool(all(r1["per_host"][h]["CT_class_pass"] for h in hosts))
    r1["CZ_class_pass_both"] = bool(all(r1["per_host"][h]["CZ_class_candidate_pass"] for h in hosts))
    r1["pass"] = bool(r1["common_CT_signal_visible"])
    r1["note"] = ("Rule1 primary criterion is both hosts CT-J and JC-CZ mean >= +0.20 dB with both seed means positive. "
                  "CZ class (CZ-J, JC-CT) reported separately.")
    dec["rules"]["rule1_reachability"] = r1

    # ---------------- Rule 2 main candidate ----------------
    r2 = {"per_host": {}, "candidate": "SU"}
    for h in hosts:
        sh = S[h]
        g = {
            "SU_vs_J_qgate": q_gate(sh["SU-J"]),
            "SU_vs_A_qgate": q_gate(sh["SU-A"]),
            "SU_minus_SL_beyond_level": bool(
                sh["SU-SL"]["psnr"]["mean"] >= 0.10 and sh["SU-SL"]["psnr"]["ci"][0] > 0),
            "SU_vs_SB_psnr": sh["SU-SB"]["psnr"],
            "SU_vs_SF_psnr": sh["SU-SF"]["psnr"],
            "joint_psnr_advantage_host": bool(all(
                sh[k]["psnr"]["mean"] > 0 and sh[k]["psnr"]["ci"][0] > 0
                for k in ("SU-SB", "SU-SF"))),
            "SU_vs_N_psnr": sh["SU-N"]["psnr"],
            "SU_vs_N_qgate": q_gate(sh["SU-N"]),
        }
        g["main_gate_host"] = bool(
            g["SU_vs_J_qgate"] and g["SU_vs_A_qgate"] and g["SU_minus_SL_beyond_level"])
        r2["per_host"][h] = g
    r2["main_candidate_pass"] = bool(all(r2["per_host"][h]["main_gate_host"] for h in hosts))
    r2["joint_supervision_claim_pass"] = bool(all(
        all(S[h][k]["psnr"]["mean"] > 0 and S[h][k]["psnr"]["ci"][0] > 0
            for k in ("SU-SB", "SU-SF")) for h in hosts))
    r2["complete_replacement_SU_vs_N_quality_gate"] = bool(all(
        q_gate(S[h]["SU-N"]) for h in hosts))
    r2["note"] = ("Rule2 main candidate SU must pass official PSNR/CI/seeds/groups/MAE/LPIPS gates vs J and A "
                  "on both hosts, plus SU-SL mean >= +0.10 dB with CI low > 0. "
                  "Joint supervision (SU>SB and SU>SF) claimed only if both hosts mean>0 and CI low>0.")
    dec["rules"]["rule2_main_candidate"] = r2

    # ---------------- Rule 3 protection ----------------
    r3 = {"per_host": {}}
    for h in hosts:
        prot = an["regions"]["hosts"][h]["protection_summary"]
        l20 = an["l20_ratios_SU_over_A"][h]
        r3["per_host"][h] = {
            "pure_obj_raw_srgb_mse_ratio_SU_over_J": prot["pure_obj_raw_srgb_mse"]["ratio_SU_over_J"],
            "pure_obj_den_srgb_mse_ratio_SU_over_J": prot["pure_obj_den_srgb_mse"]["ratio_SU_over_J"],
            "background_raw_srgb_mae_ratio_SU_over_J": prot["bg_raw_srgb_mae"]["ratio_SU_over_J"],
            "L20_core_SU_over_A": l20["core"]["SU_over_A"],
            "L20_ring15_SU_over_A": l20["ring15"]["SU_over_A"],
            "L20_core_f0128_A_SU": [l20["core"]["f0128_A"], l20["core"]["f0128_SU"]],
            "L20_ring15_f0128_A_SU": [l20["ring15"]["f0128_A"], l20["ring15"]["f0128_SU"]],
            "protect_gates": {
                "raw_mse_le_1p01": bool(prot["pure_obj_raw_srgb_mse"]["ratio_SU_over_J"] is not None and
                                        prot["pure_obj_raw_srgb_mse"]["ratio_SU_over_J"] <= 1.01),
                "den_mse_le_1p01": bool(prot["pure_obj_den_srgb_mse"]["ratio_SU_over_J"] is not None and
                                        prot["pure_obj_den_srgb_mse"]["ratio_SU_over_J"] <= 1.01),
                "bg_raw_mae_not_up": bool(prot["bg_raw_srgb_mae"]["ratio_SU_over_J"] is not None and
                                          prot["bg_raw_srgb_mae"]["ratio_SU_over_J"] <= 1.0),
                "l20_core_le_1p02": bool(l20["core"]["SU_over_A"] is not None and
                                         l20["core"]["SU_over_A"] <= 1.02),
                "l20_ring15_le_1p02": bool(l20["ring15"]["SU_over_A"] is not None and
                                           l20["ring15"]["SU_over_A"] <= 1.02),
            },
            "pure_obj_raw_srgb_mse_actual_decrease": bool(
                prot["pure_obj_raw_srgb_mse"]["ratio_SU_over_J"] is not None and
                prot["pure_obj_raw_srgb_mse"]["ratio_SU_over_J"] < 1.0),
            "UO_minus_J_psnr": S[h]["UO-J"]["psnr"],
            "SU_minus_UC_psnr": S[h]["SU-UC"]["psnr"],
        }
    near = an.get("near_integral", {})
    near_ok = bool(near.get("checks", {}).get("main_rel_le_1e5") and
                   near.get("checks", {}).get("independent_rel_le_1pct"))
    timing = an.get("timing", {})
    t_gates = timing.get("gates", {})
    timing_ok = bool(t_gates.get("SU_hot_le_1p25") and t_gates.get("N_over_SU_ge_1p5"))
    r3["near_integral_ok"] = near_ok
    r3["near_integral_checks"] = near.get("checks")
    r3["timing_ok"] = timing_ok
    r3["timing_source"] = timing.get("primary_source")
    r3["timing_gates"] = t_gates
    raw_dec_both = bool(all(r3["per_host"][h]["pure_obj_raw_srgb_mse_actual_decrease"]
                            for h in hosts))
    uo_suuc_pos_both = bool(all(
        r3["per_host"][h]["UO_minus_J_psnr"]["mean"] > 0 and
        r3["per_host"][h]["SU_minus_UC_psnr"]["mean"] > 0 for h in hosts))
    r3["pure_obj_raw_mse_decreased_both_hosts"] = raw_dec_both
    r3["UO-J_and_SU-UC_both_positive_both_hosts"] = uo_suuc_pos_both
    r3["illumination_improvement_claim_allowed"] = bool(raw_dec_both or uo_suuc_pos_both)
    r3["protection_pass"] = bool(
        all(all(v["protect_gates"].values()) for v in r3["per_host"].values())
        and near_ok and timing_ok)
    r3["claim_wording_restriction"] = (
        "If illumination_improvement_claim_allowed is false, claim only mixed-pixel/background quality gain, not illumination improvement.")
    dec["rules"]["rule3_protection"] = r3

    # ---------------- correctness verification (pre-rule4 gate) ----------------
    def closure_numeric_ok():
        c = rd(OUT + "/closure512.json")
        ok = True
        exceptions = []
        for rk, r in c.get("records", {}).items():
            ch = r.get("checks", {})
            if not (ch.get("uv_equal_all") and ch.get("zero_perturbation_ok") and
                    ch.get("switch_back_J_ok") and ch.get("path_all_ok") and
                    ch.get("zero_delta_max") == 0.0):
                ok = False
            for vn, vv in (ch.get("variants") or {}).items():
                if not vv.get("pass_diff_non_tiny"):
                    ok = False
                for mk, mv in (r.get("variants", {}).get(vn, {}).get("masks", {}) or {}).items():
                    if "image" not in mv:
                        if int(mv.get("n_pixels", 0)) == 0:
                            continue
                        ok = False
                        continue
                    im = mv.get("image", {})
                    rel = im.get("rel_l1")
                    relb = im.get("rel_to_base_l1")
                    if im.get("small_denom"):
                        good = (relb is not None and relb <= 1e-4)
                    else:
                        good = (rel is not None and rel <= 1e-4)
                    if not good and relb is not None and relb <= 1e-4:
                        exceptions.append({"record": rk, "variant": vn, "mask": mk,
                                           "rel_l1": rel, "rel_to_base_l1": relb,
                                           "denom_l1": im.get("denom_l1")})
                        good = True
                    if not good:
                        ok = False
        return bool(ok), exceptions
    c_num_ok, c_exceptions = closure_numeric_ok()
    pairc = an.get("pair_closure", {})
    ver = {
        "audit": an.get("audit"),
        "closure_response_literal_all_pass":
            rd(OUT + "/closure512.json").get("checks", {}).get("all_pass"),
        "closure_response_numeric_ok_with_reported_exceptions": c_num_ok,
        "closure_response_exceptions": c_exceptions,
        "pair_closure": pairc,
        "reuse": an.get("reuse"),
        "reject_all": an.get("reject", {}).get("all_ok"),
        "validation": an.get("validation", {}).get("checks"),
        "fastcheck": {h: (an.get("validation", {}).get("hosts", {}).get(h, {})
                          .get("fastcheck", {}).get("all_ok")) for h in hosts},
        "maskcheck": (an.get("maskcheck", {}) or {}).get("all_ok"),
        "formal_diag_checks": an.get("formal_diag", {}).get("checks"),
        "lights_lock_all_ok": an.get("fit", {}).get("lock_checks", {}).get("all_ok"),
        "scores_metrics_only": scores.get("metrics_only"),
    }
    ver_ok = bool(
        int((an.get("audit") or {}).get("n_records", 0)) == 768 and
        c_num_ok and
        bool(pairc.get("all_ok")) and
        bool(an.get("reuse", {}).get("all_ok")) and
        bool(an.get("reject", {}).get("all_ok")) and
        bool(an.get("validation", {}).get("checks", {}).get("gs")) and
        bool(an.get("validation", {}).get("checks", {}).get("nerf")) and
        bool(ver["fastcheck"]["gs"]) and bool(ver["fastcheck"]["nerf"]) and
        bool(ver["maskcheck"]) and
        bool(ver["lights_lock_all_ok"]) and
        all(bool(v) for v in (an.get("formal_diag", {}).get("checks") or {}).values()))
    ver["correctness_ok"] = ver_ok

    # ---------------- Rule 4 next stage ----------------
    su_j_means = [S[h]["SU-J"]["psnr"]["mean"] for h in hosts]
    su_a_means = [S[h]["SU-A"]["psnr"]["mean"] for h in hosts]
    opposite_hosts = bool((su_j_means[0] * su_j_means[1] < 0) or
                          (su_a_means[0] * su_a_means[1] < 0))
    r4 = {
        "correctness_ok": bool(ver_ok),
        "all_main_protection_speed_pass": bool(
            r2["main_candidate_pass"] and r3["protection_pass"] and timing_ok and ver_ok),
        "opposite_host_signs": opposite_hosts,
        "complete_replacement_SU_vs_N_quality_gate_both_hosts":
            r2["complete_replacement_SU_vs_N_quality_gate"],
        "complete_replacement_same_protocol_timing_N_over_SU":
            {h: timing.get("sections", {}).get(timing.get("primary_source", "clean4"), {})
                .get("ratios", {}).get(h, {}).get("N_over_SU_hot_mean") for h in hosts},
    }
    if r4["all_main_protection_speed_pass"]:
        r4["recommended_next"] = (
            "Validate SU training compatibility and J direction VJP in the next round; no retraining this round.")
        r4["branch"] = "all_pass_validate_training_compat_and_direction_VJP"
    elif r4["complete_replacement_SU_vs_N_quality_gate_both_hosts"]:
        r4["recommended_next"] = (
            "Complete replacement candidate SU vs N passes quality gate on both hosts: requires new paired "
            "training and independent test with same-protocol timing before adoption.")
        r4["branch"] = "complete_replacement_requires_new_training_test"
    elif opposite_hosts:
        r4["recommended_next"] = "Host-adaptation diagnostics first (opposite host signs)."
        r4["branch"] = "host_adaptation_diagnostics"
    elif r1.get("CZ_class_pass_both") and not r1.get("common_CT_signal_visible"):
        r4["recommended_next"] = (
            "Priority: shared representation covering zero-response (CZ) paths without breaking object side.")
        r4["branch"] = "cz_benefit_cover_zero_response_paths"
    elif r1.get("common_CT_signal_visible") and not r2["main_candidate_pass"]:
        r4["recommended_next"] = (
            "CT paths are reachable but SU failed main gates: report unobserved columns, luminance bounds, "
            "fit residual and foreground/background gradient conflict before new shared targets.")
        r4["branch"] = "ct_reachable_su_failed_diagnose_bounds_conflict"
    else:
        r4["recommended_next"] = (
            "No shared shell candidate passed; diagnose rule2/protection failures and keep J as baseline.")
        r4["branch"] = "no_pass_diagnose_keep_J"
    dec["rules"]["rule4_next_stage"] = r4

    # verification capture
    dec["verification"] = ver
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(dec, fh, ensure_ascii=False, indent=1)
    print("[decision512] written", args.out)
    print("[decision512] rule1", r1["pass"], "rule2", r2["main_candidate_pass"],
          "rule3", r3["protection_pass"], "rule4", r4["branch"])


if __name__ == "__main__":
    main()
