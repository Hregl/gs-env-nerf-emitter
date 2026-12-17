"""§5.10 pure-GS Q fit: per-row 4-coefficient directional emission matched to
S group probe integrals per training rotation group and RGB channel.

Inputs are only §5.9 training-image response blocks (blocks59.npz) and seed-5901
calibration integrals. No NeRF-host output, N, or marginal tables are read.
Writes results/head_coverage_510/q_fit510.json and fit/q510_fit.npz (local).
"""
import json
import os
import sys
import time

from datetime import datetime, timezone

import numpy as np

ROOT = r"D:/projPaperNew"
sys.path.insert(0, ROOT + "/Head_5_9/Head_5_9")
sys.path.insert(0, ROOT + "/Head_5_10")
sys.path.insert(0, ROOT + "/experiments")
import fit59
import train59
from q510 import matched_q
import head_light59 as HL
import head_dir59 as D59

OUT = ROOT + "/results/head_coverage_510"
BASE = ROOT + "/results/head_direction_59"


def rel_err(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.maximum(np.abs(b), 1e-300)
    return (np.abs(a - b) / den).tolist()


def energy(q, C):
    return np.einsum("jk,jkc->c", np.asarray(q, np.float64), np.asarray(C, np.float64))


def group_q(q, groups, glist):
    out = []
    for g in glist:
        m = np.asarray(groups) == g
        out.append(q[m].mean(0))
    return np.stack(out, 0)


def summarize_coeff(C, e0, scale_extra=None):
    C = np.asarray(C, np.float64)
    cap = 2.0 * np.asarray(e0)  # [13,3] per-channel max bound (max over rows)
    capc = 2.0 * e0.max(0)
    rows = []
    for c in range(3):
        rows.append({
            "channel": c,
            "min": float(C[:, :, c].min()),
            "max": float(C[:, :, c].max()),
            "zero_le_1e_8": int((C[:, :, c] <= 1e-8).sum()),
            "at_cap_1e_6": int((np.abs(C[:, :, c] - capc[c]) <= 1e-6 * max(capc[c], 1e-12)).sum()),
            "mean": float(C[:, :, c].mean()),
        })
    return {"zeros_total": int((C <= 1e-8).sum()),
            "at_cap_total": int(np.isin(C, capc).sum()),
            "cap_per_channel": capc.tolist(),
            "per_channel": rows}


def main():
    t_start = time.time()
    os.makedirs(OUT + "/fit", exist_ok=True)
    blocks_file = BASE + "/blocks59.npz"
    e, q, z, m = train59.load(blocks_file)
    e = np.asarray(e, np.float64)
    frames = list(HL.CALIB)  # train59.load reorders to CALIB
    groups = np.repeat([0, 90, 180, 270], 8)
    assert len(frames) == 32

    lock = json.load(open(BASE + "/lights.lock.json"))
    models = {}
    for k in ("D", "S", "J"):
        zz = D59.load_coeff(BASE + f"/lights/{k}.npz")
        C = zz["C"]
        file_sha = D59.sha256_file(BASE + f"/lights/{k}.npz")
        assert file_sha == lock["lights"][k]["file_sha256"], (k, file_sha)
        assert np.allclose(C, np.asarray(lock["lights"][k]["C"], np.float64),
                           rtol=0, atol=1e-12), k
        models[k] = C
    A = fit59.base(e)

    # --- verify fit59 refit reproduces locked D/S/J ---
    full = np.ones(32, bool)
    M1 = train59.mk(z, m, full, 0)
    Qmean = q.mean(0)
    refit, diag_fit = fit59.fit(M1, e, Qmean)
    refit_check = {}
    for k in ("D", "S", "J"):
        diff = np.abs(refit[k] - models[k])
        refit_check[k] = {"max_abs_diff": float(diff.max()),
                          "rel_l2": float(np.linalg.norm(diff) /
                                          max(np.linalg.norm(models[k]), 1e-300))}
    refit_ok = all(v["max_abs_diff"] <= 1e-9 for v in refit_check.values())

    # --- calibration q verification ---
    z591 = np.load(BASE + "/calib/calib59_calib_gs_5901.npz")
    z592 = np.load(BASE + "/calib/calib59_calib_gs_5902.npz")
    f591 = [str(s) for s in z591["frames"].tolist()]
    order = [f591.index(s) for s in frames]
    qf591 = z591["q_frames"][order]
    qf592 = [str(s) for s in z592["frames"].tolist()]
    order2 = [qf592.index(s) for s in frames]
    q592 = z592["q_frames"][order2]
    blocks_q_match = bool(np.allclose(q, qf591, rtol=1e-12, atol=1e-15))
    if not blocks_q_match:
        raise SystemExit("blocks59 q != calib 5901 q_frames (reordered)")
    # global main q from calib JSON summary as check510 uses
    cal = json.load(open(BASE + "/calib59.json"))
    q_main_json = np.asarray(cal["main_calibration"]["json_summary"]["q_main"], np.float64)
    q_main = qf591.mean(0)
    q_main_json_err = float(np.abs(q_main_json - q_main).max())

    qgroups4 = group_q(q, groups, [0, 90, 180, 270])
    # --- full fit: seed 2001 response, locked S/J ---
    Q, stats = matched_q(M1, e, qgroups4, models["S"], models["J"])
    D59.check_coeff(Q)
    # main gates
    qg591 = group_q(qf591, groups, [0, 90, 180, 270])
    qg_global591 = qf591.mean(0)
    main_group_qs = []
    for gi, g in enumerate([0, 90, 180, 270]):
        eQ = energy(qg591[gi], Q)
        eS = energy(qg591[gi], models["S"])
        eA = energy(qg591[gi], A)
        main_group_qs.append({
            "group": g, "E_Q": eQ.tolist(), "E_S": eS.tolist(), "E_A": eA.tolist(),
            "Q_vs_S_rel_err": rel_err(eQ, eS),
            "Q_vs_A_rel_err": rel_err(eQ, eA)})
    main_group_max = max(max(v["Q_vs_S_rel_err"]) for v in main_group_qs)
    main_global_qa = rel_err(energy(qg_global591, Q), energy(qg_global591, A))
    main_global_qs = rel_err(energy(qg_global591, Q), energy(qg_global591, models["S"]))
    # independent seed 5902
    qg592 = group_q(q592, groups, [0, 90, 180, 270])
    ind_global_qa = rel_err(energy(q592.mean(0), Q), energy(q592.mean(0), A))
    ind_groups = []
    for gi, g in enumerate([0, 90, 180, 270]):
        eQ = energy(qg592[gi], Q)
        eS = energy(qg592[gi], models["S"])
        eA = energy(qg592[gi], A)
        ind_groups.append({"group": g, "Q_vs_A_rel_err": rel_err(eQ, eA),
                           "Q_vs_S_rel_err": rel_err(eQ, eS), "E_Q": eQ.tolist()})
    ind_group_max_qs = max(max(v["Q_vs_S_rel_err"]) for v in ind_groups)
    sparse = {
        "q_matrix_rel_l1_5901_vs_5902": float(np.abs(qf591 - q592).sum() /
                                             np.abs(qf591).sum()),
        "q_main_5901_sum": float(qf591.sum()),
        "q_main_5902_sum": float(q592.sum()),
        "q_group_mean_rel_l1_59902_vs_5901": [
            float(np.abs(qg592[i] - qg591[i]).sum() / np.abs(qg591[i]).sum())
            for i in range(4)],
        "note": "sparse q entries are noisy; energy integrals are the calibration target",
    }
    # internal 16-frame transfer
    internal = {}
    for host in ("gs", "nerf"):
        zz = np.load(BASE + f"/calib/calib59_check_{host}_5901.npz")
        qfc = zz["q_frames"]
        gr = zz["groups"]
        gs_ = sorted(set(gr.tolist()))
        rec = {"overall": {}, "groups": {}}
        qm = qfc.mean(0)
        for k, C in (("Q", Q), ("S", models["S"]), ("J", models["J"]), ("A", A)):
            rec["overall"][k] = {"E": energy(qm, C).tolist(),
                                 "ratio_to_A": (energy(qm, C) /
                                                np.maximum(energy(qm, A), 1e-300)).tolist()}
        rec["overall"]["Q_vs_S_rel_err"] = rel_err(energy(qm, Q), energy(qm, models["S"]))
        rec["overall"]["Q_vs_A_rel_err"] = rel_err(energy(qm, Q), energy(qm, A))
        flagged = []
        for g in gs_:
            mm = gr == g
            qgm = qfc[mm].mean(0)
            eQ = energy(qgm, Q)
            eS = energy(qgm, models["S"])
            eA = energy(qgm, A)
            errQS = rel_err(eQ, eS)
            errQA = rel_err(eQ, eA)
            rec["groups"][str(g)] = {
                "n_frames": int(mm.sum()),
                "Q_vs_S_rel_err": errQS, "Q_vs_A_rel_err": errQA,
                "E_Q": eQ.tolist(), "E_S": eS.tolist(), "E_A": eA.tolist(),
                "flag_gt_3pct": bool(np.any(np.abs(errQS) > 0.03)),
                "J_vs_S_rel_err": rel_err(energy(qgm, models["J"]), eS),
                "S_vs_A_rel_err": rel_err(eS, eA)}
            if rec["groups"][str(g)]["flag_gt_3pct"]:
                flagged.append(str(g))
        rec["flagged_groups_gt3pct"] = flagged
        internal[host] = rec

    # --- four folds: 24 training frames, refit S/J per fold ---
    folds = {}
    fold_models = {}
    for gi, g in enumerate([0, 90, 180, 270]):
        val = groups == g
        tr = ~val
        tr_groups = [gg for gg in [0, 90, 180, 270] if gg != g]
        M_tr = train59.mk(z, m, tr, 0)
        q_tr_mean = q[tr].mean(0)
        fit_m, fit_d = fit59.fit(M_tr, e, q_tr_mean)
        qg_tr = group_q(q, groups, tr_groups)
        Qf, stf = matched_q(M_tr, e, qg_tr, fit_m["S"], fit_m["J"])
        D59.check_coeff(Qf)
        # training constraint check
        tr_check = []
        for ti, gg in enumerate(tr_groups):
            eQ = energy(qg_tr[ti], Qf)
            eS = energy(qg_tr[ti], fit_m["S"])
            tr_check.append({"group": gg, "Q_vs_S_rel_err": rel_err(eQ, eS)})
        # validation diagnostics (held-out group, not used for fitting)
        val_q = q[val].mean(0)
        val_energies = {}
        for k, C in (("A", A), ("D", fit_m["D"]), ("S", fit_m["S"]),
                     ("J", fit_m["J"]), ("Q", Qf)):
            val_energies[k] = {
                "E": energy(val_q, C).tolist(),
                "ratio_to_A": (energy(val_q, C) / np.maximum(energy(val_q, A), 1e-300)).tolist()}
        val_scores = {}
        for kk in (0, 1):
            Mv = train59.mk(z, m, val, kk)
            val_scores[str([2001, 3001][kk])] = {
                name: float(fit59.loss(Mv, C, e))
                for name, C in (("A", A), ("D", fit_m["D"]), ("S", fit_m["S"]),
                                ("J", fit_m["J"]), ("Q", Qf))}
        folds[str(g)] = {
            "val_group": g, "train_groups": tr_groups,
            "train_frames": int(tr.sum()), "val_frames": int(val.sum()),
            "fit_diagnostics": fit_d,
            "matched_q_stats": stf,
            "train_constraint_check": tr_check,
            "train_constraint_max_rel": float(max(max(v["Q_vs_S_rel_err"])
                                                 for v in tr_check)),
            "val_energy": val_energies,
            "val_loss": val_scores,
            "coeff_summary_Q": summarize_coeff(Qf, e),
            "coeff_summary_S": summarize_coeff(fit_m["S"], e),
            "coeff_summary_J": summarize_coeff(fit_m["J"], e),
            "S_J_refit_rel_l2_vs_lock": {
                "S": float(np.linalg.norm(fit_m["S"] - models["S"]) /
                           np.linalg.norm(models["S"])),
                "J": float(np.linalg.norm(fit_m["J"] - models["J"]) /
                           np.linalg.norm(models["J"]))},
        }
        fold_models[f"Q_fold{g}"] = Qf
        fold_models[f"S_fold{g}"] = fit_m["S"]
        fold_models[f"J_fold{g}"] = fit_m["J"]
        print(f"[fit510] fold val {g} max Q/S train rel {folds[str(g)]['train_constraint_max_rel']:.2e} "
              f"val Q/S ratios {val_energies['Q']['ratio_to_A']} vs S {val_energies['S']['ratio_to_A']}",
              flush=True)

    # --- response seed 3001 stability refit (reported only) ---
    M2 = train59.mk(z, m, full, 1)
    fit2, diag2 = fit59.fit(M2, e, Qmean)
    Q3001, st2 = matched_q(M2, e, qgroups4, fit2["S"], fit2["J"])
    stability = {
        "note": "response seed 3001 full refit (incl. S/J refit); stability report only",
        "fit_diagnostics": diag2,
        "matched_q_stats": st2,
        "Q_rel_l2_vs_full": float(np.linalg.norm(Q3001 - Q) / max(np.linalg.norm(Q), 1e-300)),
        "S_rel_l2_vs_lock": float(np.linalg.norm(fit2["S"] - models["S"]) /
                                  max(np.linalg.norm(models["S"]), 1e-300)),
        "J_rel_l2_vs_lock": float(np.linalg.norm(fit2["J"] - models["J"]) /
                                  max(np.linalg.norm(models["J"]), 1e-300)),
        "coeff_summary_Q": summarize_coeff(Q3001, e),
    }

    gates = {
        "fit59_refit_matches_lock": bool(refit_ok),
        "blocks_q_matches_5901": blocks_q_match,
        "q_main_json_vs_npz_maxabs": q_main_json_err,
        "main_group_qs_max_rel_le_1e5": bool(main_group_max <= 1e-5),
        "main_group_qs_max_rel": float(main_group_max),
        "main_global_qa_le_1e5": bool(max(main_global_qa) <= 1e-5),
        "main_global_qa_rel": main_global_qa,
        "main_global_qs_max_rel": float(max(main_global_qs)),
        "independent_global_qa_le_1pct": bool(max(ind_global_qa) <= 0.01),
        "independent_global_qa_rel": ind_global_qa,
        "independent_group_qs_le_1pct": bool(ind_group_max_qs <= 0.01),
        "independent_group_qs_max_rel": float(ind_group_max_qs),
    }
    rep = {
        "round": "5.10", "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": "pure-GS Q coefficients matched to S group probe integrals",
        "inputs": {
            "blocks59_sha256": D59.sha256_file(blocks_file),
            "calib5901_sha256": D59.sha256_file(BASE + "/calib/calib59_calib_gs_5901.npz"),
            "calib5902_sha256": D59.sha256_file(BASE + "/calib/calib59_calib_gs_5902.npz"),
            "check_gs_sha256": D59.sha256_file(BASE + "/calib/calib59_check_gs_5901.npz"),
            "check_nerf_sha256": D59.sha256_file(BASE + "/calib/calib59_check_nerf_5901.npz"),
            "J_file_sha256": lock["lights"]["J"]["file_sha256"],
            "S_file_sha256": lock["lights"]["S"]["file_sha256"],
            "D_file_sha256": lock["lights"]["D"]["file_sha256"],
            "J_coeff_key": lock["lights"]["J"]["coeff_key"],
            "S_coeff_key": lock["lights"]["S"]["coeff_key"],
            "D_coeff_key": lock["lights"]["D"]["coeff_key"],
            "no_nerf_host_or_N_used": True,
        },
        "fit59_refit_check": refit_check,
        "full": {
            "frames": 32, "response_seed": 2001,
            "qgroups_shape": list(qgroups4.shape),
            "matched_q_stats": stats,
            "fit_diagnostics": diag_fit,
            "coeff_summary_Q": summarize_coeff(Q, e),
            "coeff_summary_S": summarize_coeff(models["S"], e),
            "coeff_summary_J": summarize_coeff(models["J"], e),
            "energies_global_5901": {k: energy(qg_global591, C).tolist()
                                     for k, C in (("A", A), ("S", models["S"]),
                                                  ("J", models["J"]), ("Q", Q))},
        },
        "main_constraints": {"groups": main_group_qs, "global_q_vs_a": main_global_qa,
                             "global_q_vs_s": main_global_qs},
        "independent_5902": {"global_q_vs_a": ind_global_qa, "groups": ind_groups},
        "sparse_q_matrix": sparse,
        "internal_transfer_16": internal,
        "folds": folds,
        "stability_seed3001": stability,
        "gates": gates,
        "elapsed_s": time.time() - t_start,
    }
    with open(OUT + "/q_fit510.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    np.savez(OUT + "/fit/q510_fit.npz", Q=Q, A=A, S=models["S"], J=models["J"],
             D=models["D"], **fold_models)
    with open(OUT + "/fit/q510_coeff_lock_candidate.json", "w") as fh:
        json.dump({"C": Q.tolist(), "shape": list(Q.shape),
                   "coeff_summary": summarize_coeff(Q, e)}, fh, indent=1)
    print("[fit510] gates", json.dumps(gates, indent=1))
    print("[fit510] internal flags",
          {h: internal[h]["flagged_groups_gt3pct"] for h in internal})
    print("[fit510] elapsed %.1fs" % (time.time() - t_start))


if __name__ == "__main__":
    main()
