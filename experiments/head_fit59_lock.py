"""§5.9 calibration checks, energy constraints, and D/S/J coefficient locking.

Run after train59.py; writes results/head_direction_59/calib59.json and the
three locked light files in results/head_direction_59/lights/ plus
lights.lock.json. This script never reads any Z/L score.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
import head_light59 as HL
import head_dir59 as D59
import fit59


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=HL.OUT)
    ap.add_argument("--blocks", default=os.path.join(HL.OUT, "blocks59.npz"))
    ap.add_argument("--fit-json", default=os.path.join(HL.OUT, "fit", "fit59.json"))
    ap.add_argument("--coeff", default=os.path.join(HL.OUT, "fit", "coeff59.npz"))
    args = ap.parse_args()
    outdir = args.outdir
    calibdir = os.path.join(outdir, "calib")
    za = np.load(os.path.join(calibdir, "calib59_calib_gs_5901.npz"))
    zb = np.load(os.path.join(calibdir, "calib59_calib_gs_5902.npz"))
    zcg = np.load(os.path.join(calibdir, "calib59_check_gs_5901.npz"))
    zcn = np.load(os.path.join(calibdir, "calib59_check_nerf_5901.npz"))
    ja = json.load(open(os.path.join(calibdir, "calib59_calib_gs_5901.json")))
    jb = json.load(open(os.path.join(calibdir, "calib59_calib_gs_5902.json")))
    blocks = np.load(args.blocks, allow_pickle=False)
    frames = [str(s) for s in blocks["frames"].tolist()]
    q_blk = blocks["q"]
    Q = za["q_frames"].mean(0)
    Qb = zb["q_frames"].mean(0)
    if not np.allclose(q_blk, za["q_frames"], rtol=1e-12, atol=1e-15):
        # allow reordering by frame name
        qa_map = {str(s): za["q_frames"][i] for i, s in enumerate(za["frames"])}
        qa_ord = np.stack([qa_map[s] for s in frames], 0)
        assert np.allclose(q_blk, qa_ord, rtol=1e-12, atol=1e-15), "blocks q mismatch"
    e0 = np.asarray(blocks["e0"], np.float64)
    base = fit59.base(e0)
    cz = np.load(args.coeff, allow_pickle=False)
    models = {k: np.asarray(cz[k], np.float64) for k in ("A", "D", "S", "J")}
    assert np.allclose(models["A"], base)
    for k in ("D", "S", "J"):
        D59.check_coeff(models[k])
    fj = json.load(open(args.fit_json))
    # energy helpers
    def energy(q, C):
        return np.einsum("jk,jkc->c", q, C)
    rep = {
        "round": "5.9",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frames_fit": len(frames),
        "main_calibration": {
            "seed": 5901, "q_sum": float(Q.sum()),
            "q_frames": za["q_frames"].shape,
            "json_summary": ja["mean"],
            "group_means_q_sum": {g: float(np.asarray(v["q_main"]).sum())
                                  for g, v in ja["group_means"].items()},
        },
        "independent_calibration": {
            "seed": 5902, "q_sum": float(Qb.sum()),
            "q_matrix_rel_l1": float(np.abs(Q - Qb).sum() / np.abs(Q).sum()),
            "q_frame_rel_l1_mean": float(np.mean(
                np.abs(za["q_frames"] - zb["q_frames"]).sum((1, 2)) /
                np.maximum(np.abs(za["q_frames"]).sum((1, 2)), 1e-300))),
            "energy_A_main": energy(Q, base).tolist(),
            "energy_A_independent": energy(Qb, base).tolist(),
            "energy_A_rel_diff": (np.abs(energy(Q, base) - energy(Qb, base)) /
                                  np.maximum(np.abs(energy(Qb, base)), 1e-300)).tolist(),
            "note": "energy integral is the calibration target; matrix q entries are sparse, so raw q matrix noise is higher",
        },
        "constraints_main": {},
        "constraints_independent": {},
        "internal_transfer": {},
        "fit_summary": {
            "full_diagnostics": fj.get("full", {}).get("diagnostics"),
            "independent_refit_rel_L2": fj.get("full", {}).get("independent_refit_rel_L2"),
            "full_energy": fj.get("full", {}).get("energy"),
            "folds": {g: v.get("scores") for g, v in fj.get("folds", {}).items()},
        },
    }
    # main and independent energy constraints
    QA = energy(Q, base)
    QAb = energy(Qb, base)
    for k in ("D", "S", "J"):
        em = energy(Q, models[k])
        eb = energy(Qb, models[k])
        rep["constraints_main"][k] = {
            "E": em.tolist(),
            "E_A": QA.tolist(),
            "rel_err": (np.abs(em - QA) / np.maximum(np.abs(QA), 1e-300)).tolist(),
            "max_rel_err": float(np.max(np.abs(em - QA) / np.maximum(np.abs(QA), 1e-300))),
            "pass_le_1e5": bool(np.all(np.abs(em - QA) /
                                       np.maximum(np.abs(QA), 1e-300) <= 1e-5)),
        }
        rep["constraints_independent"][k] = {
            "E": eb.tolist(), "E_A_independent": QAb.tolist(),
            "rel_err": (np.abs(eb - QAb) / np.maximum(np.abs(QAb), 1e-300)).tolist(),
            "max_rel_err": float(np.max(np.abs(eb - QAb) /
                                        np.maximum(np.abs(QAb), 1e-300))),
            "pass_le_1pct": bool(np.all(np.abs(eb - QAb) /
                                        np.maximum(np.abs(QAb), 1e-300) <= 0.01)),
        }
    # internal transfer per host/group/channel
    for name, z in (("gs", zcg), ("nerf", zcn)):
        qf = z["q_frames"]
        groups = z["groups"]
        stem_names = [str(s) for s in z["frames"].tolist()]
        rec = {"overall": {}, "groups": {}, "per_frame": {}}
        qm = qf.mean(0)
        for k in ("D", "S", "J"):
            # energy of fitted light vs A on internal population, group by group
            rec["overall"][k] = {
                "energy_ratio_to_A": (energy(qm, models[k]) / np.maximum(energy(qm, base), 1e-300)).tolist(),
                "rel_err_vs_A": (np.abs(energy(qm, models[k]) - energy(qm, base)) /
                                 np.maximum(np.abs(energy(qm, base)), 1e-300)).tolist()}
        rec["overall"]["A_energy_internal_over_fit"] = (
            energy(qm, base) / np.maximum(QA, 1e-300)).tolist()
        rec["overall"]["q_mean_rel_l1_vs_fit"] = float(
            np.abs(qm - Q).sum() / max(np.abs(Q).sum(), 1e-300))
        for g in sorted(set(groups.tolist())):
            m = groups == g
            qg = qf[m].mean(0)
            gr = {
                "n_frames": int(m.sum()),
                "q_rel_l1_vs_fit": float(np.abs(qg - Q).sum() / max(np.abs(Q).sum(), 1e-300)),
                "A_energy_ratio_vs_fit": (energy(qg, base) / np.maximum(QA, 1e-300)).tolist(),
                "A_energy_rel_err_vs_fit": (np.abs(energy(qg, base) - QA) /
                                            np.maximum(np.abs(QA), 1e-300)).tolist(),
            }
            for k in ("D", "S", "J"):
                gr[k] = {
                    "energy_ratio_to_A": (energy(qg, models[k]) /
                                          np.maximum(energy(qg, base), 1e-300)).tolist(),
                    "rel_err_vs_A": (np.abs(energy(qg, models[k]) - energy(qg, base)) /
                                     np.maximum(np.abs(energy(qg, base)), 1e-300)).tolist()}
            rec["groups"][str(g)] = gr
        for i, s in enumerate(stem_names):
            q1 = qf[i]
            rec["per_frame"][s] = {
                "q_rel_l1_vs_fit": float(np.abs(q1 - Q).sum() / max(np.abs(Q).sum(), 1e-300)),
                "A_energy_ratio_vs_fit": (energy(q1, base) / np.maximum(QA, 1e-300)).tolist()}
        # group drift flags >3%
        flags = {}
        for g, gr in rec["groups"].items():
            flags[g] = bool(np.any(np.abs(gr["A_energy_rel_err_vs_fit"]) > 0.03))
        rec["group_drift_gt3pct_flags"] = flags
        rep["internal_transfer"][name] = rec
    # response matrix spectra / condition numbers from blocks59
    blk = blocks["blocks"]  # [2,32,3,3,53,53]
    spectra = {}
    for si, seed in enumerate(blocks["seeds"].tolist()):
        # foreground quadratic only
        M = blk[si, :, 0].mean(0)  # [3,53,53]
        sp = {}
        for c in range(3):
            H = 0.5 * (M[c, :52, :52] + M[c, :52, :52].T)
            eig = np.linalg.eigvalsh(H)
            eig = np.sort(np.maximum(eig, 0.0))[::-1]
            sv = np.sqrt(eig)
            cond = float(sv[0] / max(sv[sv > sv[0] * 1e-12].min(), 1e-300))
            sp[str(c)] = {"singular": sv.tolist(),
                          "cond_gt1e12": cond,
                          "n_sv_gt1pct": int((sv > sv[0] * 0.01).sum()),
                          "n_sv_gt1e4": int((sv > sv[0] * 1e-4).sum())}
        spectra[str(seed)] = sp
    rep["response_spectra"] = spectra
    # check nested objectives and fold ordering
    rep["ordering_checks"] = {}
    fd = fj.get("full", {}).get("diagnostics")
    if fd:
        obj = [d.get("objectives") for d in fd]
        rep["ordering_checks"]["full_objectives_A_D_S_J"] = obj
        rep["ordering_checks"]["nested_ok"] = all(
            (o is not None and o[3] <= o[2] + 1e-5 and o[2] <= o[1] + 1e-5)
            for o in obj)
        rep["ordering_checks"]["rank1"] = [
            {"success": d.get("rank1_success"), "objectives": d.get("rank1_objectives"),
             "J_singular": d.get("J_singular")} for d in fd]
    # write locked coefficient files
    el = D59.ellipse_from_A(HL.LIGHT)
    lockdir = os.path.join(outdir, "lights")
    os.makedirs(lockdir, exist_ok=True)
    lock = {"round": "5.9", "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "light_A_sha256": HL.LIGHT_SHA,
            "blocks_sha256": sha256(args.blocks),
            "fit_json_sha256": sha256(args.fit_json),
            "coeff_npz_sha256": sha256(args.coeff),
            "calib_q_5901_sha256": sha256(os.path.join(calibdir, "calib59_calib_gs_5901.npz")),
            "lights": {}}
    for kind in ("D", "S", "J"):
        C = models[kind]
        path = os.path.join(lockdir, kind + ".npz")
        sha = D59.write_coeff(path, C, kind, el=el,
                              extra={"source": np.array("fit59 direct training images"),
                                     "seed_fit": np.array(2001),
                                     "seed_check": np.array(3001)})
        d = D59.load_coeff(path)
        key = hashlib.sha256(np.ascontiguousarray(d["C"]).tobytes() +
                             np.ascontiguousarray(d["f1"]).tobytes() +
                             np.ascontiguousarray(d["f2"]).tobytes() +
                             str(float(d["width"])).encode()).hexdigest()
        lock["lights"][kind] = {
            "path": path, "file_sha256": sha, "coeff_key": key,
            "C_sha256": hashlib.sha256(np.ascontiguousarray(C).tobytes()).hexdigest(),
            "C_shape": list(C.shape), "C_min": float(C.min()),
            "C_max": float(C.max()), "C_mean": C.mean((0, 1)).tolist(),
            "row_max": C.max((0, 1)).tolist(),
            "C": C.tolist()}
    lockpath = os.path.join(outdir, "lights.lock.json")
    with open(lockpath, "w") as fh:
        json.dump(lock, fh, indent=1)
    rep["locks"] = lock
    with open(os.path.join(outdir, "calib59.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print("[lock59] main energy max rel err:",
          {k: rep["constraints_main"][k]["max_rel_err"] for k in ("D", "S", "J")})
    print("[lock59] independent energy max rel err:",
          {k: rep["constraints_independent"][k]["max_rel_err"] for k in ("D", "S", "J")})
    print("[lock59] locks", {k: v["coeff_key"][:16] for k, v in lock["lights"].items()},
          lockpath)
    print("[lock59] DONE")


if __name__ == "__main__":
    main()
