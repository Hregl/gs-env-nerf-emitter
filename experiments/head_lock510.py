"""§5.10 coefficient lock for pure-GS Q (written BEFORE any new formal scoring).

Writes results/head_coverage_510/lights/Q.npz via head_dir59.write_coeff and
results/head_coverage_510/lights510.lock.json with full coefficients, file and
coefficient keys, inputs, fold/full summaries, S/J hashes and script hashes.
"""
import hashlib
import json
import os
import sys

from datetime import datetime, timezone

import numpy as np

ROOT = r"D:/projPaperNew"
sys.path.insert(0, ROOT + "/experiments")
sys.path.insert(0, ROOT + "/Head_5_9/Head_5_9")
sys.path.insert(0, ROOT + "/Head_5_10")
import head_light59 as HL
import head_dir59 as D59

OUT = ROOT + "/results/head_coverage_510"
BASE = ROOT + "/results/head_direction_59"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    lockpath = os.path.join(OUT, "lights510.lock.json")
    if os.path.exists(lockpath):
        raise SystemExit("lights510.lock.json already exists; refusing to overwrite lock")
    fit = json.load(open(os.path.join(OUT, "q_fit510.json")))
    z = np.load(os.path.join(OUT, "fit", "q510_fit.npz"), allow_pickle=False)
    Q = np.asarray(z["Q"], np.float64)
    D59.check_coeff(Q)
    # verify match with JSON lock candidate full table
    cand = json.load(open(os.path.join(OUT, "fit", "q510_coeff_lock_candidate.json")))
    if not np.allclose(Q, np.asarray(cand["C"], np.float64), rtol=0, atol=1e-12):
        raise SystemExit("Q npz vs lock candidate mismatch")
    el = D59.ellipse_from_A(HL.LIGHT)
    qpath = os.path.join(OUT, "lights", "Q.npz")
    os.makedirs(os.path.dirname(qpath), exist_ok=True)
    if os.path.exists(qpath):
        # re-lock after deployment-script hash refresh: keep the exact existing
        # Q.npz bytes (zip timestamps would otherwise change the file SHA) and
        # verify its contents still equal the locked candidate.
        d0 = D59.load_coeff(qpath)
        if not (np.array_equal(d0["C"], Q) and
                np.allclose(d0["f1"], el["f1"], rtol=0, atol=1e-15) and
                np.allclose(d0["f2"], el["f2"], rtol=0, atol=1e-15) and
                d0["width"] == float(HL.WIDTH) and d0["kind"] == "Q"):
            raise SystemExit("existing Q.npz does not match locked candidate")
        fsha = sha256(qpath)
    else:
        fsha = D59.write_coeff(qpath, Q, "Q", el=el, extra={
            "source": np.array("§5.10 matched to fixed S group probe integrals; training-image response blocks only"),
            "seed_fit": np.array(2001), "seed_stability": np.array(3001)})
    d = D59.load_coeff(qpath)
    key = hashlib.sha256(np.ascontiguousarray(d["C"]).tobytes() +
                         np.ascontiguousarray(d["f1"]).tobytes() +
                         np.ascontiguousarray(d["f2"]).tobytes() +
                         str(float(d["width"])).encode()).hexdigest()
    lock59 = json.load(open(BASE + "/lights.lock.json"))
    scripts = [
        "Head_5_10/RUN_5_10.md", "Head_5_10/q510.py", "Head_5_10/check510.cjs",
        "Head_5_9/Head_5_9/fit59.py", "Head_5_9/Head_5_9/train59.py",
        "Head_5_9/Head_5_9/audit59.py",
        "experiments/head_plan510.py", "experiments/head_fit510.py",
        "experiments/head_lock510.py", "experiments/head_mix510.py",
        "experiments/head_render510.py", "experiments/head_light59.py",
        "experiments/head_dir59.py", "experiments/cross57_lib.py",
    ]
    sh = {}
    for rel in scripts:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            sh[rel] = sha256(p)
    lock = {
        "round": "5.10",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim": "written before any new §5.10 formal scoring",
        "light_A_sha256": HL.LIGHT_SHA,
        "inputs": fit["inputs"],
        "q_fit_json_sha256": sha256(os.path.join(OUT, "q_fit510.json")),
        "fit_npz_sha256": sha256(os.path.join(OUT, "fit", "q510_fit.npz")),
        "lock_candidate_sha256": sha256(os.path.join(OUT, "fit", "q510_coeff_lock_candidate.json")),
        "S": {"file_sha256": lock59["lights"]["S"]["file_sha256"],
              "coeff_key": lock59["lights"]["S"]["coeff_key"],
              "C_sha256": lock59["lights"]["S"]["C_sha256"]},
        "J": {"file_sha256": lock59["lights"]["J"]["file_sha256"],
              "coeff_key": lock59["lights"]["J"]["coeff_key"],
              "C_sha256": lock59["lights"]["J"]["C_sha256"]},
        "scripts_sha256": sh,
        "full_summary": {
            "frames": fit["full"]["frames"], "response_seed": fit["full"]["response_seed"],
            "matched_q_stats": fit["full"]["matched_q_stats"],
            "fit_diagnostics": fit["full"]["fit_diagnostics"],
            "coeff_summary_Q": fit["full"]["coeff_summary_Q"],
            "energies_global_5901": fit["full"]["energies_global_5901"],
        },
        "fold_summary": {g: {k: v[k] for k in (
            "val_group", "train_groups", "train_frames", "val_frames",
            "train_constraint_max_rel", "val_energy", "val_loss",
            "S_J_refit_rel_l2_vs_lock", "matched_q_stats")}
            for g, v in fit["folds"].items()},
        "gates": fit["gates"],
        "internal_transfer_flags": {h: fit["internal_transfer_16"][h]["flagged_groups_gt3pct"]
                                    for h in ("gs", "nerf")},
        "stability_seed3001": {k: v for k, v in fit["stability_seed3001"].items()
                               if k != "matched_q_stats"},
        "lights": {
            "Q": {"path": qpath, "kind": "Q", "file_sha256": fsha,
                  "coeff_key": key,
                  "C_sha256": hashlib.sha256(np.ascontiguousarray(Q).tobytes()).hexdigest(),
                  "C_shape": list(Q.shape), "C_min": float(Q.min()),
                  "C_max": float(Q.max()), "C_mean": Q.mean((0, 1)).tolist(),
                  "row_max": Q.max((0, 1)).tolist(), "C": Q.tolist()},
        },
    }
    with open(lockpath, "w") as fh:
        json.dump(lock, fh, indent=1)
    print("[lock510] Q file sha", fsha)
    print("[lock510] Q coeff key", key)
    print("[lock510] wrote", lockpath)


if __name__ == "__main__":
    main()
