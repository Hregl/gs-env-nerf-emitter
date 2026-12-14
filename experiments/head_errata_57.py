"""§5.7 errata for the §5.6 build: per-channel grouping drift.

(head_build_56.py:105-109 divided max_c|E_c-R_c| by min_c R_c, mixing
channels.)  This script recomputes max_c |E_c-R_c| / R_c on the calibration
frames, lists the old mixed-denominator values, and - once the 16 internal
frames' q_frames have been re-derived on both hosts - reports the independent
per-frame/per-group check.  It does not rewrite build56.json.
"""
import json
import os
import sys

import numpy as np

OUT = r"D:/projPaperNew/results/head_cross_57"
R56 = r"D:/projPaperNew/results/head_attribution_56"
R54 = r"D:/projPaperNew/results/head_radial_54"
PAIRS = (("Gn", "B"), ("Un", "A"), ("H", "A"), ("F", "P"))


def per_channel(E, R):
    E, R = np.asarray(E, float), np.asarray(R, float)
    rel = np.where(R > 0, np.abs(E - R) / np.where(R > 0, R, 1), np.nan)
    out = {"signed_rgb": (E / np.where(R > 0, R, 1) - 1).tolist(),
           "rel_rgb": rel.tolist(),
           "max_channel_rel": float(np.nanmax(rel)) if np.isfinite(rel).any() else None,
           "zero_channel_abs": np.abs(E - R)[R <= 0].tolist()}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    b = json.load(open(os.path.join(R56, "build56.json")))
    q = np.asarray(b["q_frames"], float)
    g = np.asarray(b["calib_groups"])
    near = {k: np.asarray(v, float) for k, v in b["near_rgb"].items()}
    order = [0, 90, 180, 270]
    rep = {"source": "build56.json", "old_metric": {},
           "corrected_calibration": {}, "independent_16": {}}
    for j, ref in PAIRS:
        z = np.stack([q[g == i].mean(0) for i in order])
        E, R = z @ near[j], z @ near[ref]
        old = []
        for i in range(4):
            old.append(float(np.abs(E[i] - R[i]).max() / R[i].min()))
        rep["old_metric"][f"{j}-{ref}"] = {
            "mixed_denominator_by_group": old,
            "stored_group_rel_max": b["lights"].get(j, {}).get("group_rel_max")}
        rep["corrected_calibration"][f"{j}-{ref}"] = per_channel(E, R)
        rep["corrected_calibration"][f"{j}-{ref}"]["group_order"] = order

    # independent check on the 16 internal frames, per host
    for host in ("gs", "nerf"):
        p = os.path.join(R54, f"q_check57_{host}.npz")
        if not os.path.exists(p):
            rep["independent_16"][host] = {"status": "missing", "path": p}
            continue
        z = np.load(p)
        qf, files, groups = z["q_frames"], [str(x) for x in z["frames"]], z["groups"]
        ent = {"frames": files, "groups": groups.tolist(), "pairs": {}}
        for j, ref in PAIRS:
            E, R = qf @ near[j], qf @ near[ref]
            rec = {"per_frame": {}, "per_group": {}}
            for k, f in enumerate(files):
                rec["per_frame"][f] = per_channel(E[k], R[k])
            for gi in order:
                m = groups == gi
                Eg, Rg = E[m].mean(0), R[m].mean(0)
                rec["per_group"][str(gi)] = per_channel(Eg, Rg)
            ent["pairs"][f"{j}-{ref}"] = rec
        rep["independent_16"][host] = ent
    json.dump(rep, open(os.path.join(OUT, "errata57.json"), "w"), indent=1)
    for j, ref in PAIRS:
        c = rep["corrected_calibration"][f"{j}-{ref}"]
        print(f"{j}-{ref} max_channel_rel", np.round(c["max_channel_rel"], 6),
              "old", np.round(rep["old_metric"][f"{j}-{ref}"]["mixed_denominator_by_group"], 6))
    print("WROTE errata57.json")


if __name__ == "__main__":
    main()
