"""§5.7 coverage & integral verification.

Aggregates the per-frame branch statistics written by head_render_57 (sample
counts, A-luminance contribution) per host and rotation group, and collects
the table/integral checks.  Under uniform path sampling the sample fraction is
the solid-angle-weighted fraction; the luminance-weighted term is reported
separately.  Writes results/head_cross_57/coverage57.json.
"""
import json
import os

import numpy as np

R = r"D:/projPaperNew"
OUT = os.path.join(R, "results/head_cross_57")
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
TAGS = ["M", "O", "W", "K", "AA", "NA", "AN", "NN"]


def main():
    rep = {"per_host": {}, "table": {}, "calibration": {}, "notes": {
        "solid_angle": "each path sample carries equal solid-angle measure, so the sample fraction is the solid-angle-weighted fraction",
        "brightness": "bright_cov/bright_total uses the native A luminance over inside object-hit samples",
    }}
    for host in ("gs", "nerf"):
        hp = {}
        for tag in TAGS:
            path = os.path.join(OUT, "eval", f"{host}_{tag}.json")
            if not os.path.exists(path):
                hp[tag] = {"status": "missing"}
                continue
            d = json.load(open(path))
            rows = []
            for f in FRAMES:
                if f not in d["frames"]:
                    continue
                for s, rec in d["frames"][f]["seeds"].items():
                    st = rec.get("stats") or {}
                    if not st:
                        continue
                    cf = st.get("call_frac", {})
                    rows.append({"frame": f, "group": d["frames"][f]["group"],
                                 "seed": int(s),
                                 "mode_frac": cf.get(tag),
                                 "inside": cf.get("inside"),
                                 "inside_obj": cf.get("inside_obj"),
                                 "obj_all": cf.get("obj_all"),
                                 "bright_total": cf.get("bright_total"),
                                 "bright_cov": cf.get("bright_cov"),
                                 "calls": st.get("calls"), "n": st.get("n"),
                                 "mismatch": st.get("mismatch")})
            groups = {}
            for g in sorted(set(r["group"] for r in rows)):
                gr = [r for r in rows if r["group"] == g]
                bt = sum(r["bright_total"] for r in gr if r["bright_total"] is not None)
                bc = sum(r["bright_cov"] for r in gr if r["bright_cov"] is not None)
                groups[str(int(g))] = {
                    "frames_seeds": len(gr),
                    "sample_frac_inside_obj": float(np.mean(
                        [r["inside_obj"] for r in gr if r["inside_obj"] is not None])),
                    "sample_frac_switched": float(np.mean(
                        [r["mode_frac"] for r in gr if r["mode_frac"] is not None])),
                    "obj_frac_all_samples": float(np.mean(
                        [r["obj_all"] for r in gr if r["obj_all"] is not None])),
                    "brightness_coverage": (float(bc / bt) if bt else None),
                }
            hp[tag] = {"groups": groups,
                       "mismatch_total": int(sum(r["mismatch"] or 0 for r in rows))}
        rep["per_host"][host] = hp

    b = json.load(open(os.path.join(OUT, "build57.json")))
    v = json.load(open(os.path.join(OUT, "validate57.json")))
    ve = json.load(open(os.path.join(OUT, "validate57_esc.json")))
    rep["table"] = {
        "marginal_consistency_A": b["marginal_consistency_A"],
        "marginal_consistency_N": b["marginal_consistency_N"],
        "same_line_A_rel_l1": b["same_line"]["A_rel_l1"],
        "same_line_N_note": b["same_line"]["N_note"],
        "shell_vs_composite_rel_l1": b["shell_vs_composite"],
        "camera_conditioning_per_group": b["camera_conditioning"]["per_group_rel_l1"],
        "camera_conditioning_per_frame_max": max(
            b["camera_conditioning"]["per_frame_rel_l1"].values()),
        "coverage_base_validation": [p["coverage_ref"] for p in v["pairs"]],
        "independent_direction_5702_max_product_rel_l1": v["pairs"][0]["max_product_rel_l1"],
        "independent_direction_5702_per_group": v["pairs"][0]["per_group"],
        "position_grid_96_max_product_rel_l1": (v["pairs"][1]["max_product_rel_l1"]
                                                if len(v["pairs"]) > 1 else None),
        "escalated_128dir_96pos_max_product_rel_l1": ve["pairs"][1]["max_product_rel_l1"],
        "escalated_128dir_96pos_per_group": ve["pairs"][1]["per_group"],
        "table_A_cells": (json.load(open(os.path.join(OUT, "validate57_cellsdbg.json")))
                          ["table_a_cells"] if os.path.exists(os.path.join(
                              OUT, "validate57_cellsdbg.json")) else v.get("table_a_cells")),
    }
    for host in ("gs", "nerf"):
        c = json.load(open(os.path.join(OUT, f"calib57_{host}.json")))
        k = json.load(open(os.path.join(OUT, f"calib57_{host}_check.json")))
        rep["calibration"][host] = {
            "coverage_mean": c["coverage_mean"],
            "gains": c["gains"],
            "gain_group_rel": {m: c["integrals"][m]["per_group_rel"] for m in c["integrals"]},
            "independent_total_abs_rel_max": {m: k["total"][m]["abs_rel_max"]
                                              for m in k["total"]},
            "independent_group_abs_rel_max": {
                g: {m: k["groups"][g][m]["abs_rel_max"] for m in k["groups"][g]}
                for g in k["groups"]},
        }
    json.dump(rep, open(os.path.join(OUT, "coverage57.json"), "w"), indent=1)
    print("WROTE", os.path.join(OUT, "coverage57.json"))


if __name__ == "__main__":
    main()
