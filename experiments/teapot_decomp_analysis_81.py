"""§4.81 analysis: four-cell base-colour decomposition on Teapot."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/teapot_decomp_81"


def main():
    d = json.load(open(os.path.join(OUT, "cells81.json")))
    C = d["cells"]; cams = sorted(C["A"])
    def m(cell, cam):
        return float(np.mean(C[cell][cam]["psnr"]))
    rep = {"per_camera": {}, "summary": {}}
    for cam in cams:
        row = {k: m(k, cam) for k in "ABCD"}
        row["C-A"] = row["C"] - row["A"]
        row["D-B"] = row["D"] - row["B"]
        row["B-A"] = row["B"] - row["A"]
        row["D-A"] = row["D"] - row["A"]
        rep["per_camera"][cam] = row
        print(cam, {k: round(v, 4) for k, v in row.items()})
    for k in ("A", "B", "C", "D", "C-A", "D-B", "B-A", "D-A"):
        v = [rep["per_camera"][c][k] for c in cams]
        rep["summary"][k] = {"mean": float(np.mean(v)), "min": float(np.min(v)),
                             "max": float(np.max(v)),
                             "signs": int(sum(1 for x in v if x > 0)), "n": len(v)}
        print(k, {kk: round(vv, 4) if isinstance(vv, float) else vv
                  for kk, vv in rep["summary"][k].items()})
    s = rep["summary"]
    rep["reading"] = {
        "spatial_worth_it": bool(s["C-A"]["signs"] == s["C-A"]["n"] and s["D-B"]["signs"] == s["D-B"]["n"]
                                 and s["C-A"]["mean"] > 0 and s["D-B"]["mean"] > 0),
        "scale_only": bool(s["B-A"]["mean"] > 0 and s["C-A"]["mean"] <= 0.02),
        "full_swap_value": float(s["D-A"]["mean"])}
    print("reading", json.dumps(rep["reading"]))
    json.dump(rep, open(os.path.join(OUT, "analysis81.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
