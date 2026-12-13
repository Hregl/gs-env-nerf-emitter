"""§4.82 analysis: GS self-64^3 control (cell E) against A and C."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/teapot_decomp_81"


def main():
    C81 = json.load(open(os.path.join(OUT, "cells81.json")))
    E = json.load(open(os.path.join(OUT, "cellE82.json")))
    cams = sorted(E["E"])
    rep = {"per_camera": {}, "summary": {}}
    for ci in cams:
        a = float(np.mean(C81["cells"]["A"][ci]["psnr"]))
        c = float(np.mean(C81["cells"]["C"][ci]["psnr"]))
        e = E["E"][ci]["mean"]
        rep["per_camera"][ci] = {"A": a, "C": c, "E": e, "E-A": e - a, "C-A": c - a}
        print(ci, {k: round(v, 4) for k, v in rep["per_camera"][ci].items()})
    for k in ("E-A", "C-A"):
        v = [rep["per_camera"][c][k] for c in cams]
        rep["summary"][k] = {"mean": float(np.mean(v)), "min": float(np.min(v)),
                             "max": float(np.max(v)),
                             "signs": int(sum(1 for x in v if x > 0)), "n": len(v)}
        print(k, rep["summary"][k])
    hm = E.get("hit_means", {})
    if hm:
        rep["hit_means"] = hm
        for ci, row in hm.items():
            print("hit", ci, {k: [round(x, 4) for x in v] for k, v in row.items()})
    s = rep["summary"]
    rep["reading"] = {
        "transfer_explains": bool(s["E-A"]["mean"] <= -1.0),
        "keep_gs_spatial": bool(s["E-A"]["mean"] > -0.3),
        "E_minus_A": s["E-A"]["mean"], "C_minus_A": s["C-A"]["mean"]}
    print("reading", json.dumps(rep["reading"]))
    json.dump(rep, open(os.path.join(OUT, "analysis82.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
