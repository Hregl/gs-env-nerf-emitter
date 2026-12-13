"""§4.70 analysis: the paired common-environment relight readout.

pre  = the pre-update endpoint (original GS light, endpoint object)
A    = arm A  (original GS light, diffuse albedo updated 10 steps)
B    = arm B  (§4.69 locked light, same albedo protocol)

Primary: foreground sRGB PSNR on the four pre-selected lythwood cameras,
paired per camera.  The locked continuation rule: B must beat A and the
pre-update endpoint, and the capture-light foreground gain must be retained
(that second readout is compared separately by head_alb70_int.py).
"""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_relight70"
CAMS = ["0000", "0006", "0012", "0018"]


def load(tag):
    p = os.path.join(OUT, f"{tag}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def main():
    P = load("pre70"); A = load("a70"); B = load("b70")
    rep = {"tags": {k: (v["tag"] if v else None) for k, v in
                    (("pre", P), ("A", A), ("B", B))}}
    rows = {}
    for c in CAMS:
        r = {}
        for k, v in (("pre", P), ("A", A), ("B", B)):
            r[k] = None if v is None else v["cameras"][c]["fg_psnr"]
        rows[c] = r
        if all(v is not None for v in r.values()):
            r["B_minus_A"] = r["B"] - r["A"]
            r["B_minus_pre"] = r["B"] - r["pre"]
            r["A_minus_pre"] = r["A"] - r["pre"]
        print(c, {k: (None if v is None else round(v, 4)) for k, v in r.items()})
    rep["cameras"] = rows
    if A and B:
        agg = {}
        for pair, d in (("B-A", ("B", "A")), ("B-pre", ("B", "pre")), ("A-pre", ("A", "pre"))):
            hi, lo = d
            if (hi, lo) == ("B", "pre"):
                if P is None:
                    continue
            per = {}
            ok = True
            for c in CAMS:
                a = {"pre": P, "A": A, "B": B}[hi]
                b = {"pre": P, "A": A, "B": B}[lo]
                if a is None or b is None:
                    ok = False; break
                per[c] = a["cameras"][c]["fg_psnr"] - b["cameras"][c]["fg_psnr"]
            if not ok:
                continue
            agg[pair] = {"mean": float(np.mean(list(per.values()))),
                         "min": float(np.min(list(per.values()))),
                         "max": float(np.max(list(per.values()))),
                         "wins": int(sum(1 for v in per.values() if v > 0)),
                         "n": len(per), "per_camera": {k: float(v) for k, v in per.items()}}
            print(pair, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in agg[pair].items()
                         if k != "per_camera"})
        rep["deltas"] = agg
        means = {}
        for k, v in (("pre", P), ("A", A), ("B", B)):
            if v:
                means[k] = {"fg_psnr_mean": v["aggregate"]["fg_psnr_mean"],
                            "fg_mae_mean": v["aggregate"]["fg_mae_mean"],
                            "wall_s": v["aggregate"]["wall_s"]}
        rep["means"] = means
        print("means", {k: {kk: round(vv, 4) for kk, vv in v.items() if kk != "wall_s"}
                        for k, v in means.items()})
        if "B-A" in agg and "B-pre" in agg:
            rep["primary"] = {"B_beats_A": bool(agg["B-A"]["mean"] > 0),
                              "B_beats_pre": bool(agg["B-pre"]["mean"] > 0),
                              "B_beats_A_all_cams": bool(agg["B-A"]["wins"] == agg["B-A"]["n"]),
                              "B_beats_pre_all_cams": bool(agg["B-pre"]["wins"] == agg["B-pre"]["n"])}
            print("primary", json.dumps(rep["primary"]))
    json.dump(rep, open(os.path.join(OUT, "analysis70.json"), "w"), indent=2)
    print("wrote analysis70.json")


if __name__ == "__main__":
    main()
