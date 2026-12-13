"""§4.70 secondary readout: capture-light internal foreground, paired A vs B.

Inputs (all produced by head_row_eval_69.py, 16 internal frames, seeds 1/2,
64 spp, same masks):
  orig69 = pre-update object + original GS light        (results/head_row_69)
  cand69 = pre-update object + §4.69 locked light       (results/head_row_69)
  albA   = arm A object      + original GS light        (results/head_row_69)
  albB   = arm B object      + §4.69 locked light       (results/head_row_69)

The "retained" test is B-A against the §4.69 gain cand69-orig69: the albedo
update must not consume or invert the light correction's capture-light gain.
"""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_row_69"
LAMP = ["0016", "0041", "0054", "0078", "0091", "0116", "0128", "0178"]
NOLAMP = ["0004", "0028", "0066", "0104", "0141", "0154", "0166", "0191"]
TAGS = {"orig69": "orig69", "cand69": "cand69", "albA": "albA70", "albB": "albB70"}


def load(tag):
    p = os.path.join(OUT, f"eval_{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def frame_delta(X, Y, seed):
    return {st: X["frames"][st]["seeds"][seed]["fg_psnr"] - Y["frames"][st]["seeds"][seed]["fg_psnr"]
            for st in X["frames"]}


def summ(d):
    return {"all": float(np.mean(list(d.values()))),
            "lamp8": float(np.mean([d[x] for x in LAMP])),
            "nolamp8": float(np.mean([d[x] for x in NOLAMP])),
            "wins": int(sum(1 for v in d.values() if v > 0)), "n": len(d),
            "per_frame": {k: float(v) for k, v in d.items()}}


def main():
    S = {k: load(v) for k, v in TAGS.items()}
    missing = [k for k, v in S.items() if v is None]
    rep = {"missing": missing, "seeds": {}}
    if missing:
        print("missing", missing)
    for seed in ("1", "2"):
        r = {}
        if S["cand69"] and S["orig69"]:
            g69 = summ(frame_delta(S["cand69"], S["orig69"], seed))
            r["gain69"] = g69
            print("seed %s  §4.69 gain (cand69-orig69) all %+.4f lamp8 %+.4f nolamp8 %+.4f %d/%d" % (
                seed, g69["all"], g69["lamp8"], g69["nolamp8"], g69["wins"], g69["n"]))
        if S["albA"] and S["orig69"]:
            dA = summ(frame_delta(S["albA"], S["orig69"], seed))
            r["A_vs_pre"] = dA
            print("seed %s  albedo A vs pre      all %+.4f lamp8 %+.4f nolamp8 %+.4f %d/%d" % (
                seed, dA["all"], dA["lamp8"], dA["nolamp8"], dA["wins"], dA["n"]))
        if S["albB"] and S["albA"]:
            dBA = summ(frame_delta(S["albB"], S["albA"], seed))
            r["B_vs_A"] = dBA
            print("seed %s  B-A (capture light)  all %+.4f lamp8 %+.4f nolamp8 %+.4f %d/%d" % (
                seed, dBA["all"], dBA["lamp8"], dBA["nolamp8"], dBA["wins"], dBA["n"]))
            if "gain69" in r:
                g = r["gain69"]
                r["retained"] = {"ratio_all": (dBA["all"] / g["all"]) if g["all"] else None,
                                 "ratio_lamp8": (dBA["lamp8"] / g["lamp8"]) if g["lamp8"] else None,
                                 "ratio_nolamp8": (dBA["nolamp8"] / g["nolamp8"]) if g["nolamp8"] else None,
                                 "B_minus_A_positive": bool(dBA["all"] > 0),
                                 "both_groups_positive": bool(dBA["lamp8"] > 0 and dBA["nolamp8"] > 0)}
                print("   retained: B-A/§4.69 ratio all %.3f lamp8 %.3f nolamp8 %.3f" % (
                    r["retained"]["ratio_all"] or 0, r["retained"]["ratio_lamp8"] or 0,
                    r["retained"]["ratio_nolamp8"] or 0))
        if S["albB"] and S["orig69"]:
            dB = summ(frame_delta(S["albB"], S["orig69"], seed))
            r["B_vs_pre"] = dB
            print("seed %s  albedo B vs pre      all %+.4f lamp8 %+.4f nolamp8 %+.4f %d/%d" % (
                seed, dB["all"], dB["lamp8"], dB["nolamp8"], dB["wins"], dB["n"]))
        for k in ("orig69", "cand69", "albA", "albB"):
            if S[k]:
                r.setdefault("fg", {})[k] = S[k]["aggregate"][seed]["fg_all"]
        if "fg" in r:
            print("   fg all", {k: round(v, 4) for k, v in r["fg"].items()})
        rep["seeds"][seed] = r
    if "B_vs_A" in rep["seeds"].get("1", {}) and "B_vs_A" in rep["seeds"].get("2", {}):
        ret = all(rep["seeds"][s]["retained"]["B_minus_A_positive"] for s in ("1", "2"))
        grp = all(rep["seeds"][s]["retained"]["both_groups_positive"] for s in ("1", "2"))
        rep["secondary"] = {"B_minus_A_positive_both_seeds": bool(ret),
                            "both_groups_positive_both_seeds": bool(grp)}
        print("secondary", json.dumps(rep["secondary"]))
    json.dump(rep, open(os.path.join(OUT, "analysis70_int.json"), "w"), indent=2)
    print("wrote analysis70_int.json")


if __name__ == "__main__":
    main()
