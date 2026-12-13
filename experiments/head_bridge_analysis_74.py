"""§4.74 analysis: paired light delta at 64 spp vs the formal protocol."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_bridge_74"
OLD = r"D:/projPaperNew/results/head_row_69"
LAMP = ["0016", "0041", "0054", "0078", "0091", "0116", "0128", "0178"]
NOLAMP = ["0004", "0028", "0066", "0104", "0141", "0154", "0166", "0191"]


def main():
    O = json.load(open(os.path.join(OUT, "orig74.json")))
    C = json.load(open(os.path.join(OUT, "cand74.json")))
    old_o = json.load(open(os.path.join(OLD, "eval_orig69.json")))
    old_c = json.load(open(os.path.join(OLD, "eval_cand69.json")))
    rep = {"frames": {}, "replay": {}}
    d64 = {}; d256 = {}
    for st in O["frames"]:
        a = O["frames"][st]; b = C["frames"][st]
        d64[st] = b["64"]["fg_srgb_psnr"] - a["64"]["fg_srgb_psnr"]
        d256[st] = ((b["256"]["official_psnr"] - a["256"]["official_psnr"])
                    if a["256"]["official_psnr"] is not None and b["256"]["official_psnr"] is not None else None)
        rep["frames"][st] = {"d64_srgb": d64[st], "d256_official": d256[st],
                             "orig256": a["256"]["official_psnr"], "cand256": b["256"]["official_psnr"],
                             "orig64": a["64"]["fg_srgb_psnr"], "cand64": b["64"]["fg_srgb_psnr"]}
        print("%s d64 %+.3f | d256 %s | orig256 %s cand256 %s" % (
            st, d64[st], "None" if d256[st] is None else "%+.3f" % d256[st],
            None if a["256"]["official_psnr"] is None else round(a["256"]["official_psnr"], 3),
            None if b["256"]["official_psnr"] is None else round(b["256"]["official_psnr"], 3)))
    def summ(d, m):
        v = [d[k] for k in m if d.get(k) is not None]
        return float(np.mean(v)) if v else None
    rep["summary"] = {
        "d64_all": summ(d64, list(d64)), "d64_lamp": summ(d64, LAMP), "d64_nolamp": summ(d64, NOLAMP),
        "d256_all": summ(d256, list(d256)), "d256_lamp": summ(d256, LAMP), "d256_nolamp": summ(d256, NOLAMP)}
    # replay against §4.69
    reps = []
    for st in O["frames"]:
        reps.append(O["frames"][st]["64"]["fg_srgb_psnr"] - old_o["frames"][st]["seeds"]["1"]["fg_psnr"])
        reps.append(C["frames"][st]["64"]["fg_srgb_psnr"] - old_c["frames"][st]["seeds"]["1"]["fg_psnr"])
    rep["replay"] = {"max_abs_diff": float(np.max(np.abs(reps))), "mean": float(np.mean(reps))}
    s = rep["summary"]
    s["pass_256"] = bool(s["d256_all"] is not None and s["d256_all"] >= 0.10
                         and s["d256_lamp"] > 0 and s["d256_nolamp"] > 0)
    print(json.dumps(s, indent=1))
    print("replay vs §4.69:", rep["replay"])
    json.dump(rep, open(os.path.join(OUT, "analysis74.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
