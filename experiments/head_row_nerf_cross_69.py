"""§4.69 NeRF-object cross-check: the locked candidate vs the original GS light."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_row_69"
SWAP = r"D:/projPaperNew/results/head_light_swap_63"
LAMP = ["0016", "0041", "0054", "0078", "0091", "0116", "0128", "0178"]
NOLAMP = ["0004", "0028", "0066", "0104", "0141", "0154", "0166", "0191"]


def main():
    C = json.load(open(os.path.join(OUT, "eval_nerf_cand69.json")))
    G = json.load(open(os.path.join(SWAP, "nerf_gs.json")))
    rep = {"seeds": {}}
    for s in ("1", "2"):
        d = {st: C["frames"][st]["seeds"][s]["fg_psnr"] - G["frames"][st]["seeds"][s]["fg_psnr"]
             for st in C["frames"]}
        rep["seeds"][s] = {"d_all": float(np.mean(list(d.values()))),
                           "d_lamp8": float(np.mean([d[x] for x in LAMP])),
                           "d_nolamp8": float(np.mean([d[x] for x in NOLAMP])),
                           "wins": int(sum(1 for v in d.values() if v > 0)), "n": len(d),
                           "per_frame": {k: float(v) for k, v in d.items()},
                           "fg_orig_all": G["aggregate"][s]["fg_psnr_mean"],
                           "fg_cand_all": C["aggregate"][s]["fg_all"],
                           "core_cand": C["aggregate"][s]["core"],
                           "ring_cand": C["aggregate"][s]["ring"]}
        r = rep["seeds"][s]
        print("seed %s  all %+.4f  lamp8 %+.4f  nolamp8 %+.4f  better %d/%d  (orig %.3f -> cand %.3f)" % (
            s, r["d_all"], r["d_lamp8"], r["d_nolamp8"], r["wins"], r["n"],
            r["fg_orig_all"], r["fg_cand_all"]))
        print("   per-frame", {k: round(v, 3) for k, v in sorted(d.items())})
    both = all(rep["seeds"][s]["d_all"] > 0 for s in rep["seeds"])
    groups = all(rep["seeds"][s]["d_lamp8"] >= 0 and rep["seeds"][s]["d_nolamp8"] >= 0 for s in rep["seeds"])
    rep["reading"] = {"positive_both_seeds": bool(both), "both_groups_hold": bool(groups)}
    print("reading", json.dumps(rep["reading"]))
    json.dump(rep, open(os.path.join(OUT, "nerf_cross.json"), "w"), indent=2)
    print("wrote")


if __name__ == "__main__":
    main()
