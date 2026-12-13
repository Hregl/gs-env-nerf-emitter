"""§4.69 analysis: paired original vs candidate on the 16 internal frames."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_row_69"
SWAP = r"D:/projPaperNew/results/head_light_swap_63"
LAMP = ["0016", "0041", "0054", "0078", "0091", "0116", "0128", "0178"]
NOLAMP = ["0004", "0028", "0066", "0104", "0141", "0154", "0166", "0191"]


def main():
    O = json.load(open(os.path.join(OUT, "eval_orig69.json")))
    C = json.load(open(os.path.join(OUT, "eval_cand69.json")))
    rep = {"seeds": {}}
    for s in ("1", "2"):
        d = {st: C["frames"][st]["seeds"][s]["fg_psnr"] - O["frames"][st]["seeds"][s]["fg_psnr"]
             for st in C["frames"]}
        dlamp = float(np.mean([d[x] for x in LAMP])); dnol = float(np.mean([d[x] for x in NOLAMP]))
        dallas = float(np.mean(list(d.values())))
        core0 = O["aggregate"][s]["core"]; core1 = C["aggregate"][s]["core"]
        ring0 = O["aggregate"][s]["ring"]; ring1 = C["aggregate"][s]["ring"]
        rec = {"d_all": dallas, "d_lamp8": dlamp, "d_nolamp8": dnol,
               "wins": int(sum(1 for v in d.values() if v > 0)), "n": len(d),
               "per_frame": {k: float(v) for k, v in d.items()},
               "core": {"orig": core0, "cand": core1, "rel": (core1 - core0) / core0 if core0 else None},
               "ring": {"orig": ring0, "cand": ring1, "rel": (ring1 - ring0) / ring0 if ring0 else None},
               "fg": {"orig_all": O["aggregate"][s]["fg_all"], "cand_all": C["aggregate"][s]["fg_all"],
                      "orig_lamp8": O["aggregate"][s]["fg_lamp8"], "cand_lamp8": C["aggregate"][s]["fg_lamp8"],
                      "orig_nolamp8": O["aggregate"][s]["fg_nolamp8"], "cand_nolamp8": C["aggregate"][s]["fg_nolamp8"]},
               "mae": {"orig": O["aggregate"][s]["mae_all"], "cand": C["aggregate"][s]["mae_all"]}}
        rep["seeds"][s] = rec
        print("seed %s  all %+.4f  lamp8 %+.4f  nolamp8 %+.4f  better %d/%d" % (
            s, dallas, dlamp, dnol, rec["wins"], rec["n"]))
        print("   core %.4g -> %.4g (%+.2f%%)  ring %.4g -> %.4g (%+.2f%%)  fg all %.4f -> %.4f" % (
            core0, core1, 100 * rec["core"]["rel"], ring0, ring1, 100 * rec["ring"]["rel"],
            rec["fg"]["orig_all"], rec["fg"]["cand_all"]))
        print("   per-frame", {k: round(v, 3) for k, v in sorted(d.items())})
    budget = all(rep["seeds"][s]["d_all"] >= 0.10 for s in rep["seeds"])
    groups = all(rep["seeds"][s]["d_lamp8"] >= 0.0 and rep["seeds"][s]["d_nolamp8"] >= 0.0 for s in rep["seeds"])
    io = all((rep["seeds"][s]["core"]["rel"] is None or rep["seeds"][s]["core"]["rel"] <= 0.05) and
             (rep["seeds"][s]["ring"]["rel"] is None or rep["seeds"][s]["ring"]["rel"] <= 0.05) for s in rep["seeds"])
    rep["budget"] = {"all_ge_0.10_both_seeds": bool(budget), "both_groups_both_seeds": bool(groups),
                     "core_ring_within_5pct": bool(io), "pass": bool(budget and groups and io)}
    # original-light entry check against §4.63 gs_gs
    try:
        G = json.load(open(os.path.join(SWAP, "gs_gs.json")))
        diffs = []
        for st in O["frames"]:
            for s in ("1", "2"):
                diffs.append(O["frames"][st]["seeds"][s]["fg_psnr"] - G["frames"][st]["seeds"][s]["fg_psnr"])
        rep["entry_check_vs_63"] = {"max_abs": float(np.max(np.abs(diffs))), "mean": float(np.mean(diffs))}
        print("entry check vs §4.63 gs_gs: max |diff| %.4f mean %+.5f" % (
            rep["entry_check_vs_63"]["max_abs"], rep["entry_check_vs_63"]["mean"]))
    except FileNotFoundError:
        pass
    if "consistency" in C:
        rep["consistency"] = C["consistency"]
        print("consistency", C["consistency"])
    print("budget", json.dumps(rep["budget"]))
    json.dump(rep, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
