"""§4.62 step 3 analysis: original vs shell-corrected light, two paired seeds.

Original seed 1 is the §4.60 record (mid_original.json); the new records are
shell_orig_s2, shell_cand_s1, shell_cand_s2.  Reports per-seed deltas for the
11 lamp-visible and 5 no-lamp groups, core/ring, and the +0.10 dB budget line.
"""
import json, os
import numpy as np

FWD = r"D:/projPaperNew/results/teapot_bounded_forward_54"
OUT = r"D:/projPaperNew/results/teapot_shell_corr_62"
NOLAMP = ["0016", "0041", "0054", "0091", "0141"]


def load(tag):
    return json.load(open(os.path.join(FWD, f"{tag}.json")))


def main():
    o1 = load("mid_original"); o2 = load("shell_orig_s2")
    c1 = load("shell_cand_s1"); c2 = load("shell_cand_s2")
    out = {"seeds": {}}
    for seed, base, cand in ((1, o1, c1), (2, o2, c2)):
        f = {s: cand["frames"][s]["fg_psnr"] - base["frames"][s]["fg_psnr"] for s in cand["frames"]}
        d_all = float(np.mean(list(f.values())))
        d_lamp = float(np.mean([f[s] for s in f if s not in NOLAMP]))
        d_nolamp = float(np.mean([f[s] for s in NOLAMP]))
        a0, a1 = base["aggregate"], cand["aggregate"]
        rec = {"seed": seed, "d_all": d_all, "d_lamp11": d_lamp, "d_nolamp5": d_nolamp,
               "wins": int(sum(1 for v in f.values() if v > 0)), "n": len(f),
               "per_frame": {s: float(v) for s, v in f.items()},
               "core": {"base": a0["core_ratio_mean"], "cand": a1["core_ratio_mean"],
                        "delta": a1["core_ratio_mean"] - a0["core_ratio_mean"]},
               "ring": {"base": a0["ring_ratio_mean"], "cand": a1["ring_ratio_mean"],
                        "delta": a1["ring_ratio_mean"] - a0["ring_ratio_mean"]},
               "fg_psnr": {"base_valid": a0["fg_psnr_mean"], "cand_valid": a1["fg_psnr_mean"],
                           "base_all": a0["fg_psnr_all"], "cand_all": a1["fg_psnr_all"]},
               "fg_mae": {"base_valid": a0["fg_mae_mean"], "cand_valid": a1["fg_mae_mean"],
                          "base_all": a0["fg_mae_all"], "cand_all": a1["fg_mae_all"]}}
        out["seeds"][seed] = rec
        print("seed %d  all %+.4f  lamp11 %+.4f  nolamp5 %+.4f  frames better %d/%d" % (
            seed, d_all, d_lamp, d_nolamp, rec["wins"], rec["n"]))
        print("   core %.4f -> %.4f (d %+.4f)  ring %.4f -> %.4f (d %+.4f)" % (
            rec["core"]["base"], rec["core"]["cand"], rec["core"]["delta"],
            rec["ring"]["base"], rec["ring"]["cand"], rec["ring"]["delta"]))
        print("   fg PSNR valid %.4f -> %.4f  all %.4f -> %.4f" % (
            rec["fg_psnr"]["base_valid"], rec["fg_psnr"]["cand_valid"],
            rec["fg_psnr"]["base_all"], rec["fg_psnr"]["cand_all"]))
        print("   per-frame", {s: round(v, 3) for s, v in sorted(rec["per_frame"].items())})
    both = all(out["seeds"][s]["d_all"] >= 0.10 for s in (1, 2))
    groups = all(out["seeds"][s]["d_lamp11"] >= 0.0 and out["seeds"][s]["d_nolamp5"] >= 0.0 for s in (1, 2))
    io = all(abs(out["seeds"][s]["core"]["delta"]) <= 0.05 and out["seeds"][s]["ring"]["delta"] <= 0.05
             for s in (1, 2))
    out["budget"] = {"all_at_least_+0.10_both_seeds": bool(both),
                     "both_groups_hold_both_seeds": bool(groups),
                     "core_ring_ok": bool(io), "pass": bool(both and groups and io)}
    print("budget:", json.dumps(out["budget"]))
    json.dump(out, open(os.path.join(OUT, "analysis_step3.json"), "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
