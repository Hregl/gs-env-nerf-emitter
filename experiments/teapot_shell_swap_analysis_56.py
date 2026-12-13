"""§4.56 analysis: the shell-swap row against the original and the candidate."""
import json, os
import numpy as np

FWD = r"D:/projPaperNew/results/teapot_bounded_forward_54"
DEC = r"D:/projPaperNew/results/teapot_fg_decomp_55"
NOLAMP = ["0016", "0041", "0054", "0091", "0141"]
LAMP = ["0004", "0028", "0066"]


def fwd(tag):
    return json.load(open(os.path.join(FWD, f"{tag}.json")))


def main():
    rows = {t: fwd(t) for t in ("original", "bounded_nobound", "shellswap")}
    out = {}
    base = rows["original"]["aggregate"]
    base_frames = rows["original"]["frames"]
    print("forward rows")
    for t, r in rows.items():
        a = r["aggregate"]
        print(t, "core %.3f ring %.3f fg_valid %.3f fg_all %.3f mae_valid %.5f" % (
            a["core_ratio_mean"], a["ring_ratio_mean"], a["fg_psnr_mean"], a["fg_psnr_all"],
            a["fg_mae_mean"]))
        out[t] = {"core": a["core_ratio_mean"], "ring": a["ring_ratio_mean"],
                  "fg_valid": a["fg_psnr_mean"], "fg_all": a["fg_psnr_all"],
                  "fg_mae_valid": a["fg_mae_mean"], "fg_mae_all": a["fg_mae_all"]}
        f = r["frames"]
        nl = [f[s]["fg_psnr"] for s in NOLAMP]
        lm = [f[s]["fg_psnr"] for s in LAMP]
        out[t]["fg_nolamp5"] = float(np.mean(nl))
        out[t]["fg_lamp3"] = float(np.mean(lm))
        if t != "original":
            d = {s: f[s]["fg_psnr"] - base_frames[s]["fg_psnr"] for s in f}
            out[t]["d_fg"] = d
            out[t]["d_fg_mean"] = float(np.mean(list(d.values())))
            out[t]["d_fg_nolamp5"] = float(np.mean([d[s] for s in NOLAMP]))
            out[t]["d_fg_lamp3"] = float(np.mean([d[s] for s in LAMP]))
            out[t]["d_core"] = f"{r['aggregate']['core_ratio_mean'] - base['core_ratio_mean']:+.3f}"
            out[t]["d_ring"] = f"{r['aggregate']['ring_ratio_mean'] - base['ring_ratio_mean']:+.2f}"
            print("  deltas vs original: mean", round(out[t]["d_fg_mean"], 3),
                  "nolamp5", round(out[t]["d_fg_nolamp5"], 3),
                  "lamp3", round(out[t]["d_fg_lamp3"], 3), flush=True)
    # per-pixel squared error vs GT from the decomp subset (8 frames)
    print("per-pixel render MSE vs GT (8 frames, every 3rd mask pixel)")
    for group, stems in (("nolamp5", ["0016", "0041", "0054", "0091", "0141"]),
                         ("lamp3", LAMP), ("all8", NOLAMP + LAMP)):
        errs = {}
        for tag in ("original", "candidate", "shellswap"):
            ss = 0.0; n = 0
            for s in stems:
                d = np.load(os.path.join(DEC, f"{tag}_{s}.npz"))
                e = ((d["render"] - d["obs"]) ** 2).mean(-1)
                ss += float(e.sum()); n += len(e)
            errs[tag] = ss / n
        out.setdefault("mse_" + group, errs)
        print(group, {k: round(v, 6) for k, v in errs.items()},
              "swap-orig", round(errs["shellswap"] - errs["original"], 6),
              "swap-cand", round(errs["shellswap"] - errs["candidate"], 6), flush=True)
    json.dump(out, open(r"D:/projPaperNew/results/teapot_shellswap_analysis.json", "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
