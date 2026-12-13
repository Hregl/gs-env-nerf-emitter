"""§4.76 analysis: per-segment quality change on the Teapot trajectory."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/teapot_curve_76"
SEG = {("u160", "u250"): "2 h 47 m 25 s", ("u250", "u320"): "7 h 24 m 55 s",
       ("u160", "u320"): "10 h 12 m 20 s"}


def main():
    D = {t: json.load(open(os.path.join(OUT, f"{t}.json"))) for t in ("u160", "u250", "u320")}
    rep = {"steps": {t: D[t]["step"] for t in D}, "segments": {}}
    for (a, b), wall in SEG.items():
        frames = sorted(set(D[a]["frames"]) & set(D[b]["frames"]))
        dp = {st: D[b]["frames"][st]["official_psnr"] - D[a]["frames"][st]["official_psnr"] for st in frames}
        dm = {st: D[b]["frames"][st]["mae"] - D[a]["frames"][st]["mae"] for st in frames}
        groups = {}
        for st in frames:
            g = str(D[a]["frames"][st]["group"])
            groups.setdefault(g, []).append(dp[st])
        rec = {"wall": wall,
               "d_psnr_mean": float(np.mean(list(dp.values()))),
               "d_psnr_min": float(np.min(list(dp.values()))),
               "d_psnr_max": float(np.max(list(dp.values()))),
               "wins": int(sum(1 for v in dp.values() if v > 0)), "n": len(dp),
               "d_mae_mean": float(np.mean(list(dm.values()))),
               "per_group": {g: float(np.mean(v)) for g, v in groups.items()},
               "per_frame": {k: float(v) for k, v in dp.items()}}
        rep["segments"][f"{a}->{b}"] = rec
        print("%s->%s (%s): dPSNR %+.4f [%+.4f, %+.4f] %d/%d  dMAE %+.5f  groups %s" % (
            a, b, wall, rec["d_psnr_mean"], rec["d_psnr_min"], rec["d_psnr_max"],
            rec["wins"], rec["n"], rec["d_mae_mean"],
            {g: round(v, 3) for g, v in rec["per_group"].items()}))
    for t in ("u160", "u250", "u320"):
        print(t, D[t]["aggregate"])
    rep["levels"] = {t: D[t]["aggregate"] for t in D}
    json.dump(rep, open(os.path.join(OUT, "analysis76.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
