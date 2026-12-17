"""§5.10 cross-round protocol/numeric audit: §5.7 cross57 A/O/M vs §5.9/§5.10.

Checks A/O six quality metrics across rounds (cross57 vs reused §5.9 record),
records missing protocol fields in cross57 M, and reports old M vs new M256
numeric differences as reference only.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew"
OLD57 = ROOT + "/results/head_cross_57/eval"
NEW = ROOT + "/results/head_coverage_510/eval"
METS = ["psnr", "fg_srgb_psnr", "fg_srgb_psnr_raw", "fg_srgb_mae", "ssim", "lpips"]
PROTO = ["host", "light", "mode", "spp", "spp_per_batch", "filter",
         "power_of_two", "primal_spp_mult", "denoise", "eval_use_mask",
         "seeds", "seed_sequences"]


def check_pair(old, new):
    fr_old = sorted(old["frames"])
    fr_new = sorted(new["frames"])
    out = {"frames_equal": fr_old == fr_new, "n_frames": len(fr_old),
           "metric_maxabs": {}, "metric_mean_diff": {}}
    for m in METS:
        ds = []
        for f in fr_old:
            for s in (1, 1001):
                o = old["frames"][f]["seeds"][str(s)].get(m)
                n = new["frames"][f]["seeds"][str(s)].get(m)
                if o is None or n is None:
                    ds.append(float("nan"))
                else:
                    ds.append(float(n) - float(o))
        arr = np.asarray(ds, np.float64)
        out["metric_maxabs"][m] = float(np.nanmax(np.abs(arr)))
        out["metric_mean_diff"][m] = float(np.nanmean(arr))
    out["all_equal_lt_1e-6"] = bool(all(v <= 1e-6 for v in out["metric_maxabs"].values()))
    return out


def main():
    rep = {"round": "5.10", "purpose": "§5.7 vs §5.9/§5.10 protocol consistency audit",
           "old57_dir": OLD57, "new_dir": NEW, "hosts": {}}
    for h in ("gs", "nerf"):
        rec = {"A_vs_59": {}, "O_vs_59": {}, "M_old_vs_new": {},
               "protocol_fields_missing_old": {}, "protocol_new": {}}
        for t in ("A", "O", "M"):
            old = json.load(open(os.path.join(OLD57, f"{h}_{t}.json")))
            rec["protocol_fields_missing_old"][t] = [
                k for k in PROTO if old.get(k) is None and k not in ("host", "light")]
        for t in ("A", "O"):
            new = json.load(open(os.path.join(NEW, f"{h}_{t}256.json")))
            rec[f"{t}_vs_59"] = check_pair(old=json.load(
                open(os.path.join(OLD57, f"{h}_{t}.json"))), new=new)
            rec["protocol_new"][t] = {k: new.get(k) for k in PROTO}
        oldm = json.load(open(os.path.join(OLD57, f"{h}_M.json")))
        newm = json.load(open(os.path.join(NEW, f"{h}_M256.json")))
        rec["M_old_vs_new"] = check_pair(oldm, newm)
        rec["protocol_new"]["M"] = {k: newm.get(k) for k in PROTO}
        rep["hosts"][h] = rec
    rep["gates"] = {
        "A_six_metrics_cross_round_equal": bool(all(
            rep["hosts"][h]["A_vs_59"]["all_equal_lt_1e-6"] for h in ("gs", "nerf"))),
        "O_six_metrics_cross_round_equal": bool(all(
            rep["hosts"][h]["O_vs_59"]["all_equal_lt_1e-6"] for h in ("gs", "nerf"))),
        "M_reference_only": True,
    }
    with open(os.path.join(ROOT, "results/head_coverage_510/crossround510.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print("[crossround510]", rep["gates"])
    for h in ("gs", "nerf"):
        print(h, "A max", max(rep["hosts"][h]["A_vs_59"]["metric_maxabs"].values()),
              "O max", max(rep["hosts"][h]["O_vs_59"]["metric_maxabs"].values()),
              "old M missing", rep["hosts"][h]["protocol_fields_missing_old"]["M"],
              "M vs new psnr max", rep["hosts"][h]["M_old_vs_new"]["metric_maxabs"]["psnr"])


if __name__ == "__main__":
    main()
