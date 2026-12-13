"""§5.6 analysis: canonical score56 tables plus per-seed/group/worst/frame
detail, raw (un-denoised) foreground PSNR, S/N/R additivity and figures."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew/experiments")
import head56 as ref

OUT = r"D:/projPaperNew/results/head_attribution_56"
EVAL = os.path.join(OUT, "eval")
KEYS = ref.FRAMES
KEYF = ("0104", "0116", "0128", "0141")


def load(h, t):
    return json.load(open(os.path.join(EVAL, f"{h}_{t}.json")))


def main():
    rep = {"score56": ref.score56(EVAL), "hosts": {}}
    for h in ref.HOSTS:
        tags = [t for t in ("A", "Gn", "Un", "B", "F", "P", "H", "M")
                if os.path.exists(os.path.join(EVAL, f"{h}_{t}.json"))]
        d = {t: load(h, t) for t in tags}
        hrep = {"tags": tags, "absolute": {}, "paired": {}, "groups": {},
                "per_seed": {}, "key_frames": {}, "raw": {}}
        for t in tags:
            vals = {m: np.mean([v["seeds"][s][m] for v in d[t]["frames"].values()
                                for s in ("1", "1001")]) for m in
                    ("psnr", "fg_srgb_psnr", "fg_srgb_mae", "ssim", "lpips")}
            vals["fg_srgb_psnr_raw"] = np.mean(
                [v["seeds"][s].get("fg_srgb_psnr_raw", np.nan)
                 for v in d[t]["frames"].values() for s in ("1", "1001")])
            hrep["absolute"][t] = {k: float(v) for k, v in vals.items()}
        def arr(t, m="psnr"):
            return np.array([[d[t]["frames"][k]["seeds"][s][m] for s in ("1", "1001")]
                             for k in KEYS])
        A = arr("A")
        for pair in ("Gn-A", "Un-A", "B-A", "B-Gn", "B-Un", "F-A", "P-A", "H-A",
                     "F-P", "F-H", "M-A", "M-F", "M-H"):
            i, j = pair.split("-")
            if i not in tags or j not in tags:
                continue
            dv = arr(i) - arr(j)
            u = ref.summary(dv.mean(1))
            u["per_seed"] = dv.mean(0).tolist()
            u["by_group_seed"] = dv.reshape(4, 4, 2).mean(1).tolist()
            u["raw_fg"] = float(np.nanmean(
                [d[i]["frames"][k]["seeds"][s].get("fg_srgb_psnr_raw", np.nan) -
                 d[j]["frames"][k]["seeds"][s].get("fg_srgb_psnr_raw", np.nan)
                 for k in KEYS for s in ("1", "1001")]))
            u["key"] = {k: float(dv[KEYS.index(k)].mean()) for k in KEYF}
            hrep["paired"][pair] = u
        for name, base, low, high, both in (("B", "A", "Gn", "Un", "B"),
                                            ("F", "A", "P", "H", "F")):
            if not all(t in tags for t in (base, low, high, both)):
                continue
            s0 = arr(high) - arr(base)
            s1 = arr(both) - arr(low)
            a0 = arr(low) - arr(base)
            a1 = arr(both) - arr(high)
            hrep["factorial_" + name] = {
                "spatial": ref.summary(((s0 + s1) * .5).mean(1)),
                "level": ref.summary(((a0 + a1) * .5).mean(1)),
                "interaction": ref.summary((s1 - s0).mean(1))}
        rep["hosts"][h] = hrep
    # S/N/R additivity on the diagnostic frames (seed 1, raw)
    add = {}
    for h in ref.HOSTS:
        rz = os.path.join(OUT, "raw56", f"{h}_R_lin.npz")
        nz = os.path.join(OUT, "raw56", f"{h}_N_lin.npz")
        az = os.path.join(EVAL, f"{h}_A_lin.npz")
        mz = os.path.join(EVAL, f"{h}_M_lin.npz")
        if not all(os.path.exists(p) for p in (rz, nz, az, mz)):
            continue
        R, N, Az, M = (np.load(p) for p in (rz, nz, az, mz))
        rows = {}
        for k in sorted(set(f.split("_")[0] for f in R.files if f.endswith("_raw"))):
            if f"{k}_1_raw" not in R or f"{k}_1_raw" not in N:
                continue
            a = Az[f"{k}_1_raw"].astype(np.float64)
            m = M[f"{k}_1_raw"].astype(np.float64)
            re = R[f"{k}_1_raw"].astype(np.float64)
            ne = N[f"{k}_1_raw"].astype(np.float64)
            lhs, rhs = a + ne, m + re
            rows[k] = {"rel_l1": float(np.abs(lhs - rhs).mean() / max(lhs.mean(), 1e-30)),
                       "abs_mean": float(np.abs(lhs - rhs).mean()),
                       "max": float(np.abs(lhs - rhs).max()),
                       "M_minus_A_rel": float(np.abs(m - a).mean() / max(a.mean(), 1e-30)),
                       "frac_M_ne_A": float((np.abs(m - a).max(-1) > 1e-6).mean())}
        add[h] = rows
    rep["additivity"] = add
    json.dump(rep, open(os.path.join(OUT, "analysis56.json"), "w"), indent=1)

    for h, hp in rep["hosts"].items():
        print("==", h)
        for t in hp["tags"]:
            a = hp["absolute"][t]
            print(f"  {t}: psnr {a['psnr']:.4f} fg {a['fg_srgb_psnr']:.4f} "
                  f"mae {a['fg_srgb_mae']:.5f} ssim {a['ssim']:.5f} "
                  f"lpips {a['lpips']:.5f} raw_fg {a['fg_srgb_psnr_raw']:.4f}")
        for k, v in hp["paired"].items():
            print(f"  {k}: {v['mean']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"seeds {v['per_seed'][0]:+.4f}/{v['per_seed'][1]:+.4f} "
                  f"{v['wins']}/{16 - v['wins']} groups {[round(g,3) for g in v['group_means']]} "
                  f"raw {v['raw_fg']:+.4f} key { {k2: round(x,2) for k2,x in v['key'].items()} }")
        for k, v in hp.items():
            if k.startswith("factorial"):
                print(" ", k, {n: round(v[n]["mean"], 4) for n in ("spatial", "level", "interaction")})
    print("additivity", json.dumps(add, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
