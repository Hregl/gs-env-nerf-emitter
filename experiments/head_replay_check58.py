"""§5.8 same-protocol replay check: new A256/O256 vs the §5.7 records.

Compares per frame/seed the six official metrics and the un-denoised raw
linear images (all pixels and foreground).  Targets: |dPSNR| <= 1e-4 dB and
raw rel L1 <= 1e-4.  Writes results/head_sampling_58/replay58.json.
"""
import json
import os

import cv2
import numpy as np

ROOT = r"D:/projPaperNew"
OLD = ROOT + "/results/head_cross_57/eval"
NEW = ROOT + "/results/head_sampling_58/eval"
MASK = ROOT + "/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated/masks"
FRAMES = ["0004", "0066", "0104", "0166"]
SEEDS = ["1", "1001"]
METRICS = ["psnr", "fg_srgb_psnr", "fg_srgb_psnr_raw", "fg_srgb_mae",
           "ssim", "lpips"]


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def main():
    out = {"frames": FRAMES, "seeds": SEEDS, "rows": [], "summary": {}}
    worst = {m: 0.0 for m in METRICS + ["raw_rel_l1", "raw_fg_rel_l1"]}
    for host in ("gs", "nerf"):
        for tag, oldtag in (("A256", "A"), ("O256", "O")):
            oj = json.load(open(f"{OLD}/{host}_{oldtag}.json"))
            nj = json.load(open(f"{NEW}/{host}_{tag}.json"))
            olin = dict(np.load(f"{OLD}/{host}_{oldtag}_lin.npz"))
            nlin = dict(np.load(f"{NEW}/{host}_{tag}_lin.npz"))
            for stem in FRAMES:
                m = cv2.imread(f"{MASK}/{stem}.png", cv2.IMREAD_GRAYSCALE) > 127
                for seed in SEEDS:
                    o = oj["frames"][stem]["seeds"][seed]
                    n = nj["frames"][stem]["seeds"][seed]
                    row = {"host": host, "tag": tag, "frame": stem,
                           "seed": seed, "delta": {}}
                    for k in METRICS:
                        if k in o and k in n:
                            d = float(n[k]) - float(o[k])
                            row["delta"][k] = d
                            worst[k] = max(worst[k], abs(d))
                    oa = olin[f"{stem}_{seed}_raw"].astype(np.float64)
                    na = nlin[f"{stem}_{seed}_raw"].astype(np.float64)
                    row["raw_rel_l1"] = rel_l1(na, oa)
                    row["raw_fg_rel_l1"] = rel_l1(na[m], oa[m])
                    row["raw_maxabs"] = float(np.abs(na - oa).max())
                    worst["raw_rel_l1"] = max(worst["raw_rel_l1"],
                                              row["raw_rel_l1"])
                    worst["raw_fg_rel_l1"] = max(worst["raw_fg_rel_l1"],
                                                 row["raw_fg_rel_l1"])
                    out["rows"].append(row)
                    print(f"{host:4s} {tag} {stem} s{seed:>4s} "
                          f"dPSNR {row['delta'].get('psnr', 0):+.3e} "
                          f"raw {row['raw_rel_l1']:.2e} "
                          f"fg {row['raw_fg_rel_l1']:.2e} "
                          f"max {row['raw_maxabs']:.2e}")
    out["summary"] = {"max_abs": worst,
                      "n": len(out["rows"]),
                      "pass_psnr": worst["psnr"] <= 1e-4,
                      "pass_raw": worst["raw_rel_l1"] <= 1e-4,
                      "pass_raw_fg": worst["raw_fg_rel_l1"] <= 1e-4}
    os.makedirs(os.path.dirname(NEW), exist_ok=True)
    json.dump(out, open(f"{NEW}/../replay58.json", "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
