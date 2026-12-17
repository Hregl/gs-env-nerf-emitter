"""§5.10 cache equivalence validation: uncached native queries vs formal cached
eval on frames 0004,0104,0128,0166 seed 1 for the six mixed modes, both hosts.

Gates per host/tag/frame:
  raw rel L1 <= 1e-4, official PSNR diff <= 0.001 dB, LPIPS diff <= 1e-5,
  selected source rows equal, regions equal, batch-0 fingerprints equal.
"""
import json
import os
import sys

import numpy as np

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_coverage_510"
FORMAL = NEW + "/eval"
UNC = NEW + "/validation_uncached"
TAGS = ["M256", "ME256", "MC256", "JE256", "JC256", "JEC256"]
FRAMES = ["0004", "0104", "0128", "0166"]
SEED = 1
FP_FIELDS = ["active_sha16", "p_sha16", "wi_sha16", "valid_sha16", "map_sha16",
             "strategy_sha16", "pre_T_sha16", "gw_sha16", "camera_idx",
             "W_sha16", "scale", "pos_sha16", "n_obj", "n_inside", "n_E", "n_C"]


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def main():
    rep = {"frames": FRAMES, "seed": SEED, "tags": TAGS, "hosts": {}, "checks": {}}
    for h in ("gs", "nerf"):
        rep["hosts"][h] = {}
        for tag in TAGS:
            fp = os.path.join(FORMAL, f"{h}_{tag}.json")
            up = os.path.join(UNC, f"{h}_{tag}.json")
            if not os.path.exists(fp) or not os.path.exists(up):
                rep["hosts"][h][tag] = {"missing": [fp, up]}
                rep["checks"][f"{h}_{tag}"] = False
                continue
            fd = json.load(open(fp))
            ud = json.load(open(up))
            fnpz = np.load(os.path.join(FORMAL, f"{h}_{tag}_lin.npz"))
            unpz = np.load(os.path.join(UNC, f"{h}_{tag}_lin.npz"))
            rec = {"frames": {}, "raw_rel_l1_max": 0.0, "den_rel_l1_max": 0.0,
                   "psnr_diff_max_db": 0.0, "lpips_diff_max": 0.0,
                   "source_rows_equal_all": True, "regions_equal_all": True,
                   "fp_equal_all": True, "cache_hits_formal": 0,
                   "uncached_native_rows": 0}
            for stem in FRAMES:
                fr = fd["frames"][stem]["seeds"][str(SEED)]
                ur = ud["frames"][stem]["seeds"][str(SEED)]
                kraw = f"{stem}_{SEED}_raw"
                kden = f"{stem}_{SEED}_den"
                rl = rel_l1(unpz[kraw], fnpz[kraw])
                dl = rel_l1(unpz[kden], fnpz[kden])
                pdiff = abs(float(fr["psnr"]) - float(ur["psnr"]))
                ldiff = abs(float(fr["lpips"]) - float(ur["lpips"]))
                rec["raw_rel_l1_max"] = max(rec["raw_rel_l1_max"], 99.0 if rl is None else rl)
                rec["den_rel_l1_max"] = max(rec["den_rel_l1_max"], 99.0 if dl is None else dl)
                rec["psnr_diff_max_db"] = max(rec["psnr_diff_max_db"], pdiff)
                rec["lpips_diff_max"] = max(rec["lpips_diff_max"], ldiff)
                fs = fr["stats"]
                us = ur["stats"]
                sr_eq = (fs.get("source_rows") == us.get("source_rows"))
                rg_eq = (fs.get("regions") == us.get("regions"))
                fpf = (fs.get("fingerprints") or [None])[0]
                fpu = (us.get("fingerprints") or [None])[0]
                fp_eq = False
                if fpf is not None and fpu is not None:
                    fp_eq = all(fpf.get(k) == fpu.get(k) for k in FP_FIELDS)
                rec["source_rows_equal_all"] &= bool(sr_eq)
                rec["regions_equal_all"] &= bool(rg_eq)
                rec["fp_equal_all"] &= bool(fp_eq)
                rec["cache_hits_formal"] += int(fs.get("cache", {}).get("hits", 0))
                rec["uncached_native_rows"] += int(us.get("cache", {}).get(
                    "native_query_rows", 0)) + int(us.get("source_calls", {}).get("N", 0))
                rec["frames"][stem] = {
                    "raw_rel_l1": rl, "den_rel_l1": dl,
                    "raw_maxabs": float(np.abs(
                        unpz[kraw].astype(np.float64) -
                        fnpz[kraw].astype(np.float64)).max()),
                    "psnr_diff_db": pdiff, "lpips_diff": ldiff,
                    "source_rows_equal": bool(sr_eq),
                    "regions_equal": bool(rg_eq),
                    "fp_equal": bool(fp_eq),
                    "formal_source_rows": fs.get("source_rows"),
                    "uncached_source_rows": us.get("source_rows"),
                    "formal_cache": fs.get("cache"),
                    "uncached_cache": us.get("cache")}
            gates = {
                "raw_rel_l1_le_1e4": bool(rec["raw_rel_l1_max"] <= 1e-4),
                "psnr_diff_le_0p001": bool(rec["psnr_diff_max_db"] <= 0.001),
                "lpips_diff_le_1e5": bool(rec["lpips_diff_max"] <= 1e-5),
                "source_rows_equal": bool(rec["source_rows_equal_all"]),
                "regions_equal": bool(rec["regions_equal_all"]),
                "fingerprints_equal": bool(rec["fp_equal_all"]),
            }
            rec["gates"] = gates
            rep["hosts"][h][tag] = rec
            rep["checks"][f"{h}_{tag}"] = bool(all(gates.values()))
            print(f"[validate510] {h} {tag}: raw {rec['raw_rel_l1_max']:.2e} "
                  f"psnr {rec['psnr_diff_max_db']:.2e} lpips {rec['lpips_diff_max']:.2e} "
                  f"fp {rec['fp_equal_all']} sr {rec['source_rows_equal_all']} "
                  f"ok {all(gates.values())}", flush=True)
    rep["all_ok"] = bool(all(rep["checks"].values()))
    with open(os.path.join(NEW, "validation510.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print("[validate510] all_ok", rep["all_ok"])


if __name__ == "__main__":
    main()
