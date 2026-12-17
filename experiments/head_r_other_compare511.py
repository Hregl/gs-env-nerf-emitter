"""Quantify the native R_other isolation renders for pre-registered rule 1."""
import json
import os
import numpy as np

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_partition_511"
HOSTS = ["gs", "nerf"]
SEEDS = [1, 1001]
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else 0.0


def main():
    out = {"hosts": {}, "rule": "R_other isolation native renders (tag JR256 "
           "with selector restricted to R_other rows vs formal J256)"}
    for h in HOSTS:
        fJ = json.load(open(os.path.join(NEW, "eval", f"{h}_J256.json"), encoding="utf-8"))
        fJR = json.load(open(os.path.join(NEW, "eval", f"{h}_JR256.json"), encoding="utf-8"))
        iso = json.load(open(os.path.join(NEW, "rother_iso", h, f"{h}_JR256.json"),
                             encoding="utf-8"))
        zJ = np.load(os.path.join(NEW, "eval", f"{h}_J256_lin.npz"))
        zI = np.load(os.path.join(NEW, "rother_iso", h, f"{h}_JR256_lin.npz"))
        affected = []
        for f in FRAMES:
            for s in SEEDS:
                row = (fJR["frames"][f]["seeds"][str(s)].get("stats", {})
                       .get("path_stats", {}).get("rows", {}).get("R_other", {}))
                if int(row.get("n", 0)) > 0:
                    affected.append((f, s))
        sum_p = sum_m = sum_l = 0.0
        max_p = max_m = max_l = 0.0
        pairs = {}
        for f, fr in iso["frames"].items():
            for sk, u in fr["seeds"].items():
                s = int(sk)
                jj = fJ["frames"][f]["seeds"][sk]
                raw_rel = rel_l1(zI[f"{f}_{s}_raw"], zJ[f"{f}_{s}_raw"])
                den_rel = rel_l1(zI[f"{f}_{s}_den"], zJ[f"{f}_{s}_den"])
                dp = float(u["psnr"] - jj["psnr"])
                dm = float(u["fg_srgb_mae"] - jj["fg_srgb_mae"])
                dl = float(u["lpips"] - jj["lpips"])
                is_aff = (f, s) in affected
                pairs[f"{f}_{s}"] = {
                    "affected": is_aff, "delta_psnr_db": dp,
                    "delta_fg_srgb_mae": dm, "delta_lpips": dl,
                    "raw_rel_l1_vs_J": raw_rel, "den_rel_l1_vs_J": den_rel}
                if is_aff:
                    sum_p += dp
                    sum_m += dm
                    sum_l += dl
                    max_p = max(max_p, abs(dp))
                    max_m = max(max_m, abs(dm))
                    max_l = max(max_l, abs(dl))
                else:
                    if raw_rel > 1e-6 or den_rel > 1e-6:
                        raise RuntimeError(("unaffected pair changed", h, f, s, raw_rel, den_rel))
        n_total = len(FRAMES) * len(SEEDS)
        dp_mean = sum_p / n_total
        dm_mean = sum_m / n_total
        dl_mean = sum_l / n_total
        # formal H(R) dominance margin from decisions when present
        dec = {}
        if os.path.exists(os.path.join(NEW, "decisions511.json")):
            dec = json.load(open(os.path.join(NEW, "decisions511.json"), encoding="utf-8"))
        out["hosts"][h] = {
            "affected_pairs": [f"{f}_{s}" for f, s in affected],
            "n_affected_pairs": len(affected),
            "n_rendered_pairs": len(pairs),
            "pairs": pairs,
            "protocol_psnr_delta_db": dp_mean,
            "abs_protocol_psnr_impact_db": abs(dp_mean),
            "max_abs_image_psnr_delta_db": max_p,
            "protocol_fg_srgb_mae_delta": dm_mean,
            "protocol_lpips_delta": dl_mean,
            "max_abs_image_fg_srgb_mae_delta": max_m,
            "max_abs_image_lpips_delta": max_l,
            "unaffected_raw_den_identical": True,
        }
    impacts = [out["hosts"][h]["abs_protocol_psnr_impact_db"] for h in HOSTS]
    out["both_hosts_abs_psnr_lt_0p05"] = bool(all(v < 0.05 for v in impacts))
    # conservative host-contrast change bound from per-host protocol pSNR shifts
    dh = (out["hosts"]["nerf"]["protocol_psnr_delta_db"] -
          out["hosts"]["gs"]["protocol_psnr_delta_db"])
    out["host_contrast_R_other_shift_bound_db"] = float(dh)
    out["abs_host_contrast_shift_bound_db"] = float(abs(dh))
    out["shell_attribution_allowed"] = bool(out["both_hosts_abs_psnr_lt_0p05"])
    with open(os.path.join(NEW, "rother_iso.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[rother_iso]", json.dumps({h: {k: v for k, v in out["hosts"][h].items()
                                          if k != "pairs"} for h in HOSTS}, indent=1))
    print("[rother_iso] both_hosts_abs_lt_0p05", out["both_hosts_abs_psnr_lt_0p05"],
          "dh_bound", dh, flush=True)


if __name__ == "__main__":
    main()
