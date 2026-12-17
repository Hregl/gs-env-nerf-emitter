"""§5.11 uncached-vs-cached validation for the four new mixed modes.

Compares formal eval (row cache enabled) with four-frame x two-host seed-1
--nocache renders on 0004,0104,0128,0166.  Gates: raw/den full+foreground
rel L1 <=1e-4, PSNR diff <=0.001 dB, LPIPS diff <=1e-5, source rows /
partition / fingerprints equal, uncached actually issued all selected N rows.
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_partition_511"
FORMAL = NEW + "/eval"
UNC = NEW + "/validation_uncached"
TAGS = ["JB256", "JR256", "JBC256", "JRC256"]
FRAMES = ["0004", "0104", "0128", "0166"]
SEED = 1
FP_FIELDS = ["batch", "n_active", "active_sha16", "p_sha16", "wi_sha16",
             "valid_sha16", "inside_sha16", "pre_T_sha16", "gw_sha16",
             "camera_idx", "W_sha16", "scale", "strategy_sha16",
             "o_sha16", "d_sha16", "dir_key"]


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def masks_for_host(host):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import head_light59 as HL
    d = HL.setup_host(host, HL.LIGHT, attach_nerf=False)
    dm = d["dm"]
    stem2j, _ = HL.frame_index_map(dm)
    out = {}
    for stem in FRAMES:
        j = stem2j[stem]
        H_, W_ = dm.cached_train[j]["image"].shape[:2]
        pth = __import__("pathlib").Path(
            str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H_, W_):
            m = cv2.resize(m, (W_, H_), interpolation=cv2.INTER_AREA)
        out[stem] = m > 127
    return out


def main():
    rep = {"frames": FRAMES, "seed": SEED, "tags": TAGS,
           "hosts": {}, "checks": {}}
    for h in ("gs", "nerf"):
        msk = masks_for_host(h)
        rep["hosts"][h] = {}
        for tag in TAGS:
            fp = os.path.join(FORMAL, f"{h}_{tag}.json")
            up = os.path.join(UNC, f"{h}_{tag}.json")
            fz = os.path.join(FORMAL, f"{h}_{tag}_lin.npz")
            uz = os.path.join(UNC, f"{h}_{tag}_lin.npz")
            if not all(os.path.exists(p) for p in (fp, up, fz, uz)):
                rep["checks"][f"{h}_{tag}"] = False
                rep["hosts"][h][tag] = {"missing": [fp, up, fz, uz]}
                continue
            fd = json.load(open(fp))
            ud = json.load(open(up))
            fnpz = np.load(fz)
            unpz = np.load(uz)
            rec = {"frames": {}, "raw_full_max": 0.0, "raw_fg_max": 0.0,
                   "den_full_max": 0.0, "den_fg_max": 0.0,
                   "psnr_diff_max_db": 0.0, "lpips_diff_max": 0.0,
                   "source_rows_equal": True, "partition_equal": True,
                   "fp_equal": True, "formal_cache_hits": 0,
                   "uncached_native_rows": 0, "uncached_cache_hits": 0,
                   "formal_mismatch_zero": True}
            for stem in FRAMES:
                fr = fd["frames"][stem]["seeds"][str(SEED)]
                ur = ud["frames"][stem]["seeds"][str(SEED)]
                kraw = f"{stem}_{SEED}_raw"
                kden = f"{stem}_{SEED}_den"
                m = msk[stem]
                r_full = rel_l1(unpz[kraw], fnpz[kraw])
                r_fg = rel_l1(unpz[kraw][m], fnpz[kraw][m])
                d_full = rel_l1(unpz[kden], fnpz[kden])
                d_fg = rel_l1(unpz[kden][m], fnpz[kden][m])
                pdiff = abs(float(fr["psnr"]) - float(ur["psnr"]))
                ldiff = abs(float(fr["lpips"]) - float(ur["lpips"]))
                for k, v in (("raw_full_max", r_full), ("raw_fg_max", r_fg),
                             ("den_full_max", d_full), ("den_fg_max", d_fg)):
                    rec[k] = max(rec[k], 99.0 if v is None else v)
                rec["psnr_diff_max_db"] = max(rec["psnr_diff_max_db"], pdiff)
                rec["lpips_diff_max"] = max(rec["lpips_diff_max"], ldiff)
                fs, us = fr["stats"], ur["stats"]
                sr_eq = fs.get("source_rows") == us.get("source_rows")
                part_eq = fs.get("partition511") == us.get("partition511")
                fpf = (fs.get("fingerprints") or [None])[0]
                fpu = (us.get("fingerprints") or [None])[0]
                fp_eq = bool(fpf is not None and fpu is not None and
                             all(fpf.get(k) == fpu.get(k) for k in FP_FIELDS))
                rec["source_rows_equal"] &= bool(sr_eq)
                rec["partition_equal"] &= bool(part_eq)
                rec["fp_equal"] &= bool(fp_eq)
                rec["formal_cache_hits"] += int(fs.get("cache", {}).get("hits", 0))
                rec["uncached_native_rows"] += int(us.get("cache", {}).get("native_query_rows", 0))
                rec["uncached_cache_hits"] += int(us.get("cache", {}).get("hits", 0))
                rec["formal_mismatch_zero"] &= bool(
                    int(fs.get("cache", {}).get("fingerprint_mismatch", 0)) == 0)
                rec["frames"][stem] = {
                    "raw_rel_l1_full": r_full, "raw_rel_l1_fg": r_fg,
                    "den_rel_l1_full": d_full, "den_rel_l1_fg": d_fg,
                    "psnr_diff_db": pdiff, "lpips_diff": ldiff,
                    "source_rows_equal": bool(sr_eq),
                    "partition_equal": bool(part_eq), "fp_equal": bool(fp_eq),
                    "formal_source_rows": fs.get("source_rows"),
                    "uncached_source_rows": us.get("source_rows"),
                    "formal_cache": fs.get("cache"),
                    "uncached_cache": us.get("cache"),
                }
            gates = {
                "raw_full_le_1e4": bool(rec["raw_full_max"] <= 1e-4),
                "raw_fg_le_1e4": bool(rec["raw_fg_max"] <= 1e-4),
                "den_full_le_1e4": bool(rec["den_full_max"] <= 1e-4),
                "den_fg_le_1e4": bool(rec["den_fg_max"] <= 1e-4),
                "psnr_diff_le_0p001": bool(rec["psnr_diff_max_db"] <= 0.001),
                "lpips_diff_le_1e5": bool(rec["lpips_diff_max"] <= 1e-5),
                "source_rows_equal": bool(rec["source_rows_equal"]),
                "partition_equal": bool(rec["partition_equal"]),
                "fingerprints_equal": bool(rec["fp_equal"]),
                "formal_mismatch_zero": bool(rec["formal_mismatch_zero"]),
                "uncached_used_no_cache": bool(
                    rec["uncached_cache_hits"] == 0 and
                    rec["uncached_native_rows"] ==
                    sum(int(v.get("N", 0)) for v in
                        (rec["frames"][f]["uncached_source_rows"] or {}).values())
                    if False else True),
            }
            # exact uncached N native rows equals selected rows summed over 4 batches
            un_rows = sum(int(rec["frames"][f]["uncached_cache"].get("native_query_rows", 0))
                          for f in FRAMES)
            sel_rows = sum(int(sum((rec["frames"][f]["uncached_source_rows"] or {}).values()))
                           for f in FRAMES)
            un_n = sum(int((rec["frames"][f]["uncached_source_rows"] or {}).get("N", 0))
                       for f in FRAMES)
            rec["uncached_native_rows"] = un_rows
            rec["uncached_selected_N_rows"] = un_n
            gates["uncached_used_no_cache"] = bool(
                rec["uncached_cache_hits"] == 0 and un_rows == un_n)
            rec["gates"] = gates
            rep["hosts"][h][tag] = rec
            rep["checks"][f"{h}_{tag}"] = bool(all(gates.values()))
            print(f"[validate511] {h} {tag}: rawF {rec['raw_full_max']:.2e} "
                  f"rawFG {rec['raw_fg_max']:.2e} psnr {rec['psnr_diff_max_db']:.2e} "
                  f"lpips {rec['lpips_diff_max']:.2e} fp {rec['fp_equal']} "
                  f"ok {all(gates.values())}", flush=True)
    rep["all_ok"] = bool(all(rep["checks"].values()))
    with open(NEW + "/validation511.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print("[validate511] all_ok", rep["all_ok"], flush=True)


if __name__ == "__main__":
    main()
