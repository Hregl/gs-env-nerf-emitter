"""Post-lock runner for head_analyze512.py.

The locked analyze script's validation_summary() assumed an older verify512
schema (nested cross keys not written by head_verify512.py).  This wrapper
leaves the locked script untouched and replaces only validation_summary() with
an extractor matching the actual verify512_{host}.json / fastcheck512_{host}.json
schemas, then calls the locked main().
"""
import os
import sys

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_12", ROOT + "/tools",
           ROOT + "/Head_5_9/Head_5_9", ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import head_analyze512 as A  # noqa: E402


def validation_summary():
    out = {"hosts": {}, "checks": {}}
    for h in A.HOSTS:
        p = os.path.join(A.OUT, f"validation/verify512_{h}.json")
        if not os.path.exists(p):
            out["hosts"][h] = {"missing": True}
            out["checks"][h] = False
            continue
        v = A.rd(p)
        rec = {"all_ok": v.get("all_ok"), "frames": v.get("frames"),
               "elapsed_s": v.get("elapsed_s"), "compare_uncached":
                   v.get("compare_uncached"), "per_frame": {},
               "mode_checks_all": {}}
        mode_checks = {}
        for f, fr in v["records"].items():
            rec["per_frame"][f] = {
                "all_ok": fr.get("all_ok"),
                "checks": fr.get("checks"),
                "cross": fr.get("cross"),
                "uncached": fr.get("uncached"),
                "uncached_bitwise_all": fr.get("uncached_bitwise_all"),
            }
            for m, md in fr.get("modes", {}).items():
                film = md.get("film_recon") or {}
                rel = film.get("rel_l1_full")
                mode_checks.setdefault(m, []).append({
                    "film_recon_ok": bool(rel is not None and rel <= 1e-4),
                    "selection_exact": bool(md.get("selection_exact")),
                    "T_equal": bool(md.get("T_equal_J")),
                    "labels_equal": bool(md.get("labels_equal_J")),
                    "counts_equal": bool(md.get("counts_equal_J")),
                })
        rec["mode_checks_all"] = {
            m: bool(all(all(x.values()) for x in lst))
            for m, lst in mode_checks.items()}
        out["hosts"][h] = rec
        out["checks"][h] = bool(
            v.get("all_ok") and all(rec["mode_checks_all"].values()))
        pu = os.path.join(A.OUT, f"validation/verify512_{h}_uncached.json")
        if os.path.exists(pu):
            vu = A.rd(pu)
            rec["uncached_run"] = {
                "all_ok": vu.get("all_ok"),
                "checks": {ff: vu["records"][ff].get("checks")
                           for ff in vu["records"]}}
        fp = os.path.join(A.OUT, f"validation/fastcheck512_{h}.json")
        if os.path.exists(fp):
            fv = A.rd(fp)
            rec["fastcheck"] = {
                "all_ok": fv.get("all_ok"),
                "checks": {f: r.get("checks")
                           for f, r in fv.get("records", {}).items()},
                "mask": {f: r.get("mask")
                         for f, r in fv.get("records", {}).items()},
                "modes": {
                    f: {m: {k: md.get(k) for k in (
                        "raw_rel_l1", "raw_max_abs", "raw_bitwise",
                        "diag_equal", "partition_equal", "selected_equal",
                        "source_rows_equal", "source_calls_equal")}
                        for m, md in r.get("modes", {}).items()}
                    for f, r in fv.get("records", {}).items()},
            }
            out["checks"][f"fastcheck_{h}"] = bool(fv.get("all_ok"))
        else:
            out["checks"][f"fastcheck_{h}"] = False
    return out


A.validation_summary = validation_summary

if __name__ == "__main__":
    A.main()
