"""Assemble the paired-reconstruction table: common init / NeRF light / GS light.

Reads results/geometry_pair.json, results/eval_paired.json and the relight
metric.json files; writes results/head_pair_table.json.
"""
import json
import os

ROOT = os.environ.get(
    "PAIR_EVAL_ROOT",
    r"D:/projPaperNew/third_party/nerf-emitter-main/results/head_eval")
GEO = os.environ.get("PAIR_GEOM_JSON",
                     r"D:/projPaperNew/results/geometry_pair.json")
EVAL = os.environ.get("PAIR_EVAL_JSON",
                      r"D:/projPaperNew/results/eval_paired.json")
OUT = os.environ.get("PAIR_TABLE_JSON",
                     r"D:/projPaperNew/results/head_pair_table.json")
ENVS = ("ballroom", "cathedral_prerotate", "lythwood")
# The §2.35 run used tags pair_{nerf,gs}_s{0,120,240}; the annealed rerun uses
# pair_anneal_{nerf,gs}_s{0,120,239}.
PREFIX = os.environ.get("PAIR_TAG_PREFIX", "pair")
LAST = os.environ.get("PAIR_LAST_TAG", "240")
ROWS = {"common_init": (f"{PREFIX}_nerf_s0", "nerf_s0"),
        "nerf_light": (f"{PREFIX}_nerf_s{LAST}", f"nerf_s{LAST}"),
        "gs_light": (f"{PREFIX}_gs_s{LAST}", f"gs_s{LAST}")}
GS_INIT_TAG = f"{PREFIX}_gs_s0"


def main():
    geo = json.load(open(GEO))
    ev = json.load(open(EVAL))
    out = {}
    for name, (tag, gtag) in ROWS.items():
        row = {"tag": tag, "checkpoint": gtag,
               "chamfer_to_v3": geo[gtag]["to_v3"]["mean"],
               "chamfer_to_hull": geo[gtag]["to_hull"]["mean"],
               "heldout_fg_psnr": ev[tag]["psnr_fg"],
               "heldout_full_psnr": ev[tag]["psnr"]}
        row["heldout_fg_other_light"] = (ev[GS_INIT_TAG]["psnr_fg"]
                                         if name in ("common_init", "gs_light") else None)
        row["relight"] = {}
        for e in ENVS:
            p = os.path.join(ROOT, f"{tag}_{e}", "metric.json")
            if os.path.exists(p):
                row["relight"][e] = json.load(open(p))["results"]["psnr"]
        out[name] = row
    # deltas vs the common init
    base = out["common_init"]
    init_same_light = {"nerf_light": base["heldout_fg_psnr"],
                       "gs_light": out["common_init"]["heldout_fg_other_light"]}
    for name in ("nerf_light", "gs_light"):
        r = out[name]
        r["d_chamfer_v3"] = r["chamfer_to_v3"] - base["chamfer_to_v3"]
        r["d_chamfer_hull"] = r["chamfer_to_hull"] - base["chamfer_to_hull"]
        r["d_heldout_fg"] = r["heldout_fg_psnr"] - init_same_light[name]
        r["heldout_same_light_init"] = init_same_light[name]
        r["d_relight"] = {e: r["relight"][e] - base["relight"][e]
                          for e in ENVS if e in r["relight"] and e in base["relight"]}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
