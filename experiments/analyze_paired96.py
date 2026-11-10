"""Assemble the 96-step paired trend table (GS environment vs NeRF environment).

Reads:
  results/eval_paired.json                      held-out PSNR tags
  results/head_eval/<group>_s<step>_<env>/metric.json   relight metrics
  results/geometry_paired.json                  SDF/albedo drift vs v3

Writes results/head_paired96.json.
"""
import json
import os

ROOT = r"D:/projPaperNew/third_party/nerf-emitter-main/results"
EVAL = r"D:/projPaperNew/results/eval_paired.json"
ENVS = ("ballroom", "cathedral_prerotate", "lythwood")
STEPS = (10, 32, 64, 96)
V3 = {"heldout_fg": None, "relight": {"ballroom": 32.653,
                                      "cathedral_prerotate": 31.855,
                                      "lythwood": 31.180}}


def main():
    ev = json.load(open(EVAL))
    V3["heldout_fg"] = ev["gs_v3"]["psnr_fg"]
    out = {"v3": {"heldout_fg": V3["heldout_fg"],
                  "heldout_fg_nerf": ev["nerf_v3"]["psnr_fg"],
                  "relight": V3["relight"]},
           "steps": {}, "protocol": {
               "heldout": "20 original eval frames, 64x64, spp1, GT mask>128, tonemap x/(1+x)",
               "relight": "20 relit GT frames per env, 512x512, spp8, GT envmap, no GS env",
               "geometry": "SDF/albedo volume drift vs v3 (256^3 grid)"}}
    for s in STEPS:
        row = {"gs": {}, "nerf": {}}
        for g in ("gs96c", "nerf96c"):
            tag = f"{g}_s{s}"
            row[g.split("96")[0]]["heldout_fg"] = ev[tag]["psnr_fg"]
            row[g.split("96")[0]]["relight"] = {}
            for e in ENVS:
                p = os.path.join(ROOT, "head_eval", f"{tag}_{e}", "metric.json")
                if os.path.exists(p):
                    row[g.split("96")[0]]["relight"][e] = json.load(open(p))["results"]["psnr"]
        row["d_heldout_gs_vs_v3"] = row["gs"]["heldout_fg"] - V3["heldout_fg"]
        row["d_heldout_nerf_vs_v3"] = row["nerf"]["heldout_fg"] - ev["nerf_v3"]["psnr_fg"]
        row["gap_nerf_minus_gs"] = row["nerf"]["heldout_fg"] - row["gs"]["heldout_fg"]
        row["d_relight_gs_vs_v3"] = {e: row["gs"]["relight"][e] - V3["relight"][e]
                                     for e in ENVS if e in row["gs"]["relight"]}
        row["d_relight_gs_vs_nerf"] = {e: row["gs"]["relight"][e] - row["nerf"]["relight"][e]
                                       for e in ENVS if e in row["gs"]["relight"]}
        out["steps"][s] = row
    out["geometry"] = json.load(open(os.path.join(ROOT, "geometry_paired.json")))
    with open(os.path.join(ROOT, "head_paired96.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
