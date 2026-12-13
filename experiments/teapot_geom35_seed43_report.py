"""§3.5 seed-43 summary: the two comparisons separately.

1. estimated radiance vs same-geometry GT-map radiance (geomest_s43 - geomgt_s43)
2. GS main arm vs the same-protocol 24-update NeRF arm at seed 43
   (mappair_shared_nerf_s43), with the seed-42 references printed alongside.

Usage: python experiments/teapot_geom35_seed43_report.py
"""
import json
import os
import re

import numpy as np
import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
ARMS = {
    "geom_est_s43": "teapot-unirough-0.2_bedroom_v2_brightcal_geomest_s43",
    "geom_gt_s43": "teapot-unirough-0.2_bedroom_v2_brightcal_geomgt_s43",
    "nerf_s43": "teapot-unirough-0.2_bedroom_v2_mappair_shared_nerf_s43",
    # seed-42 references
    "geom_est_s42": "teapot-unirough-0.2_bedroom_v2_brightcal_geomest",
    "geom_gt_s42": "teapot-unirough-0.2_bedroom_v2_brightcal_geomgt",
    "nerf_s42": "teapot-unirough-0.2_bedroom_v2_mappair_shared_nerf",
}
OUT = r"D:/projPaperNew/results/teapot_geom_from_images"
RUN_LOG = r"D:/projPaperNew/tools/brightcal_geom35_seed43_run.log"


def read_arm(exp):
    out = os.path.join(REPO, "outputs/synthetic", exp, "sdf-nerfacto/v1")
    res = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1")
    r = {"exp": exp}
    for e in ENVS:
        f = os.path.join(res, e, "metric.json")
        r[e] = json.load(open(f))["results"]["psnr"] if os.path.exists(f) else None
    f = os.path.join(res, "novel_metric64.json")
    r["novel"] = json.load(open(f))["results"]["psnr"] if os.path.exists(f) else None
    vals = [r[e] for e in ENVS]
    r["relight_mean"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    cks = os.path.join(out, "nerfstudio_models")
    r["ckpt"] = None
    if os.path.isdir(cks):
        fs = [x for x in os.listdir(cks) if x.endswith(".ckpt")]
        if fs:
            r["ckpt"] = os.path.join(cks, sorted(fs)[-1])
    r["rough"] = None
    if r["ckpt"]:
        d = torch.load(r["ckpt"], map_location="cpu", weights_only=False)["pipeline"]
        r["rough"] = float(d["principled-bsdf.roughness.volume.data"].numpy().reshape(-1)[0])
    return r


def parse_walls(log):
    txt = open(log, encoding="utf-8", errors="ignore").read() if os.path.exists(log) else ""
    tr = [int(x) for x in re.findall(r"train exit=0 wall=(\d+)s", txt)]
    tot = [int(x) for x in re.findall(r"total wall=(\d+)s", txt)]
    return [{"train_s": a, "total_s": b} for a, b in zip(tr, tot)]


def main():
    R = {k: read_arm(v) for k, v in ARMS.items()}
    W = parse_walls(RUN_LOG)
    print(f"{'arm':24s} {'lyth':>7s} {'ball':>7s} {'cath':>7s} {'mean':>7s} {'novel':>7s} {'rough':>7s}")
    for k in ("geom_est_s43", "geom_gt_s43", "nerf_s43",
              "geom_est_s42", "geom_gt_s42", "nerf_s42"):
        r = R[k]
        rough = f"{r['rough']:.4f}" if r["rough"] is not None else "-"
        vals = [r[e] for e in ENVS]
        if any(v is None for v in vals) or r["relight_mean"] is None:
            print(f"{k:24s} (missing)")
            continue
        print(f"{k:24s} {r['lythwood']:7.3f} {r['ballroom']:7.3f} {r['cathedral_prerotate']:7.3f} "
              f"{r['relight_mean']:7.3f} {r['novel']:7.3f} {rough:>7s}")
    if W:
        print("walls:", W)
    d1 = {m: (R['geom_est_s43'][m] - R['geom_gt_s43'][m]) for m in (*ENVS, "relight_mean", "novel")}
    d2 = {m: (R['geom_est_s43'][m] - R['nerf_s43'][m]) for m in (*ENVS, "relight_mean", "novel")}
    print("\n(1) estimated - same-geometry GT (seed 43):", {k: round(v, 3) for k, v in d1.items()})
    print("(2) GS main - NeRF (seed 43):", {k: round(v, 3) if v is not None else None for k, v in d2.items()})
    rep = {k: {m: R[k][m] for m in ("exp", *ENVS, "relight_mean", "novel", "rough")} for k in R}
    rep["delta_est_minus_gt_s43"] = d1
    rep["delta_gs_minus_nerf_s43"] = d2
    rep["walls"] = W
    json.dump(rep, open(os.path.join(OUT, "seed43_summary.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "seed43_summary.json"))


if __name__ == "__main__":
    main()
