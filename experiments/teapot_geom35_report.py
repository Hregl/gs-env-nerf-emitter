"""§3.5 report: full training-image path (image-only geometry) vs baselines.

Rows: §3.4 GT-radiance Bm (reference), the §3.5 main arm (image-only geometry +
training-background estimated radiance), the §3.5 same-geometry GT-radiance
control, and same-stage NeRF.

Usage: python experiments/teapot_geom35_report.py
"""
import json
import os
import re
import sys

import numpy as np
import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
ARMS = {
    "Bm_ref": "teapot-unirough-0.2_bedroom_v2_brightcal_depthBm",
    "geom_est": "teapot-unirough-0.2_bedroom_v2_brightcal_geomest",
    "geom_gt": "teapot-unirough-0.2_bedroom_v2_brightcal_geomgt",
}
NERF = {"lythwood": 21.499, "ballroom": 23.545, "cathedral_prerotate": 22.389,
        "mean": 22.478, "novel": 22.264}
REF_34 = {"relight_mean": 22.280, "novel": 21.772}
GEOM_REPORT = r"D:/projPaperNew/results/teapot_geom_from_images/report.json"
EST_JSON = r"D:/projPaperNew/results/teapot_light_estimate_geom35/estimate.json"
RUN_LOG = r"D:/projPaperNew/tools/brightcal_geom35_pair_run.log"
OUT = r"D:/projPaperNew/results/teapot_geom_from_images"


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
    bm = read_arm(ARMS["Bm_ref"])
    est = read_arm(ARMS["geom_est"])
    gt = read_arm(ARMS["geom_gt"])
    walls = parse_walls(RUN_LOG)
    w_est = walls[0] if len(walls) >= 1 else {"train_s": None, "total_s": None}
    w_gt = walls[1] if len(walls) >= 2 else {"train_s": None, "total_s": None}
    geom = json.load(open(GEOM_REPORT))
    estj = json.load(open(EST_JSON))
    t_geom = geom["timing_s"]["total"]
    t_est = estj["timing_s"]["dumps_and_observed"] + estj["timing_s"]["weights"] + estj["timing_s"]["solve"]
    rows = [
        ("Bm_ref (GT radiance, §3.4)", bm, None),
        ("geom_est (main)", est, w_est),
        ("geom_gt (same geom, GT rad.)", gt, w_gt),
        ("NeRF (same stage)", {"lythwood": NERF["lythwood"], "ballroom": NERF["ballroom"],
                               "cathedral_prerotate": NERF["cathedral_prerotate"],
                               "relight_mean": NERF["mean"], "novel": NERF["novel"],
                               "rough": None}, None),
    ]
    print(f"{'arm':30s} {'lyth':>7s} {'ball':>7s} {'cath':>7s} {'mean':>7s} {'novel':>7s} "
          f"{'rough':>7s} {'train_s':>8s} {'total_s':>8s}")
    for name, r, w in rows:
        rough_s = f"{r['rough']:.4f}" if r["rough"] is not None else "-"
        train_s = str(w["train_s"]) if w and w.get("train_s") else "-"
        total_s = str(w["total_s"]) if w and w.get("total_s") else "-"
        print(f"{name:30s} {r['lythwood']:7.3f} {r['ballroom']:7.3f} {r['cathedral_prerotate']:7.3f} "
              f"{r['relight_mean']:7.3f} {r['novel']:7.3f} {rough_s:>7s} {train_s:>8s} {total_s:>8s}")
    print(f"\ngeometry build {t_geom:.1f}s; radiance estimation {t_est:.1f}s "
          f"(dump {estj['timing_s']['dumps_and_observed']:.0f} + weights {estj['timing_s']['weights']:.0f} "
          f"+ solve {estj['timing_s']['solve']:.0f})")
    if w_est.get("train_s"):
        acq = t_geom + t_est + w_est["train_s"]
        print(f"main arm: geometry + estimation + 24-update training = {acq:.0f}s; "
              f"with all evaluation = {t_geom + t_est + (w_est['total_s'] or 0):.0f}s")
    print("geometry: n_moved %d, reproj %s, hash %s" %
          (geom["n_selected"], geom["reprojection"], geom["geometry_sha256"][:16]))
    rep = {"Bm_ref": {k: bm[k] for k in ("exp", *ENVS, "relight_mean", "novel", "rough")},
           "geom_est": {k: est[k] for k in ("exp", *ENVS, "relight_mean", "novel", "rough")},
           "geom_gt": {k: gt[k] for k in ("exp", *ENVS, "relight_mean", "novel", "rough")},
           "NeRF": NERF, "ref34": REF_34,
           "wall": {"geom_s": t_geom, "est_s": t_est, "geom_est": w_est, "geom_gt": w_gt},
           "geometry": {"n_selected": geom["n_selected"], "reprojection": geom["reprojection"],
                        "sha256": geom["geometry_sha256"]}}
    json.dump(rep, open(os.path.join(OUT, "geom35_report.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "geom35_report.json"))


if __name__ == "__main__":
    main()
