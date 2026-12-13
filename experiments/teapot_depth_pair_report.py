"""§3.3 paired report: A (fixed radius, g=1) vs Bm (depth-localised, matched).

Reads the two training arms' relight metrics (lythwood/ballroom/cathedral),
the official 20-frame novel metric (effective 64 spp), and the roughness /
base-colour band mean from the final checkpoints.  Prints the main table
(relight Bm-A per environment and the mean) and the secondary table.

Usage: python experiments/teapot_depth_pair_report.py [suffix]
`suffix` is '' for seed 42 or '_s43' for the seed-43 replication.
"""
import json
import os
import sys

import numpy as np
import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""
ARMS = {
    "A": "teapot-unirough-0.2_bedroom_v2_brightcal_g1" + SUFFIX,
    "Bm": "teapot-unirough-0.2_bedroom_v2_brightcal_depthBm" + SUFFIX,
}
OUT = r"D:/projPaperNew/results/teapot_depth_pair"


def arm_dirs(exp):
    out = os.path.join(REPO, "outputs/synthetic", exp, "sdf-nerfacto/v1")
    res = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1")
    return out, res


def read_arm(exp):
    out, res = arm_dirs(exp)
    r = {"exp": exp}
    for e in ENVS:
        f = os.path.join(res, e, "metric.json")
        r[e] = json.load(open(f))["results"]["psnr"] if os.path.exists(f) else None
    f = os.path.join(res, "novel_metric64.json")
    r["novel"] = json.load(open(f))["results"]["psnr"] if os.path.exists(f) else None
    cks = os.path.join(out, "nerfstudio_models")
    ck = None
    if os.path.isdir(cks):
        files = [x for x in os.listdir(cks) if x.endswith(".ckpt")]
        if files:
            ck = os.path.join(cks, sorted(files)[-1])
    r["ckpt"] = ck
    r["rough"], r["alb"] = None, None
    if ck is not None:
        d = torch.load(ck, map_location="cpu", weights_only=False)["pipeline"]
        r["rough"] = float(d["principled-bsdf.roughness.volume.data"].numpy().reshape(-1)[0])
        sdf = d["SamplingIntegrator.sdf.data"].numpy()[..., 0]
        alb = d["principled-bsdf.base_color.volume.data"].numpy()
        r["alb"] = [float(x) for x in alb[np.abs(sdf) < 0.02].mean(0)]
    vals = [r[e] for e in ENVS]
    r["relight_mean"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    return r


def main():
    A = read_arm(ARMS["A"]); B = read_arm(ARMS["Bm"])
    print(f"arm A  {A['exp']}\narm Bm {B['exp']}\n")
    print(f"{'env':16s} {'A':>8s} {'Bm':>8s} {'Bm-A':>8s}")
    for e in ENVS:
        if A[e] is not None and B[e] is not None:
            print(f"{e:16s} {A[e]:8.3f} {B[e]:8.3f} {B[e]-A[e]:+8.3f}")
    if A["relight_mean"] is not None and B["relight_mean"] is not None:
        print(f"{'mean':16s} {A['relight_mean']:8.3f} {B['relight_mean']:8.3f} "
              f"{B['relight_mean']-A['relight_mean']:+8.3f}")
    print()
    print(f"novel 20f 64spp: A {A['novel']:.3f}  Bm {B['novel']:.3f}  "
          f"delta {B['novel']-A['novel']:+.3f}" if A["novel"] and B["novel"] else "novel missing")
    if A["rough"] is not None and B["rough"] is not None:
        print(f"roughness: A {A['rough']:.4f}  Bm {B['rough']:.4f}  delta {B['rough']-A['rough']:+.4f}")
    if A["alb"] and B["alb"]:
        print("albedo band mean: A", np.round(A["alb"], 4), " Bm", np.round(B["alb"], 4),
              " delta", np.round(np.array(B["alb"]) - np.array(A["alb"]), 4))
    print("checkpoints:", A["ckpt"], B["ckpt"])
    rep = {"A": A, "Bm": B,
           "delta": {e: (B[e] - A[e]) for e in ENVS if A[e] is not None and B[e] is not None},
           "delta_mean": (B["relight_mean"] - A["relight_mean"])
           if A["relight_mean"] is not None else None,
           "novel_delta": (B["novel"] - A["novel"]) if A["novel"] and B["novel"] else None}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, f"pair_report{SUFFIX}.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, f"pair_report{SUFFIX}.json"))


if __name__ == "__main__":
    main()
