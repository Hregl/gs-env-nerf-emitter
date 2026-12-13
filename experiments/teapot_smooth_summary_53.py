"""§4.53 summary: A0 vs A1 (mean-preserving 1-voxel base-colour smoothing).

A0 = §4.52 arm A (original loss, step-2319).  A1 = same checkpoint with only
the base colour smoothed.  Reads the internal capture-light views and the
endpoint scores, prints/writes the paired table.  The historical GS baseline
27.3344 / 27.7021 is listed separately; the paired difference uses A0 only.
"""
import json, os
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
A0 = r"D:/projPaperNew/results/teapot_alb_srgb_a"
A1 = r"D:/projPaperNew/results/teapot_alb_smooth_a1"
CAP = r"D:/projPaperNew/results/teapot_alb_smooth_53"
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]


def novel(root):
    d = json.load(open(os.path.join(root, "novel256/official.json")))
    return d["mean"], {r["file"]: r for r in d["per_frame"]}


def relight(root, env):
    return json.load(open(os.path.join(root, "relight", env, "metric.json")))["results"]


def cap(arm):
    d = json.load(open(os.path.join(CAP, f"capture_views_{arm}.json")))
    return d["views"]


def main():
    out = {}
    n0, f0 = novel(A0); n1, f1 = novel(A1)
    r0 = {e: relight(A0, e) for e in ENVS}; r1 = {e: relight(A1, e) for e in ENVS}
    c0 = cap("a0"); c1 = cap("a1")
    out = {
        "capture": {v: {"a0_psnr": c0[v]["psnr_srgb"], "a1_psnr": c1[v]["psnr_srgb"],
                        "dpsnr": c1[v]["psnr_srgb"] - c0[v]["psnr_srgb"],
                        "a0_mae": c0[v]["mae_srgb"], "a1_mae": c1[v]["mae_srgb"],
                        "dmae": c1[v]["mae_srgb"] - c0[v]["mae_srgb"]}
                    for v in c0},
        "novel": {"a0": n0, "a1": n1,
                  "delta": {k: n1[k] - n0[k] for k in ("psnr", "ssim", "lpips")},
                  "per_frame_dpsnr": {f: f1[f]["psnr"] - f0[f]["psnr"] for f in f0}},
        "relight": {"a0": {e: {k: r0[e][k] for k in ("psnr", "ssim", "lpips")} for e in ENVS},
                    "a1": {e: {k: r1[e][k] for k in ("psnr", "ssim", "lpips")} for e in ENVS},
                    "delta": {e: {k: r1[e][k] - r0[e][k] for k in ("psnr", "ssim", "lpips")}
                              for e in ENVS}},
    }
    out["novel"]["means"] = {a: {k: float(np.mean([out["novel"][a][k]])) for k in n0}
                             for a in ("a0", "a1")}
    out["relight"]["means"] = {a: {k: float(np.mean([out["relight"][a][e][k] for e in ENVS]))
                                   for k in ("psnr", "ssim", "lpips")} for a in ("a0", "a1")}
    out["relight"]["mean_delta"] = {k: out["relight"]["means"]["a1"][k] - out["relight"]["means"]["a0"][k]
                                    for k in ("psnr", "ssim", "lpips")}
    cp = [v["dpsnr"] for v in out["capture"].values()]
    cm = [v["dmae"] for v in out["capture"].values()]
    out["capture_mean"] = {"dpsnr": float(np.mean(cp)), "dmae": float(np.mean(cm)),
                           "wins": int(sum(x > 0 for x in cp)), "n": len(cp)}
    print("capture per view", {v: {k: round(x, 4) for k, x in d.items()} for v, d in out["capture"].items()})
    print("capture mean", {k: round(v, 4) if isinstance(v, float) else v for k, v in out["capture_mean"].items()})
    print("novel", {k: round(v, 4) for k, v in n0.items()}, "->", {k: round(v, 4) for k, v in n1.items()},
          "delta", {k: round(v, 4) for k, v in out["novel"]["delta"].items()},
          "wins", sum(x > 0 for x in out["novel"]["per_frame_dpsnr"].values()), "/20")
    print("relight A0", {e: round(r0[e]["psnr"], 4) for e in ENVS}, "-> A1",
          {e: round(r1[e]["psnr"], 4) for e in ENVS},
          "mean delta", {k: round(v, 4) for k, v in out["relight"]["mean_delta"].items()})
    print("per-frame novel dPSNR", {f: round(v, 3) for f, v in out["novel"]["per_frame_dpsnr"].items()})
    json.dump(out, open(os.path.join(CAP, "summary_53.json"), "w"), indent=2)
    print("wrote summary")


if __name__ == "__main__":
    main()
