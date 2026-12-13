"""§4.52 summary: Teapot A/B endpoints against the GS baseline.

Reads the baseline endpoint (27.3344 relight / 27.7021 novel) and the two
fork arms' novel official scores and relight metric files, and prints/writes
per-environment, per-frame and mean paired differences.
"""
import json, os
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
BASE = os.path.join(REPO, "results/synthetic/"
                    "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1")
ARMS = {"A": r"D:/projPaperNew/results/teapot_alb_srgb_a",
        "B": r"D:/projPaperNew/results/teapot_alb_srgb_b"}
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]


def novel(path):
    d = json.load(open(path))
    return d["mean"], {r["file"]: r for r in d["per_frame"]}


def relight(path):
    return json.load(open(path))["results"]


def main():
    out = {}
    bn, bf = novel(os.path.join(BASE, "novel256/official.json"))
    br = {e: relight(os.path.join(BASE, e, "metric.json")) for e in ENVS}
    out["baseline"] = {"novel": bn,
                       "relight": {e: {k: br[e][k] for k in ("psnr", "ssim", "lpips")} for e in ENVS},
                       "relight_mean": {k: float(np.mean([br[e][k] for e in ENVS]))
                                        for k in ("psnr", "ssim", "lpips")}}
    print("baseline novel", {k: round(v, 4) for k, v in bn.items()})
    print("baseline relight mean", {k: round(v, 4) for k, v in out["baseline"]["relight_mean"].items()})
    for arm, root in ARMS.items():
        an, af = novel(os.path.join(root, "novel256/official.json"))
        ar = {e: relight(os.path.join(root, "relight", e, "metric.json")) for e in ENVS}
        d_frames = {f: an_f["psnr"] - bf[f]["psnr"] for f, an_f in af.items()}
        entry = {
            "novel": an,
            "novel_delta": {k: an[k] - bn[k] for k in ("psnr", "ssim", "lpips")},
            "novel_per_frame_dpsnr": d_frames,
            "novel_psnr_min": float(min(d_frames.values())),
            "novel_psnr_max": float(max(d_frames.values())),
            "novel_wins": int(sum(v > 0 for v in d_frames.values())),
            "relight": {e: {k: ar[e][k] for k in ("psnr", "ssim", "lpips")} for e in ENVS},
            "relight_mean": {k: float(np.mean([ar[e][k] for e in ENVS]))
                             for k in ("psnr", "ssim", "lpips")},
        }
        entry["relight_delta"] = {e: ar[e]["psnr"] - br[e]["psnr"] for e in ENVS}
        entry["relight_mean_delta"] = {k: entry["relight_mean"][k] - out["baseline"]["relight_mean"][k]
                                       for k in ("psnr", "ssim", "lpips")}
        out[arm] = entry
        print(f"arm {arm} novel", {k: round(v, 4) for k, v in an.items()},
              "delta", {k: round(v, 4) for k, v in entry["novel_delta"].items()},
              f"wins {entry['novel_wins']}/20 min {entry['novel_psnr_min']:.3f} max {entry['novel_psnr_max']:.3f}")
        print(f"arm {arm} relight mean", {k: round(v, 4) for k, v in entry["relight_mean"].items()},
              "delta", {k: round(v, 4) for k, v in entry["relight_mean_delta"].items()},
              "per-env dPSNR", {e: round(v, 4) for e, v in entry["relight_delta"].items()})
        print(f"arm {arm} per-frame dPSNR", {f: round(v, 3) for f, v in d_frames.items()})
    # paired B - A
    if all(k in out for k in ("A", "B")):
        out["B_minus_A"] = {
            "novel_psnr": out["B"]["novel"]["psnr"] - out["A"]["novel"]["psnr"],
            "relight_psnr": out["B"]["relight_mean"]["psnr"] - out["A"]["relight_mean"]["psnr"],
            "novel_per_frame_dpsnr": {f: out["B"]["novel_per_frame_dpsnr"][f] - out["A"]["novel_per_frame_dpsnr"][f]
                                      for f in out["A"]["novel_per_frame_dpsnr"]},
        }
        print("B-A novel", round(out["B_minus_A"]["novel_psnr"], 4),
              "relight", round(out["B_minus_A"]["relight_psnr"], 4))
    json.dump(out, open(r"D:/projPaperNew/results/teapot_alb_srgb_summary.json", "w"), indent=2)
    print("wrote summary")


if __name__ == "__main__":
    main()
