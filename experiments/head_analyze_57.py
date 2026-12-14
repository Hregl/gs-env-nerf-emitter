"""§5.7 analysis: official score contrasts (package score57), A/M reproduction
against §5.6, two-seed bias/variance diagnostics, and the per-frame effect
details used by the pre-registered decision rules."""
import argparse
import json
import os
import sys

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
OUT = r"D:/projPaperNew/results/head_cross_57"
R56 = r"D:/projPaperNew/results/head_attribution_56"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
Y = np.array([0.2126, 0.7152, 0.0722])
TAGS = "A K AA NA AN NN W O M".split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=os.path.join(OUT, "eval"))
    ap.add_argument("--out", default=os.path.join(OUT, "analysis57.json"))
    args = ap.parse_args()
    sys.path.insert(0, r"D:/projPaperNew/Head_5_7")
    from score57 import score
    from cross57 import two_seed
    import cv2

    sc = score(args.eval_dir, r"D:/projPaperNew")
    rep = {"scores": sc, "reproduce56": {}, "two_seed": {}, "effect_detail": {}}
    mask = json.load(open(os.path.join(R56, "mask56.json")))["frames"]
    vis = np.array([mask[k]["Ygt20_px"] > 0 for k in FRAMES])

    # ---- A/M reproduction against §5.6 (same protocol) ----
    metrics = ("psnr", "fg_srgb_psnr", "fg_srgb_psnr_raw", "fg_srgb_mae", "ssim", "lpips")
    for host in ("gs", "nerf"):
        rep["reproduce56"][host] = {}
        for tag in ("A", "M"):
            new = json.load(open(os.path.join(args.eval_dir, f"{host}_{tag}.json")))
            old = json.load(open(os.path.join(R56, "eval", f"{host}_{tag}.json")))
            d = {m: [] for m in metrics}
            for f in FRAMES:
                for s in ("1", "1001"):
                    for m in metrics:
                        d[m].append(new["frames"][f]["seeds"][s][m] - old["frames"][f]["seeds"][s][m])
            rep["reproduce56"][host][tag] = {
                m: {"max_abs": float(np.abs(v).max()), "mean": float(np.mean(v))} for m, v in d.items()}
            rep["reproduce56"][host][tag]["psnr_per_frame"] = {
                f: float(np.mean([new["frames"][f]["seeds"][s]["psnr"] -
                                  old["frames"][f]["seeds"][s]["psnr"] for s in ("1", "1001")]))
                for f in FRAMES}

    # ---- two-seed decomposition on the foreground, unclipped linear RGB ----
    for host in ("gs", "nerf"):
        rep["two_seed"][host] = {}
        for tag in TAGS:
            z = np.load(os.path.join(args.eval_dir, f"{host}_{tag}_lin.npz"))
            rows = []
            for f in FRAMES:
                try:
                    raw1 = z[f"{f}_1_raw"].astype(np.float64)
                    raw2 = z[f"{f}_1001_raw"].astype(np.float64)
                except KeyError:
                    continue
                obs = cv2.imread(os.path.join(DATA, "images", f + ".exr"),
                                 cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
                m = cv2.imread(os.path.join(DATA, "masks", f + ".png"),
                               cv2.IMREAD_GRAYSCALE) > 127
                r = two_seed(raw1[m], raw2[m], obs[m])
                r["frame"] = f
                rows.append(r)
            if not rows:
                rep["two_seed"][host][tag] = {"status": "missing"}
                continue
            agg = {k: float(np.mean([r[k] for r in rows]))
                   for k in ("mean_single_seed_mse", "cross_residual", "variance")}
            agg["variance_share"] = float(agg["variance"] / max(agg["mean_single_seed_mse"], 1e-30))
            agg["bias2_share"] = float(agg["cross_residual"] / max(agg["mean_single_seed_mse"], 1e-30))
            agg["frames"] = rows
            rep["two_seed"][host][tag] = agg

    # ---- effect details for the locked decision rules ----
    for host in ("gs", "nerf"):
        s = sc["hosts"][host]
        det = {}
        from audit57 import read, scores as _scores
        from cross57 import contrasts
        arr = {}
        for t in TAGS:
            rec = read(os.path.join(args.eval_dir, f"{host}_{t}.json"))
            arr[t] = _scores(rec, host, t)
        d = contrasts(arr)
        for k, v in d.items():
            p = v[:, :, 0]
            seeds = p.mean(0).tolist()
            groups = p.reshape(4, 4, 2).mean((1, 2)).tolist()
            detail = {"mean": float(p.mean()), "per_seed": seeds,
                      "per_group": groups, "wins_16": int((p.mean(1) > 0).sum()),
                      "per_frame": dict(zip(FRAMES, p.mean(1).tolist())),
                      "per_group_seed": p.reshape(4, 4, 2).mean(1).tolist(),
                      "visible": float(p[vis].mean()), "hidden": float(p[~vis].mean())}
            if k in ("position", "direction", "interaction", "remaining_N",
                     "position_minus_direction", "camera", "uncovered", "level"):
                detail["mae"] = float(v[:, :, 3].mean())
                detail["lpips"] = float(v[:, :, 5].mean())
            det[k] = detail
        rep["effect_detail"][host] = det
    json.dump(rep, open(args.out, "w"), indent=1)
    for host in ("gs", "nerf"):
        d = rep["effect_detail"][host]
        print(host, {k: round(d[k]["mean"], 3) for k in
                     ("camera", "uncovered", "level", "discard_A", "position",
                      "direction", "interaction", "remaining_N", "net")})
        print("  X-D", round(d["position_minus_direction"]["mean"], 3),
              "seeds", np.round(d["position_minus_direction"]["per_seed"], 3),
              "groups", np.round(d["position_minus_direction"]["per_group"], 3))
        for t in ("A", "M"):
            r = rep["reproduce56"][host][t]["psnr"]
            print("  repro", t, "max|dpsnr|", round(r["max_abs"], 5))
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
