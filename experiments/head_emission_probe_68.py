"""§4.68 delta* diagnostic: near-lamp emission error along the native N.

Uses the §4.67 256-spp renders: P = all, N = in_near; Y = the observed
linear foreground luminance on the same mask.  delta* = <Y-P,N>/<N,N>; the
recovered SSE and its fraction; cross-seed transfer.  No new renders.
"""
import json, os
import os as _os
_os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
NPZ = r"D:/projPaperNew/results/head_native_split_67/linear_classes_hi256.npz"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
OUT = r"D:/projPaperNew/results/head_emission_probe_68"
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
STEMS = ("0016", "0004")
SEEDS = (1, 2)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = np.load(NPZ)
    rep = {"source": NPZ, "frames": {}}
    for stem in STEMS:
        im = cv2.imread(os.path.join(DATA, "images", f"{stem}.exr"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64)
        m = cv2.imread(os.path.join(DATA, "masks", f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        mask = m > 127
        H, W = mask.shape
        if im.shape[:2] != (H, W):
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        Y = (im[..., :3] @ W_LUM)[mask]
        rec = {"n_px": int(mask.sum()), "seeds": {}}
        nP = d[f"{stem}_all_s1"].shape[0]
        if nP != len(Y):
            raise SystemExit(f"mask mismatch {stem}: {nP} vs {len(Y)}")
        for s in SEEDS:
            P = d[f"{stem}_all_s{s}"].astype(np.float64)
            N = d[f"{stem}_in_near_s{s}"].astype(np.float64)
            y = Y - P
            nn = float((N * N).sum())
            yn = float((y * N).sum())
            sse0 = float((y * y).sum())
            delta = yn / nn if nn > 0 else None
            rec_ = (yn * yn) / nn if nn > 0 else None
            rec["seeds"][str(s)] = {"delta_star": delta, "recovered_sse": rec_,
                                    "sse0": sse0, "frac": (rec_ / sse0 if sse0 > 0 else None),
                                    "mean_P": float(P.mean()), "mean_N": float(N.mean()),
                                    "mean_Y": float(Y.mean())}
            print(f"{stem} seed {s}: delta* {delta:+.5f} recovered {rec_:.6g} / sse0 {sse0:.6g} "
                  f"({100*rec_/sse0:.3f}%)  mean P {P.mean():.4f} N {N.mean():.4f} Y {Y.mean():.4f}", flush=True)
        # cross-seed transfer
        tr = {}
        for a, b in ((1, 2), (2, 1)):
            P = d[f"{stem}_all_s{b}"].astype(np.float64)
            N = d[f"{stem}_in_near_s{b}"].astype(np.float64)
            y = Y - P
            delta = rec["seeds"][str(a)]["delta_star"]
            sse_d = float(((y - delta * N) ** 2).sum())
            tr[f"delta_s{a}->s{b}"] = {"sse": sse_d, "recovered": rec["seeds"][str(b)]["sse0"] - sse_d,
                                       "frac": (rec["seeds"][str(b)]["sse0"] - sse_d) / rec["seeds"][str(b)]["sse0"]}
            print(f"  cross delta(s{a}) on s{b}: recovery {100*(tr[f'delta_s{a}->s{b}']['frac']):.3f}%", flush=True)
        rec["cross"] = tr
        rep["frames"][stem] = rec
    # decision
    ok = False
    for stem, rec in rep["frames"].items():
        s1, s2 = rec["seeds"]["1"], rec["seeds"]["2"]
        same_sign = (s1["delta_star"] * s2["delta_star"]) > 0
        best = max(s1["frac"], s2["frac"])
        cross_min = min(v["frac"] for v in rec["cross"].values())
        if best >= 0.01 and same_sign and cross_min >= 0.5 * best:
            ok = True
    rep["decision"] = {"measurable": bool(ok), "category": "emission_measurable" if ok else "emission_negligible"}
    print("decision", json.dumps(rep["decision"]))
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
