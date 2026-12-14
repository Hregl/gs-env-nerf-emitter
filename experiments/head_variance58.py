"""§5.8 variance decomposition from the archived §5.7 raw renders.

Recomputes, on the foreground mask and unclipped linear RGB, the two-seed
M/C/V split for A and O on both hosts, the A-denominator gap decomposition,
and the 0041/0054 HDR-residual pixel ranking.  Image-level only; path
attribution of the top pixels is produced by head_replay58.py.
"""
import json
import os

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
R = r"D:/projPaperNew"
EV = os.path.join(R, "results/head_cross_57/eval")
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
OUT = os.path.join(R, "results/head_sampling_58")
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()


def gt_mask(f):
    obs = cv2.imread(os.path.join(DATA, "images", f + ".exr"), cv2.IMREAD_UNCHANGED)[..., :3]
    obs = obs[..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", f + ".png"), cv2.IMREAD_GRAYSCALE) > 127
    return obs, m


def two_seed(a, b, t, m):
    r = a[m] - t[m]
    s = b[m] - t[m]
    v = float(np.mean((r - s) ** 2) * 0.5)
    c = float(np.mean(r * s))
    M = float(0.5 * np.mean(r * r + s * s))
    assert abs(c + v - M) <= 1e-10 * max(1.0, abs(M))
    return M, c, v


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"foreground_mask": "dataset masks (Y>127)", "raw": "unclipped linear RGB, float32",
           "hosts": {}, "pixel_rank": {}}
    for host in ("gs", "nerf"):
        z = np.load(os.path.join(EV, f"{host}_A_lin.npz"))
        zo = np.load(os.path.join(EV, f"{host}_O_lin.npz"))
        rows = {}
        for tag, zz in (("A", z), ("O", zo)):
            rows[tag] = {}
            for f in FRAMES:
                obs, m = gt_mask(f)
                a = zz[f"{f}_1_raw"].astype(np.float64)
                b = zz[f"{f}_1001_raw"].astype(np.float64)
                M, C, V = two_seed(a, b, obs, m)
                rows[tag][f] = dict(M=M, C=C, V=V, pixels=int(m.sum()))
        hm = {}
        for tag in ("A", "O"):
            Ms = np.array([rows[tag][f]["M"] for f in FRAMES])
            Vs = np.array([rows[tag][f]["V"] for f in FRAMES])
            vm = Vs / Ms
            hm[tag] = {"sum_V_over_sum_M": float(Vs.sum() / Ms.sum()),
                       "mean_frame_V_over_M": float(vm.mean()),
                       "median_frame_V_over_M": float(np.median(vm)),
                       "frames_over_10pct": int((vm > .10).sum()),
                       "share_M_0041_0054": float((rows[tag]["0041"]["M"] + rows[tag]["0054"]["M"]) / Ms.sum()),
                       "per_frame": {f: dict(M=rows[tag][f]["M"], C=rows[tag][f]["C"],
                                             V=rows[tag][f]["V"], V_over_M=rows[tag][f]["V"] / rows[tag][f]["M"])
                                     for f in FRAMES},
                       "sum_M": float(Ms.sum()), "sum_C": float(sum(rows[tag][f]["C"] for f in FRAMES)),
                       "sum_V": float(Vs.sum())}
        MA = np.array([rows["A"][f]["M"] for f in FRAMES])
        dropM = np.array([(rows["A"][f]["M"] - rows["O"][f]["M"]) / rows["A"][f]["M"] for f in FRAMES])
        dropC = np.array([(rows["A"][f]["C"] - rows["O"][f]["C"]) / rows["A"][f]["M"] for f in FRAMES])
        dropV = np.array([(rows["A"][f]["V"] - rows["O"][f]["V"]) / rows["A"][f]["M"] for f in FRAMES])
        rep["hosts"][host] = {"A": hm["A"], "O": hm["O"],
                             "A_to_O": {"mean_norm_drop_M": float(dropM.mean()),
                                        "mean_norm_drop_C": float(dropC.mean()),
                                        "mean_norm_drop_V": float(dropV.mean()),
                                        "closure_max_abs": float(np.max(np.abs(dropM - dropC - dropV))),
                                        "frames_V_lower": int((rows["O"][f]["V"] < rows["A"][f]["V"]).sum() if False else sum(rows["O"][f]["V"] < rows["A"][f]["V"] for f in FRAMES)),
                                        "frames_C_lower": int(sum(rows["O"][f]["C"] < rows["A"][f]["C"] for f in FRAMES)),
                                        "frames_M_lower": int(sum(rows["O"][f]["M"] < rows["A"][f]["M"] for f in FRAMES)),
                                        "sum_drop_M": float((MA - np.array([rows["O"][f]["M"] for f in FRAMES])).sum()),
                                        "sum_drop_C": float(sum(rows["A"][f]["C"] - rows["O"][f]["C"] for f in FRAMES)),
                                        "sum_drop_V": float(sum(rows["A"][f]["V"] - rows["O"][f]["V"] for f in FRAMES))}}
        # 0041 / 0054 HDR residual ranking (seed 1, foreground)
        for f in ("0041", "0054"):
            obs, m = gt_mask(f)
            dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
            for tag, zz in (("A", z), ("O", zo)):
                a = zz[f"{f}_1_raw"].astype(np.float64)
                e2 = ((a - obs) ** 2).mean(2)
                fg = e2[m]
                order = np.argsort(fg)[::-1]
                tot = fg.sum()
                ys, xs = np.nonzero(m)
                top = []
                for k in (1, 10, 100):
                    idx = order[:k]
                    top.append({"k": k, "share": float(fg[idx].sum() / tot),
                                "xy": [[int(xs[i]), int(ys[i])] for i in idx[:10]],
                                "xy_all": [[int(xs[i]), int(ys[i])] for i in idx],
                                "raw": [a[ys[i], xs[i]].tolist() for i in idx[:10]],
                                "gt": [obs[ys[i], xs[i]].tolist() for i in idx[:10]],
                                "mask_dist": [float(dist[ys[i], xs[i]]) for i in idx[:10]]})
                rep["pixel_rank"][f"{host}_{tag}_{f}"] = {"pixels": int(m.sum()), "top": top,
                                                          "max_pixel_mse": float(fg.max())}
        # sensitivity: 1-px eroded mask and dropping 0041/0054
        er = {}
        for tag, zz in (("A", z), ("O", zo)):
            Ms, Vs = [], []
            for f in FRAMES:
                obs, m = gt_mask(f)
                me = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                a = zz[f"{f}_1_raw"].astype(np.float64); b = zz[f"{f}_1001_raw"].astype(np.float64)
                M, C, V = two_seed(a, b, obs, me)
                Ms.append(M); Vs.append(V)
            er[tag] = {"sum_V_over_sum_M_eroded": float(np.sum(Vs) / np.sum(Ms))}
        keep = [i for i, f in enumerate(FRAMES) if f not in ("0041", "0054")]
        for tag in ("A", "O"):
            Ms = np.array([rows[tag][f]["M"] for f in FRAMES])
            Vs = np.array([rows[tag][f]["V"] for f in FRAMES])
            er[tag]["sum_V_over_sum_M_no0041_0054"] = float(Vs[keep].sum() / Ms[keep].sum())
        rep["hosts"][host]["sensitivity"] = er
    json.dump(rep, open(os.path.join(OUT, "variance58.json"), "w"), indent=1)
    for h in ("gs", "nerf"):
        z = rep["hosts"][h]
        print(h, "A ΣV/ΣM", round(z["A"]["sum_V_over_sum_M"] * 100, 3),
              "mean V/M", round(z["A"]["mean_frame_V_over_M"] * 100, 2),
              "| O ΣV/ΣM", round(z["O"]["sum_V_over_sum_M"] * 100, 3),
              "mean V/M", round(z["O"]["mean_frame_V_over_M"] * 100, 2),
              "| drop M/C/V", [round(z["A_to_O"][k] * 100, 2) for k in
                               ("mean_norm_drop_M", "mean_norm_drop_C", "mean_norm_drop_V")],
              "| 0041+0054 M share", round(z["A"]["share_M_0041_0054"] * 100, 3))
    print("WROTE", os.path.join(OUT, "variance58.json"))


if __name__ == "__main__":
    main()
