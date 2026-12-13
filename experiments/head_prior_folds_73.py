"""§4.73 four-fold prior check (16 frames): coverage and light-invariance.

Readings delivered:
 1. per-fold effective coverage: held-out group vs each training group, the
    number of frame pairs with >= MIN_MATCH depth-consistent matches, and the
    matched points inside skin / on the lip side;
 2. skin consistency under illumination change: pairs of *different* surface
    points (3D spacing 4-20 mm) both matched between a training frame and a
    held-out frame; the observed luminance ratio marks the light change; the
    prior basecolor distance of the pair is compared before/after the change;
 3. boundary evidence status: lip-skin pairs only where both endpoints are
    inside the mask interior and the lip labels exist; per fold unless too
    few samples, reported as insufficient.

The prior is the official academic DiffusionRenderer run of §4.73
(basecolor PNG per view); distances are in units of the released
pos_std=0.02.
"""
import json, os
import cv2
import numpy as np
from scipy import ndimage

OUT = r"D:/projPaperNew/results/head_prior_73"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
GROUP = {"0004": 0, "0016": 0, "0028": 0, "0041": 0, "0054": 90, "0066": 90,
         "0078": 90, "0091": 90, "0104": 180, "0116": 180, "0128": 180,
         "0141": 180, "0154": 270, "0166": 270, "0178": 270, "0191": 270}
CLIP = {0: ["0004", "0016", "0028", "0041"], 90: ["0054", "0066", "0078", "0091"],
        180: ["0104", "0116", "0128", "0141"], 270: ["0154", "0166", "0178", "0191"]}
N = 512
MIN_MATCH = 500
PAIR_MIN, PAIR_MAX = 0.004, 0.020
MAX_PAIRS = 4000
POS_STD = 0.02


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def load_frame(st):
    z = np.load(os.path.join(OUT, f"rayhits_{st}.npz"))
    hit = z["hit"].reshape(-1)
    p = z["p"].reshape(-1, 3).astype(np.float64)
    n = z["n"].reshape(-1, 3).astype(np.float64)
    c2w = z["c2w"].astype(np.float64); Tg = z["Tg"]
    exr = cv2.imread(os.path.join(DATA, "images", st + ".exr"), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    s = srgb(exr)
    lum = s @ np.array([0.2126, 0.7152, 0.0722])
    m = cv2.imread(os.path.join(OUT, "masks", st + ".png"), cv2.IMREAD_GRAYSCALE) > 127
    interior = ndimage.binary_erosion(m, iterations=6)
    E = s[..., 0] - 0.5 * (s[..., 1] + s[..., 2])
    med = ndimage.median_filter(E, size=51)
    red = E - med
    chroma = s.max(-1) - s.min(-1)
    val = s.max(-1)
    lip = (red > 0.04) & (val > 0.12) & interior
    skin = interior & (val > 0.15) & ~lip
    g = GROUP[st]
    idx = CLIP[g].index(st)
    bc = cv2.imread(os.path.join(OUT, "prior_out", f"g{g}", f"0000.000{idx}.basecolor.png"))[..., ::-1].astype(np.float64) / 255
    return {"hit": hit, "p": p, "n": n, "c2w": c2w, "Tg": Tg, "lum": lum,
            "skin": skin, "lip": lip, "interior": interior, "bc": bc, "group": g}


def project(P, c2w):
    W = np.linalg.inv(c2w)
    q = P @ W[:3, :3].T + W[:3, 3]
    ok = q[:, 2] > 1e-6
    u = -256.0 * q[:, 0] / np.where(ok, q[:, 2], 1) + 256.0
    v = -256.0 * q[:, 1] / np.where(ok, q[:, 2], 1) + 256.0
    return q, u, v, ok


def match(A, B, Fb):
    ha = A["hit"]
    pa = A["p"][ha]
    M = B["Tg"] @ np.linalg.inv(A["Tg"])
    pb = pa @ M[:3, :3].T + M[:3, 3]
    q, u, v, ok = project(pb, B["c2w"])
    inb = ok & (u >= 0) & (u < N) & (v >= 0) & (v < N)
    ui = np.where(inb, u, 0).astype(int).clip(0, N - 1)
    vi = np.where(inb, v, 0).astype(int).clip(0, N - 1)
    idxb = vi * N + ui
    pB = B["p"][idxb]
    R = B["c2w"][:3, :3]; t = B["c2w"][:3, 3]
    zb = np.full(len(pb), np.nan); zb[inb] = (pB[inb] - t) @ R[:, 2]
    dok = inb & Fb["hit"][idxb] & np.isfinite(zb) & (np.abs(zb - q[:, 2]) < 0.01)
    ia = np.nonzero(ha)[0][dok]
    ib = idxb[dok]
    return ia, ib


def main():
    F = {st: load_frame(st) for st in FRAMES}
    rep = {"min_match": MIN_MATCH, "pair_range": [PAIR_MIN, PAIR_MAX],
           "pos_std": POS_STD, "folds": {}}
    rng = np.random.default_rng(0)
    for held in (0, 90, 180, 270):
        fold = {"held": held, "train_groups": {}, "pairs": {}}
        for tg in (0, 90, 180, 270):
            if tg == held:
                continue
            fstats = {"frame_pairs": 0, "matches": 0, "skin_pts": 0, "lip_pts": 0,
                      "pairs_skin": 0, "pairs_lip": 0,
                      "dA_skin": [], "dB_skin": [], "light_ratio": [],
                      "dB_skin_big": [], "dB_skin_small": [], "dA_skin_big": [],
                      "dB_lip": [], "dA_lip": []}
            for a in FRAMES:
                if GROUP[a] != tg:
                    continue
                A = F[a]
                for b in FRAMES:
                    if GROUP[b] != held:
                        continue
                    B = F[b]
                    ia, ib = match(A, B, B)
                    if len(ia) < MIN_MATCH:
                        continue
                    fstats["frame_pairs"] += 1
                    fstats["matches"] += int(len(ia))
                    sa = A["skin"].reshape(-1)[ia]; sb = B["skin"].reshape(-1)[ib]
                    la = A["lip"].reshape(-1)[ia]; lb = B["lip"].reshape(-1)[ib]
                    fstats["skin_pts"] += int((sa & sb).sum())
                    fstats["lip_pts"] += int((la | lb).sum())
                    pa = A["p"][ia]
                    # sample pairs of *different* matched points
                    m = len(ia)
                    if m < 50:
                        continue
                    k = min(MAX_PAIRS, m * 4)
                    i1 = rng.integers(0, m, k); i2 = rng.integers(0, m, k)
                    okp = i1 != i2
                    i1, i2 = i1[okp], i2[okp]
                    dd = np.linalg.norm(pa[i1] - pa[i2], axis=1)
                    sel = (dd >= PAIR_MIN) & (dd <= PAIR_MAX)
                    i1, i2 = i1[sel], i2[sel]
                    dd = dd[sel]
                    if len(i1) == 0:
                        continue
                    la1 = A["lum"].reshape(-1)[ia[i1]]; la2 = A["lum"].reshape(-1)[ia[i2]]
                    lb1 = B["lum"].reshape(-1)[ib[i1]]; lb2 = B["lum"].reshape(-1)[ib[i2]]
                    ratio = np.maximum((lb1 + lb2) / np.maximum(la1 + la2, 1e-6),
                                       (la1 + la2) / np.maximum(lb1 + lb2, 1e-6))
                    ca1 = A["bc"].reshape(-1, 3)[ia[i1]]; ca2 = A["bc"].reshape(-1, 3)[ia[i2]]
                    cb1 = B["bc"].reshape(-1, 3)[ib[i1]]; cb2 = B["bc"].reshape(-1, 3)[ib[i2]]
                    dA = np.linalg.norm(ca1 - ca2, axis=1) / POS_STD
                    dB = np.linalg.norm(cb1 - cb2, axis=1) / POS_STD
                    sk = (sa[i1] & sa[i2] & sb[i1] & sb[i2])
                    lp = ((la[i1] & sb[i2]) | (la[i2] & sb[i1])) & A["interior"].reshape(-1)[ia[i1]] & A["interior"].reshape(-1)[ia[i2]]
                    if sk.any():
                        fstats["pairs_skin"] += int(sk.sum())
                        fstats["dA_skin"].append(dA[sk]); fstats["dB_skin"].append(dB[sk])
                        fstats["light_ratio"].append(ratio[sk])
                        big = sk & (ratio > 1.5); small = sk & (ratio < 1.2)
                        if big.any():
                            fstats["dB_skin_big"].append(dB[big]); fstats["dA_skin_big"].append(dA[big])
                            fstats.setdefault("dist_skin_big", []).append(dd[big])
                        if small.any():
                            fstats["dB_skin_small"].append(dB[small])
                    if lp.any():
                        fstats["pairs_lip"] += int(lp.sum())
                        fstats["dB_lip"].append(dB[lp]); fstats["dA_lip"].append(dA[lp])
                        fstats.setdefault("dist_lip", []).append(dd[lp])
            def cat(key):
                v = fstats.get(key, [])
                return np.concatenate(v) if len(v) else np.array([])
            out = {"frame_pairs": fstats["frame_pairs"], "matches": fstats["matches"],
                   "skin_pts": fstats["skin_pts"], "lip_pts": fstats["lip_pts"],
                   "pairs_skin": fstats["pairs_skin"], "pairs_lip": fstats["pairs_lip"]}
            for nm, key in (("dA_skin", "dA_skin"), ("dB_skin", "dB_skin"),
                            ("dB_skin_big", "dB_skin_big"), ("dB_skin_small", "dB_skin_small"),
                            ("dA_skin_big", "dA_skin_big"), ("dB_lip", "dB_lip")):
                v = cat(key)
                if len(v):
                    out[nm] = {"n": int(len(v)), "median": float(np.median(v)),
                               "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                               "frac_lt_1": float((v < 1).mean())}
            lr = cat("light_ratio")
            if len(lr):
                out["light_ratio_median"] = float(np.median(lr))
            fold["train_groups"][str(tg)] = out
            fold.setdefault("_sk", []).extend(fstats["dB_skin_big"])
            fold.setdefault("_lp", []).extend(fstats["dB_lip"])
            fold.setdefault("_dsk", []).extend(fstats.get("dist_skin_big", []))
            fold.setdefault("_dlp", []).extend(fstats.get("dist_lip", []))
            print("held %3d <- train %3d | frame pairs %2d matches %6d skin-pts %6d lip-pts %5d | "
                  "skin pairs %6d lip pairs %5d | dB_skin med %s dB_big med %s (n %s) dB_lip med %s" % (
                      held, tg, out["frame_pairs"], out["matches"], out["skin_pts"], out["lip_pts"],
                      out["pairs_skin"], out["pairs_lip"],
                      round(out.get("dB_skin", {}).get("median", float("nan")), 3),
                      round(out.get("dB_skin_big", {}).get("median", float("nan")), 3),
                      out.get("dB_skin_big", {}).get("n", 0),
                      round(out.get("dB_lip", {}).get("median", float("nan")), 3) if "dB_lip" in out else "-"),
                  flush=True)
        sk = np.concatenate(fold.pop("_sk")) if fold.get("_sk") else np.array([])
        lp = np.concatenate(fold.pop("_lp")) if fold.get("_lp") else np.array([])
        dsk = np.concatenate(fold.pop("_dsk")) if fold.get("_dsk") else np.array([])
        dlp = np.concatenate(fold.pop("_dlp")) if fold.get("_dlp") else np.array([])
        roc = {"n_skin": int(len(sk)), "n_lip": int(len(lp))}
        if len(sk) and len(lp):
            # AUC = P(d_skin < d_lip), rank-based
            allv = np.concatenate([sk, lp])
            order = np.argsort(allv, kind="mergesort")
            ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
            auc = (ranks[:len(sk)].sum() - len(sk) * (len(sk) + 1) / 2) / (len(sk) * len(lp))
            roc["auc"] = float(auc)
            tau = float(np.percentile(lp, 10))  # 10% lip false-merge
            roc["tau_10pct_lip"] = tau
            roc["skin_recall_at_10pct_lip"] = float((sk < tau).mean())
        if len(dsk) and len(dlp):
            # distance-smoothing control measured on the same populations
            roc["ctrl_n_skin"] = int(len(dsk)); roc["ctrl_n_lip"] = int(len(dlp))
            roc["ctrl_dist_skin_median_mm"] = float(np.median(dsk) * 1000)
            roc["ctrl_dist_lip_median_mm"] = float(np.median(dlp) * 1000)
            allv = np.concatenate([dsk, dlp])
            order = np.argsort(allv, kind="mergesort")
            ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
            roc["ctrl_auc"] = float((ranks[:len(dsk)].sum() - len(dsk) * (len(dsk) + 1) / 2)
                                    / (len(dsk) * len(dlp)))
            td = float(np.percentile(dlp, 10))
            roc["ctrl_skin_recall_at_10pct_lip"] = float((dsk < td).mean())
        fold["roc"] = roc

        rep["folds"][str(held)] = fold
    json.dump(rep, open(os.path.join(OUT, "prior_folds_73.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
