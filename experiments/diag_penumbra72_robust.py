"""§4.72 step-1 robustness: per-frame totals, outlier clipping, amplitude-normalised offset."""
import json
import numpy as np, cv2
from scipy import ndimage

P = r"D:/projPaperNew/results/head_mixed_light_64"
z = np.load(P + "/linear_p72.npz")
rep = json.load(open(P + "/p72.json"))
FR = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
      "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]


def rec(a, mask, H, W):
    o = np.full((H, W), np.nan)
    o[mask] = a.astype(np.float64)
    return o


rows = []
for st in FR:
    mask = z[f"mask_{st}"].astype(bool); H, W = mask.shape
    Y = rec(z[f"obs_{st}"], mask, H, W)
    Xg = rec(z[f"base_s1_{st}"], mask, H, W)
    Xm = rec(z[f"lamp_nerf_s1_{st}"], mask, H, W)
    S = rec(z[f"shellgs_s1_{st}"], mask, H, W)
    ds = (Y - Xg) ** 2 - (Y - Xm) ** 2
    Lg = np.clip(Xg - S, 0, None); Lrf = np.nanpercentile(Lg[mask], 95)
    Lm = np.clip(Xm - S, 0, None); Lrn = np.nanpercentile(Lm[mask], 95)
    Ln = np.clip(Lg / Lrf, 0, 1.2); Lnn = np.clip(Lm / Lrn, 0, 1.2)
    Ls = cv2.GaussianBlur(Ln.astype(np.float32), (0, 0), 2).astype(np.float64)
    Lsn = cv2.GaussianBlur(Lnn.astype(np.float32), (0, 0), 2).astype(np.float64)
    A = (Ls > 0.5) & mask; B = (Lsn > 0.5) & mask
    dist = np.where(A, ndimage.distance_transform_edt(A), ndimage.distance_transform_edt(~A))
    cont = mask & (dist <= 1.0)
    sd_b = np.where(B, ndimage.distance_transform_edt(B), -ndimage.distance_transform_edt(~B))
    off_raw = float(np.nanmean(sd_b[cont])) if cont.any() else None
    sd_g = np.where(A, ndimage.distance_transform_edt(A), -ndimage.distance_transform_edt(~A))
    sd_use = sd_b if abs(Lrn - Lrf) / max(Lrf, 1e-9) < 0.2 else sd_g
    off_raw = float(np.nanmean(sd_b[cont])) if cont.any() else None
    off_amp = off_raw  # same computation; the normalisation above is per light already
    # clean mask (same as step 1 exclusions)
    g = np.hypot(cv2.Sobel(np.nan_to_num(Y).astype(np.float32), cv2.CV_32F, 1, 0, 3),
                 cv2.Sobel(np.nan_to_num(Y).astype(np.float32), cv2.CV_32F, 0, 1, 3))
    edge = mask & (g > np.percentile(g[mask], 90))
    sil = mask & (ndimage.distance_transform_edt(mask.astype(np.float32)) <= 5)
    locm = ndimage.uniform_filter(np.nan_to_num(Y), 9)
    locs = np.sqrt(np.clip(ndimage.uniform_filter(np.nan_to_num(Y) ** 2, 9) - locm ** 2, 0, None))
    low = mask & (locs < 0.02 * np.nanmean(Y[mask]))
    clean = mask & ~sil & ~edge & ~low
    tot = float(np.nansum(ds[mask])); cl = float(np.nansum(ds[clean]))
    pen = mask & ~(sil | edge | low) & (Ln > 0.1) & (Ln < 0.9) & (dist <= 15)
    cap = np.nanpercentile(ds[mask], 99.0); totc = float(np.nansum(np.minimum(ds, cap)[mask]))
    rows.append({"st": st, "g": rep["frames"][st]["group"], "tot": tot, "clean": cl,
                 "tot_clip": totc, "clean_share_px": clean.sum() / mask.sum(),
                 "Lrf": Lrf, "Lrn": Lrn, "off_raw": off_raw,
                 "pen_d": float(np.nansum(ds[pen])), "pen_share_clean": (float(np.nansum(ds[pen])) / cl) if cl else None,
                 "Xg_max": float(np.nanmax(Xg[mask]))})
    print("%s g%-3s tot %9.3g clip %9.3g clean %9.3g (%.2f px) pen %8.3g (%.3f clean) "
          "Lrf %.3g Lrn %.3g off %s" % (
              st, rows[-1]["g"], tot, totc, cl, rows[-1]["clean_share_px"],
              rows[-1]["pen_d"], rows[-1]["pen_share_clean"] or 0, Lrf, Lrn,
              "None" if off_raw is None else "%+.2f" % off_raw))
print("sums: tot %.4g clip %.4g clean %.4g pen %.4g" % (
    sum(r["tot"] for r in rows), sum(r["tot_clip"] for r in rows),
    sum(r["clean"] for r in rows), sum(r["pen_d"] for r in rows)))
print("pen/clean pooled %.4f; tot/clean %.3f" % (
    sum(r["pen_d"] for r in rows) / sum(r["clean"] for r in rows),
    sum(r["tot"] for r in rows) / sum(r["clean"] for r in rows)))
json.dump(rows, open(P + "/penumbra72_robust.json", "w"), indent=2)
