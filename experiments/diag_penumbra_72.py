"""Diagnostic for §4.72 step 1: where does the lamp-face dSSE actually sit?"""
import numpy as np, cv2
from scipy import ndimage

z = np.load(r"D:/projPaperNew/results/head_mixed_light_64/linear_p72.npz")


def rec(a, mask, H, W):
    o = np.full((H, W), np.nan)
    o[mask] = a.astype(np.float64)
    return o


for st in ("0004", "0028", "0166", "0191"):
    mask = z[f"mask_{st}"].astype(bool)
    H, W = mask.shape
    Y = rec(z[f"obs_{st}"], mask, H, W)
    Xg = rec(z[f"base_s1_{st}"], mask, H, W)
    Xm = rec(z[f"lamp_nerf_s1_{st}"], mask, H, W)
    ds = (Y - Xg) ** 2 - (Y - Xm) ** 2
    g = np.hypot(cv2.Sobel(np.nan_to_num(Y).astype(np.float32), cv2.CV_32F, 1, 0, 3),
                 cv2.Sobel(np.nan_to_num(Y).astype(np.float32), cv2.CV_32F, 0, 1, 3))
    edge = mask & (g > np.percentile(g[mask], 90))
    sil = mask & (ndimage.distance_transform_edt(mask.astype(np.float32)) <= 5)
    locm = ndimage.uniform_filter(np.nan_to_num(Y), 9)
    locs = np.sqrt(np.clip(ndimage.uniform_filter(np.nan_to_num(Y) ** 2, 9) - locm ** 2, 0, None))
    low = mask & (locs < 0.02 * np.nanmean(Y[mask]))
    tot = np.nansum(ds[mask])
    ss = np.sort(ds[mask])[::-1]
    print(st, "dSSE %.4g top0.1%% %.3f top1%% %.3f Xg_max %.2f" % (
        tot, ss[:max(len(ss) // 1000, 1)].sum() / tot, ss[:len(ss) // 100].sum() / tot,
        np.nanmax(Xg[mask])))
    for nm, m in (("sil", sil), ("edge", edge), ("low", low), ("clean", mask & ~sil & ~edge & ~low)):
        print("   %-5s n %6d share_d %.3f d/px %.4g" % (
            nm, int(m.sum()), np.nansum(ds[m]) / tot,
            np.nanmean(ds[m]) if m.sum() else 0.0))
    cap = np.nanpercentile(ds[mask], 99.0)
    dsc = np.minimum(ds, cap)
    print("   clipped p99 %.4g -> total %.4g" % (cap, np.nansum(dsc[mask])))
