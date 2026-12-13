"""§4.72 step 1: regional accounting of the lamp-face swap (zero training).

Loads the §4.64 mixed-mode linear maps produced for all 16 internal frames
(modes base / shellgs / lamp_nerf, seed 1) and labels, within the foreground:

  penumbra  0.1 < L_n < 0.9 within 15 px of the L_n = 0.5 contour
  full-lit  L_n >= 0.9
  shadow    L_n <= 0.1
  other     the rest (includes exclusions)

with L_n = (base - shellgs) / p95 over the body, and exclusions: 5 px
silhouette band, observed-gradient pixels above p90, and pixels whose 9x9
observed local std is below 2% of the mean.  Then per class: pixel counts,
mean and summed dSSE = (Y - X_gs)^2 - (Y - X_mix)^2, and shares; plus the
GS-vs-NeRF penumbra boundary signed offset (displacement stability).
"""
import json, os
import cv2
import numpy as np
from scipy import ndimage

OUT = r"D:/projPaperNew/results/head_mixed_light_64"
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
SIL_PX, EDGE_P90, LOWC_FRAC, BAND_PX = 5, 90.0, 0.02, 15.0


def rec(a, mask, shape):
    out = np.full(shape, np.nan, np.float64)
    out[mask] = a.astype(np.float64)
    return out


def class_stats(d, mask_cls, dss, sse_g, sse_m):
    n = int(mask_cls.sum())
    return {"n": n,
            "d_sse_sum": float(np.nansum(dss[mask_cls])) if n else 0.0,
            "d_sse_mean": float(np.nanmean(dss[mask_cls])) if n else None,
            "sse_gs_mean": float(np.nanmean(sse_g[mask_cls])) if n else None,
            "sse_mix_mean": float(np.nanmean(sse_m[mask_cls])) if n else None}


def main():
    z = np.load(os.path.join(OUT, "linear_p72.npz"))
    rep = json.load(open(os.path.join(OUT, "p72.json")))
    res = {"frames": {}, "pooled": {}}
    tot = {"n": 0, "d": 0.0}
    keys = ("penumbra", "full_lit", "shadow", "other", "excluded")
    pool = {k: {"n": 0, "d": 0.0, "sg": 0.0, "sm": 0.0} for k in keys}
    disp = []
    for st in FRAMES:
        if f"mask_{st}" not in z:
            print("missing", st)
            continue
        mask = z[f"mask_{st}"].astype(bool)
        H, W = mask.shape
        Y = rec(z[f"obs_{st}"], mask, (H, W))
        Xg = rec(z[f"base_s1_{st}"], mask, (H, W))
        Xm = rec(z[f"lamp_nerf_s1_{st}"], mask, (H, W))
        S = rec(z[f"shellgs_s1_{st}"], mask, (H, W))
        Lg = np.clip(Xg - S, 0, None)
        Lref = float(np.nanpercentile(Lg[mask], 95))
        if not np.isfinite(Lref) or Lref <= 1e-9:
            print(st, "no lamp contribution on body; Lref", Lref)
            res["frames"][st] = {"group": rep["frames"][st]["group"], "no_lamp": True}
            continue
        Ln = np.clip(Lg / Lref, 0, 1.2)
        mp = mask.astype(np.float32)
        sil = mask & (ndimage.distance_transform_edt(mp) <= SIL_PX)
        gy = cv2.Sobel(np.nan_to_num(Y).astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gx = cv2.Sobel(np.nan_to_num(Y).astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        g = np.hypot(gx, gy)
        edge = mask & (g > np.percentile(g[mask], EDGE_P90))
        locm = ndimage.uniform_filter(np.nan_to_num(Y), 9)
        locs = np.sqrt(np.clip(ndimage.uniform_filter(np.nan_to_num(Y) ** 2, 9) - locm ** 2, 0, None))
        lowc = mask & (locs < LOWC_FRAC * float(np.nanmean(Y[mask])))
        excl = sil | edge | lowc
        Ls = cv2.GaussianBlur(Ln.astype(np.float32), (0, 0), 2.0).astype(np.float64)
        A = (Ls > 0.5) & mask
        d_in = ndimage.distance_transform_edt(A)
        d_out = ndimage.distance_transform_edt(~A)
        dist = np.where(A, d_in, d_out)
        pen = mask & ~excl & (Ln > 0.1) & (Ln < 0.9) & (dist <= BAND_PX)
        lit = mask & ~excl & (Ln >= 0.9)
        shad = mask & ~excl & (Ln <= 0.1)
        oth = mask & ~(pen | lit | shad)
        dss = (Y - Xg) ** 2 - (Y - Xm) ** 2
        sg = (Y - Xg) ** 2
        sm = (Y - Xm) ** 2
        rec_f = {"group": rep["frames"][st]["group"], "n_px": int(mask.sum()),
                 "Lref": Lref, "excluded_n": int((excl & mask).sum())}
        cls = {"penumbra": pen, "full_lit": lit, "shadow": shad,
               "other": oth & ~excl, "excluded": excl & mask}
        dsum_total = float(np.nansum(dss[mask]))
        for k, m in cls.items():
            s = class_stats(dss, m, dss, sg, sm)
            s["share_px"] = s["n"] / max(int(mask.sum()), 1)
            s["share_d_sse"] = (s["d_sse_sum"] / dsum_total) if dsum_total else None
            rec_f[k] = s
            pool[k]["n"] += s["n"]; pool[k]["d"] += s["d_sse_sum"]
            if s["n"]:
                pool[k]["sg"] += float(np.nansum(sg[m])); pool[k]["sm"] += float(np.nansum(sm[m]))
        Ln_nerf = np.clip((Xm - S) / Lref, 0, 1.2)
        Ls_n = cv2.GaussianBlur(Ln_nerf.astype(np.float32), (0, 0), 2.0).astype(np.float64)
        B = (Ls_n > 0.5) & mask
        sd_n = np.where(B, ndimage.distance_transform_edt(B), -ndimage.distance_transform_edt(~B))
        cont = mask & (dist <= 1.0)
        off = float(np.nanmean(sd_n[cont])) if cont.any() else None
        rec_f["contour_px"] = int(cont.sum())
        rec_f["offset_px_mean"] = off
        rec_f["offset_px_median"] = float(np.nanmedian(sd_n[cont])) if cont.any() else None
        disp.append((st, rec_f["group"], off, int(cont.sum())))
        rec_f["d_sse_total"] = dsum_total
        rec_f["sse_gs_mean"] = float(np.nanmean(sg[mask]))
        rec_f["sse_mix_mean"] = float(np.nanmean(sm[mask]))
        rec_f["db_equiv"] = (10 * np.log10(rec_f["sse_gs_mean"] / rec_f["sse_mix_mean"])
                             if rec_f["sse_mix_mean"] > 0 else None)
        res["frames"][st] = rec_f
        tot["n"] += int(mask.sum()); tot["d"] += dsum_total
        if st in ("0004", "0028", "0166"):
            vis = np.zeros((H, W, 3), np.float32)
            yv = np.nan_to_num(Y); yv = yv / max(float(np.percentile(yv[mask], 99)), 1e-9)
            for c in range(3):
                vis[..., c] = np.clip(yv, 0, 1) * 0.6
            vis[pen] = [1, 0, 0]; vis[lit] = [0, 1, 0]; vis[shad] = [0, 0, 1]
            vis[excl & mask] *= 0.35
            cv2.imwrite(os.path.join(OUT, f"diag72_{st}.png"),
                        (np.clip(vis, 0, 1)[..., ::-1] * 255).astype(np.uint8))
            lnv = np.zeros((H, W), np.float32); lnv[mask] = np.clip(Ln[mask], 0, 1)
            cv2.imwrite(os.path.join(OUT, f"diag72_ln_{st}.png"),
                        (np.clip(lnv, 0, 1) * 255).astype(np.uint8))
        print("%s g%-3s pen %6d (%.3f of px) dSSE %+9.3g (%.3f of tot) | lit %6d shad %6d "
              "excl %6d | fg dB %+.3f | off %s" % (
                  st, rec_f["group"], rec_f["penumbra"]["n"], rec_f["penumbra"]["share_px"],
                  rec_f["penumbra"]["d_sse_sum"],
                  rec_f["penumbra"]["share_d_sse"] or 0.0,
                  rec_f["full_lit"]["n"], rec_f["shadow"]["n"], rec_f["excluded_n"],
                  rec_f["db_equiv"] or 0.0,
                  "None" if off is None else "%+.2f" % off), flush=True)
    res["pooled"] = {"n_px": tot["n"], "d_sse_sum": tot["d"]}
    for k, v in pool.items():
        v["share_px"] = v["n"] / max(tot["n"], 1)
        v["share_d_sse"] = (v["d"] / tot["d"]) if tot["d"] else None
        v["d_per_px"] = (v["d"] / v["n"]) if v["n"] else None
        v["db_equiv_class"] = (10 * np.log10(v["sg"] / v["sm"]) if v["sm"] > 0 else None)
        res["pooled"][k] = v
    # displacement stability by group
    by = {}
    for st, g, off, n in disp:
        if off is None:
            continue
        by.setdefault(g, []).append(off)
    res["offset_by_group"] = {str(g): {"mean": float(np.mean(v)), "median": float(np.median(v)),
                                       "n_frames": len(v), "signs": int(sum(1 for x in v if x > 0))}
                              for g, v in by.items()}
    vals = [o for _, _, o, _ in disp if o is not None]
    res["offset_overall"] = {"mean": float(np.mean(vals)) if vals else None,
                             "median": float(np.median(vals)) if vals else None,
                             "n": len(vals), "signs": int(sum(1 for x in vals if x > 0)) if vals else 0}
    json.dump(res, open(os.path.join(OUT, "penumbra72.json"), "w"), indent=2)
    print("pooled:", json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                      for kk, vv in v.items()}
                                 for k, v in res["pooled"].items() if isinstance(v, dict)}, indent=0))
    print("pooled total dSSE %.6g over %d px" % (res["pooled"]["d_sse_sum"], res["pooled"]["n_px"]))
    print("offset by group:", json.dumps(res["offset_by_group"]))
    print("offset overall:", json.dumps(res["offset_overall"]))
    print("DONE")


if __name__ == "__main__":
    main()
