"""§4.73 reading 3 on a chosen cross-group pair: A -> B -> A with depth."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_prior_73"
N = 512


def project(P, c2w):
    W = np.linalg.inv(c2w)
    q = P @ W[:3, :3].T + W[:3, 3]
    ok = q[:, 2] > 1e-6
    u = -256.0 * q[:, 0] / np.where(ok, q[:, 2], 1) + 256.0
    v = -256.0 * q[:, 1] / np.where(ok, q[:, 2], 1) + 256.0
    return q, u, v, ok


def run(a, b, tol=0.01):
    A = np.load(os.path.join(OUT, f"rayhits_{a}.npz"))
    B = np.load(os.path.join(OUT, f"rayhits_{b}.npz"))
    Ta, Tb = A["Tg"], B["Tg"]
    ha = A["hit"].reshape(-1); hb = B["hit"].reshape(-1)
    pa = A["p"][ha].astype(np.float64)
    M = Tb @ np.linalg.inv(Ta)
    pb = pa @ M[:3, :3].T + M[:3, 3]
    cb = B["c2w"].astype(np.float64)
    q, u, v, ok = project(pb, cb)
    inb = ok & (u >= 0) & (u < N) & (v >= 0) & (v < N)
    ui = np.where(inb, u, 0).astype(int).clip(0, N - 1)
    vi = np.where(inb, v, 0).astype(int).clip(0, N - 1)
    idx = vi * N + ui
    pB = B["p"].reshape(-1, 3).astype(np.float64)[idx]
    R = cb[:3, :3]; t = cb[:3, 3]
    zb = np.full(len(pb), np.nan); zb[inb] = (pB[inb] - t) @ R[:, 2]
    de = np.abs(zb - q[:, 2])
    dok = inb & hb[idx] & np.isfinite(de) & (de < tol)
    # round trip with B's hit points
    Mi = np.linalg.inv(M)
    back = pB[dok] @ Mi[:3, :3].T + Mi[:3, 3]
    ca = A["c2w"].astype(np.float64)
    qa, ua, va, oka = project(back, ca)
    pa_px = A["pos"][ha][dok] * N
    err = np.sqrt((ua - pa_px[:, 0]) ** 2 + (va - pa_px[:, 1]) ** 2)
    print("%s->%s: hits %d projected %d depth-ok %d (%.3f) | depth err median %.4f p90 %.4f | "
          "round-trip median %.3f px p95 %.3f (n=%d)" % (
              a, b, int(ha.sum()), int(inb.sum()), int(dok.sum()),
              dok.sum() / max(int(ha.sum()), 1),
              float(np.nanmedian(de[inb])), float(np.nanpercentile(de[inb], 90)),
              float(np.median(err)) if len(err) else -1,
              float(np.percentile(err, 95)) if len(err) else -1, len(err)))
    return {"hits": int(ha.sum()), "projected": int(inb.sum()), "depth_ok": int(dok.sum()),
            "depth_ok_frac": float(dok.sum() / max(int(ha.sum()), 1)),
            "depth_err_median": float(np.nanmedian(de[inb])),
            "roundtrip_median_px": float(np.median(err)) if len(err) else None}


def main():
    rep = {}
    for a, b in (("0028", "0191"), ("0191", "0028"), ("0116", "0141"), ("0091", "0054")):
        rep[f"{a}_{b}"] = run(a, b)
    json.dump(rep, open(os.path.join(OUT, "crosspairs_73.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
