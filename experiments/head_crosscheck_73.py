"""§4.73 cross-frame check: A -> B -> A with camera-space depth (not ray t).

Ray t is parametric along a non-normalised sampling direction; the depth test
uses camera-space z of the hit points instead.  Projections use the fitted
pinhole coefficients from the per-frame reprojection (u = -256 X + 256,
v = -256 Y + 256, rms 0.00).
"""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_prior_73"
N = 512


def load(st):
    z = np.load(os.path.join(OUT, f"rayhits_{st}.npz"))
    return z


def main():
    rep = json.load(open(os.path.join(OUT, "rayhits_73.json")))
    cams = json.load(open(os.path.join(OUT, "cameras_73.json")))["frames"]
    for a, b in (("0016", "0141"), ("0141", "0016")):
        A, B = load(a), load(b)
        Ta, Tb = A["Tg"], B["Tg"]
        ha = A["hit"].reshape(-1); hb = B["hit"].reshape(-1)
        pa = A["p"][ha].astype(np.float64)
        M = Tb @ np.linalg.inv(Ta)
        pb = pa @ M[:3, :3].T + M[:3, 3]
        c2w_b = Tb @ np.array(cams[b]["c2w_canonical"], np.float64)
        Wb = np.linalg.inv(c2w_b)
        q = pb @ Wb[:3, :3].T + Wb[:3, 3]
        X = q[:, 0] / np.where(q[:, 2] != 0, q[:, 2], 1)
        Y = q[:, 1] / np.where(q[:, 2] != 0, q[:, 2], 1)
        cu = np.array(rep["frames"][b]["reproj"]["u_coef"]); cv = np.array(rep["frames"][b]["reproj"]["v_coef"])
        Aa = np.stack([X, Y, np.ones_like(X)], 1)
        u = Aa @ cu; v = Aa @ cv
        inb = (q[:, 2] > 1e-6) & (u >= 0) & (u < N) & (v >= 0) & (v < N)
        ui = np.where(inb, u, 0).astype(int).clip(0, N - 1)
        vi = np.where(inb, v, 0).astype(int).clip(0, N - 1)
        idxb = vi * N + ui
        pb_hit = B["p"].reshape(-1, 3)[idxb].astype(np.float64)
        zb = (pb_hit - c2w_b[:3, 3]) @ c2w_b[:3, 2]
        zq = q[:, 2]
        depth_ok = inb & hb[idxb] & (np.abs(zb - zq) < 0.01)
        # back to A for the depth-consistent points
        Mi = np.linalg.inv(M)
        back = pb_hit[depth_ok] @ Mi[:3, :3].T + Mi[:3, 3]
        c2w_a = Ta @ np.array(cams[a]["c2w_canonical"], np.float64)
        Wa = np.linalg.inv(c2w_a)
        qa = back @ Wa[:3, :3].T + Wa[:3, 3]
        Xa = qa[:, 0] / qa[:, 2]; Ya = qa[:, 1] / qa[:, 2]
        Aaa = np.stack([Xa, Ya, np.ones_like(Xa)], 1)
        cua = np.array(rep["frames"][a]["reproj"]["u_coef"]); cva = np.array(rep["frames"][a]["reproj"]["v_coef"])
        ua = Aaa @ cua; va = Aaa @ cva
        pa_px = A["pos"][ha][depth_ok] * N
        err = np.sqrt((ua - pa_px[:, 0]) ** 2 + (va - pa_px[:, 1]) ** 2)
        print("%s->%s: hits %d, projected %d, depth-ok %d (%.3f), round-trip median %.3f px p95 %.3f" % (
            a, b, int(ha.sum()), int(inb.sum()), int(depth_ok.sum()),
            depth_ok.sum() / max(int(inb.sum()), 1),
            float(np.median(err)) if len(err) else -1,
            float(np.percentile(err, 95)) if len(err) else -1))
        rep.setdefault("cross", {})[f"{a}_{b}"] = {
            "hits": int(ha.sum()), "projected": int(inb.sum()), "depth_ok": int(depth_ok.sum()),
            "depth_ok_frac": float(depth_ok.sum() / max(int(inb.sum()), 1)),
            "roundtrip_median_px": float(np.median(err)) if len(err) else None,
            "roundtrip_p95_px": float(np.percentile(err, 95)) if len(err) else None}
        # depth-error distribution on projected points (before threshold)
        de = np.abs(zb - zq)[inb]
        print("   depth |err| median %.4f p90 %.4f" % (float(np.median(de)) if len(de) else -1,
                                                       float(np.percentile(de, 90)) if len(de) else -1))
    json.dump(rep, open(os.path.join(OUT, "rayhits_73.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
