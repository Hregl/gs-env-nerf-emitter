"""§4.73: pairwise cross-view overlap with depth consistency (all 16 views)."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_prior_73"
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
N = 512


def project(P, c2w):
    W = np.linalg.inv(c2w)
    q = P @ W[:3, :3].T + W[:3, 3]
    ok = q[:, 2] > 1e-6
    u = -256.0 * q[:, 0] / np.where(ok, q[:, 2], 1) + 256.0
    v = -256.0 * q[:, 1] / np.where(ok, q[:, 2], 1) + 256.0
    return q, u, v, ok


def main():
    Z = {st: np.load(os.path.join(OUT, f"rayhits_{st}.npz")) for st in FRAMES}
    rows = []
    for a in FRAMES:
        A = Z[a]
        ha = A["hit"].reshape(-1)
        if not ha.any():
            continue
        pa = A["p"][ha].astype(np.float64)
        Ta = A["Tg"]
        for b in FRAMES:
            if a == b:
                continue
            B = Z[b]
            hb = B["hit"].reshape(-1)
            M = B["Tg"] @ np.linalg.inv(Ta)
            pb = pa @ M[:3, :3].T + M[:3, 3]
            q, u, v, ok = project(pb, B["c2w"].astype(np.float64))
            inb = ok & (u >= 0) & (u < N) & (v >= 0) & (v < N)
            ui = np.where(inb, u, 0).astype(int).clip(0, N - 1)
            vi = np.where(inb, v, 0).astype(int).clip(0, N - 1)
            idx = vi * N + ui
            pB = B["p"].reshape(-1, 3).astype(np.float64)[idx]
            R = B["c2w"][:3, :3].astype(np.float64); t = B["c2w"][:3, 3].astype(np.float64)
            zb = np.full(len(pb), np.nan)
            zb[inb] = (pB[inb] - t) @ R[:, 2]
            dok = inb & hb[idx] & np.isfinite(zb) & (np.abs(zb - q[:, 2]) < 0.01)
            rows.append((a, b, int(ha.sum()), float(dok.sum() / max(int(ha.sum()), 1))))
    rows.sort(key=lambda r: -r[3])
    print("top overlaps (A,B,frac of A hits depth-consistent in B):")
    for r in rows[:15]:
        print("  %s->%s  %.3f  (%d hits)" % (r[0], r[1], r[3], r[2]))
    json.dump([{"a": r[0], "b": r[1], "n": r[2], "frac": r[3]} for r in rows],
              open(os.path.join(OUT, "overlap_73.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
