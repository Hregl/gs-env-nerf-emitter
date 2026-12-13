"""§4.11 step 1: match 90- and 180-degree observations on the same surface points.

Reads the per-frame arrays saved by teapot_bc_grad_regions.py (contrib, hit,
mask, ref_lum) and the path dumps (for the camera direction wo), matches points
between the two groups within each coarse region by 3D distance and normal
angle, and reports:
  - matching coverage (fraction of each group's points that find a partner);
  - the mean per-pixel gradient contribution on matched ordinary pixels
    (excluding the top-10% highlights), per group, and how many pairs keep
    opposite signs;
  - the same split for highlight pixels.

Outputs: results/teapot_matched/{summary.json, pairs.npz}
"""
import json
import os

import numpy as np
from scipy.spatial import cKDTree

OUT = r"D:/projPaperNew/results/teapot_bc_regions"
MATCH = r"D:/projPaperNew/results/teapot_matched"
GT_MESH = r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply"
RADIUS = 0.01
NORMAL_DEG = 20.0
HIGHLIGHT_Q = 0.90


def read_ply_vertices(path):
    with open(path, "rb") as f:
        hdr = b""
        while True:
            line = f.readline()
            hdr += line
            if line.strip() == b"end_header":
                break
        h = hdr.decode("ascii", errors="ignore").splitlines()
        nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
        dt = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4"}
        props = []
        for l in h:
            if l.startswith("element face"):
                break
            if l.startswith("property"):
                p = l.split()
                props.append((p[-2], p[-1]))
        sizes = [np.dtype(dt[t]).itemsize for t, _ in props]
        buf = np.frombuffer(f.read(nv * sum(sizes)), dtype=np.uint8).reshape(nv, sum(sizes))
        V = np.zeros((nv, 3))
        names = [n for _, n in props]
        for j, nm in enumerate(("x", "y", "z")):
            k = names.index(nm)
            off = sum(sizes[:k])
            V[:, j] = buf[:, off:off + sizes[k]].copy().view(dt[props[k][0]]).ravel()
    return V


def main():
    os.makedirs(MATCH, exist_ok=True)
    frames = {}
    for f in sorted(os.listdir(OUT)):
        if f.startswith("frame_") and f.endswith(".npz"):
            with np.load(os.path.join(OUT, f)) as z:
                frames[int(z["j"][0])] = {"group": int(z["group"][0]),
                                          "contrib": z["contrib"], "hit": z["hit"],
                                          "mask": z["mask"], "ref_lum": z["ref_lum"]}
    groups = {90: [45, 55, 65, 75], 180: [90, 100, 110, 120]}
    V = read_ply_vertices(GT_MESH)
    tree_gt = cKDTree(V)

    def obs(group):
        pts, con, wo, idx, frame, reg = [], [], [], [], [], []
        return pts, con, wo, idx, frame, reg

    per = {90: [], 180: []}
    for g, js in groups.items():
        for j in js:
            fr = frames[j]
            m = fr["mask"]
            lum = fr["ref_lum"]
            thr = np.quantile(lum[m], HIGHLIGHT_Q)
            ys, xs = np.nonzero(m)
            for y, x in zip(ys, xs):
                p = fr["hit"][y, x]
                if not np.isfinite(p).all() or np.linalg.norm(p) == 0:
                    continue
                per[g].append({"p": p, "c": float(fr["contrib"][y, x]),
                               "hi": bool(lum[y, x] >= thr), "j": j, "y": y, "x": x})
    for g in (90, 180):
        print(g, "observations", len(per[g]))

    def normal_at(p):
        d, i = tree_gt.query(p)
        return V[i], float(d)

    # nearest-neighbour matching with normal agreement
    P90 = np.array([o["p"] for o in per[90]])
    P180 = np.array([o["p"] for o in per[180]])
    t180 = cKDTree(P180)
    t90 = cKDTree(P90)
    pairs = []
    for i, o in enumerate(per[90]):
        ds, ids = t180.query(o["p"], k=4)
        best = None
        n90, _ = normal_at(o["p"])
        for d, k in zip(np.atleast_1d(ds), np.atleast_1d(ids)):
            if d > RADIUS:
                break
            n180, _ = normal_at(P180[k])
            c = np.clip((n90 * n180).sum() / max(np.linalg.norm(n90) * np.linalg.norm(n180), 1e-12), -1, 1)
            ang = np.degrees(np.arccos(c))
            if ang <= NORMAL_DEG:
                best = (i, k, d, ang); break
        if best:
            pairs.append(best)
    # deduplicate partner index (keep closest)
    best_by_k = {}
    for i, k, d, ang in pairs:
        if k not in best_by_k or d < best_by_k[k][2]:
            best_by_k[k] = (i, k, d, ang)
    pairs = list(best_by_k.values())
    print("pairs", len(pairs), "coverage 90", len(pairs) / max(len(per[90]), 1),
          "180", len(pairs) / max(len(per[180]), 1))

    i90 = np.array([p[0] for p in pairs])
    i180 = np.array([p[1] for p in pairs])
    c90 = np.array([per[90][i]["c"] for i in i90])
    c180 = np.array([per[180][i]["c"] for i in i180])
    hi90 = np.array([per[90][i]["hi"] for i in i90])
    hi180 = np.array([per[180][i]["hi"] for i in i180])
    ordinary = (~hi90) & (~hi180)
    opp = (np.sign(c90) * np.sign(c180) < 0)

    def stat(sel, tag):
        if sel.sum() == 0:
            return None
        return {"n": int(sel.sum()), "mean90": float(c90[sel].mean()),
                "mean180": float(c180[sel].mean()),
                "diff": float(c90[sel].mean() - c180[sel].mean()),
                "frac_opposite_sign": float(opp[sel].mean()),
                "median90": float(np.median(c90[sel])),
                "median180": float(np.median(c180[sel]))}

    summary = {
        "radius": RADIUS, "normal_deg": NORMAL_DEG, "highlight_q": HIGHLIGHT_Q,
        "observations": {str(g): len(per[g]) for g in (90, 180)},
        "pairs": len(pairs),
        "coverage": {"90": len(pairs) / max(len(per[90]), 1),
                     "180": len(pairs) / max(len(per[180]), 1)},
        "ordinary": stat(ordinary, "ordinary"),
        "highlight": stat(~ordinary, "highlight"),
        "all": stat(np.ones(len(c90), bool), "all"),
        "min_partner_distance": float(min(p[2] for p in pairs)) if pairs else None,
        "median_partner_distance": float(np.median([p[2] for p in pairs])) if pairs else None,
        "median_normal_angle": float(np.median([p[3] for p in pairs])) if pairs else None,
    }
    print(json.dumps({k: v for k, v in summary.items() if k not in ("ordinary", "highlight", "all")}, indent=1))
    for k in ("ordinary", "highlight", "all"):
        print(k, summary[k])
    json.dump(summary, open(os.path.join(MATCH, "summary.json"), "w"), indent=2)
    if pairs:
        np.savez_compressed(os.path.join(MATCH, "pairs.npz"),
                            p90=P90[i90], p180=P180[i180], c90=c90, c180=c180,
                            hi90=hi90, hi180=hi180,
                            j90=np.array([per[90][i]["j"] for i in i90]),
                            j180=np.array([per[180][i]["j"] for i in i180]),
                            y90=np.array([per[90][i]["y"] for i in i90]),
                            x90=np.array([per[90][i]["x"] for i in i90]),
                            y180=np.array([per[180][i]["y"] for i in i180]),
                            x180=np.array([per[180][i]["x"] for i in i180]))
    print("wrote", MATCH)


if __name__ == "__main__":
    main()
