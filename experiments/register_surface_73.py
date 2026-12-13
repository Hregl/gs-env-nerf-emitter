"""§4.73 registration: similarity transform of the SDF mesh to the masks.

Searches yaw, uniform scale and translation (plus chirality) maximising the
mean silhouette IoU over one probe view per rotation group.  The SDF grid is
assumed to map by a permutation of axes; both chiralities are tried.
"""
import json, os
import cv2
import numpy as np
from scipy.optimize import differential_evolution

OUT = r"D:/projPaperNew/results/head_prior_73"
FR = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
      "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
PROBE = ["0004", "0054", "0104", "0154"]
N = 512
F = 256.0


def make_proj(cams):
    W2C = {st: np.linalg.inv(np.array(cams[st]["c2w_canonical"])) for st in PROBE}

    def iou_for(V, st):
        W = W2C[st]
        P = V @ W[:3, :3].T + W[:3, 3]
        z = P[:, 2]
        ok = z > 1e-6
        u = 256.0 * P[:, 0] / np.where(ok, z, 1) + 256.0
        v = 256.0 - 256.0 * P[:, 1] / np.where(ok, z, 1)
        sel = ok & (u >= 0) & (u < N) & (v >= 0) & (v < N)
        m = np.zeros((N, N), bool)
        m[v[sel].astype(np.int64), u[sel].astype(np.int64)] = True
        g = MASKS[st]
        return float((m & g).sum()) / max(float((m | g).sum()), 1.0), m
    return iou_for


MASKS = {st: cv2.imread(os.path.join(OUT, "masks", st + ".png"), cv2.IMREAD_GRAYSCALE) > 127
         for st in PROBE}


def transform(V, x):
    yaw, s, tx, ty, tz = x
    c, sn = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    R = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    return (V - 0.5) * s @ R.T + 0.5 + np.array([tx, ty, tz])


def main():
    z = np.load(os.path.join(OUT, "surface_73.npz"))
    V0 = z["verts"].astype(np.float64)
    perm = tuple(int(p) for p in z["perm"])
    flips = tuple(int(f) for f in z["flips"])
    Vp = V0[:, perm] * np.array(flips) + (np.array(flips) < 0) * 1.0
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Vp), size=min(30000, len(Vp)), replace=False)
    Vs = Vp[idx]
    cams = json.load(open(os.path.join(OUT, "cameras_73.json")))["frames"]
    iou_for = make_proj(cams)
    results = []
    for chir in (1, -1):
        Vc = Vs.copy()
        if chir < 0:
            Vc[:, 2] = 1.0 - Vc[:, 2]
        def obj(x):
            V = transform(Vc, x)
            return -np.mean([iou_for(V, st)[0] for st in PROBE])
        de = differential_evolution(obj, bounds=[(-180, 180), (0.5, 1.8), (-0.3, 0.3),
                                                 (-0.3, 0.3), (-0.3, 0.3)],
                                    seed=1, maxiter=40, popsize=12, tol=1e-3,
                                    polish=False, workers=1)
        results.append((de.fun, chir, de.x))
        print("chir", chir, "best mean IoU %.4f" % (-de.fun), np.round(de.x, 3))
    fun, chir, x = min(results)
    print("CHOSEN chir", chir, "params", np.round(x, 3), "IoU", -fun)
    Vfull = Vp.copy()
    if chir < 0:
        Vfull[:, 2] = 1.0 - Vfull[:, 2]
    Vw = transform(Vfull, x)
    ious = {}
    # full per-view IoU
    W2C = {st: np.linalg.inv(np.array(cams[st]["c2w_canonical"])) for st in FR}
    for st in FR:
        W = W2C[st]
        P = Vw @ W[:3, :3].T + W[:3, 3]
        zz = P[:, 2]; ok = zz > 1e-6
        u = 256.0 * P[:, 0] / np.where(ok, zz, 1) + 256.0
        v = 256.0 - 256.0 * P[:, 1] / np.where(ok, zz, 1)
        sel = ok & (u >= 0) & (u < N) & (v >= 0) & (v < N)
        m = np.zeros((N, N), bool)
        m[v[sel].astype(int), u[sel].astype(int)] = True
        g = cv2.imread(os.path.join(OUT, "masks", st + ".png"), cv2.IMREAD_GRAYSCALE) > 127
        ious[st] = float((m & g).sum()) / max(float((m | g).sum()), 1.0)
    print("all IoU", {k: round(v, 4) for k, v in ious.items()})
    yaw, s, tx, ty, tz = x
    c, sn = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    R = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    Nw = (z["normals"][:, perm] * np.array(flips)) @ R.T
    np.savez_compressed(os.path.join(OUT, "surface_73_reg.npz"),
                        verts=Vw.astype(np.float32), faces=z["faces"],
                        normals=Nw.astype(np.float32))
    json.dump({"chir": chir, "params": list(map(float, x)), "iou": ious},
              open(os.path.join(OUT, "surface_73_reg.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
