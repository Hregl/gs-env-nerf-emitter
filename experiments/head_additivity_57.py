"""§5.7 fix #3: N/R additivity on all four diagnostic frames, both hosts,
seed 1, plus the reproducible foreground-SSE share of the ellipse-affected
pixels.  Everything is read from the archived §5.6 raw arrays (256 spp,
seed 1, float16 storage) except M on 0104, which also exists in the §5.6
raw56 merge.  No renders here.
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

OUT = r"D:/projPaperNew/results/head_cross_57"
R56 = r"D:/projPaperNew/results/head_attribution_56"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
FRAMES = ("0104", "0116", "0128", "0141")
Y = np.array([0.2126, 0.7152, 0.0722])


def load(path, stem, seed=1):
    z = np.load(path)
    k = f"{stem}_{seed}_raw"
    return z[k].astype(np.float64) if k in z else None


def rel(x, y, m):
    num = np.abs(x[m] - y[m]).sum()
    den = np.abs(y[m]).sum()
    return {"rel_l1": float(num / max(den, 1e-30)),
            "abs_mean": float(np.abs(x[m] - y[m]).mean()),
            "max": float(np.abs(x[m] - y[m]).max()),
            "den": float(den), "n": int(m.sum())}


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"protocol": "256 spp, seed 1, float16 raw; A,N,M,R from the same "
                       "formal renderer and seed sequences",
           "frames": {}, "sse_share": {}, "old_951_848": {
               "status": "unverified",
               "note": "the §5.6 95.1%/84.8% values are not reproducible from the "
                       "archived arrays under the changed-pixel, foreground, linear-"
                       "luminance definitions; direct per-seed values are reported here"}}
    for host in ("gs", "nerf"):
        A = np.load(os.path.join(R56, "eval", f"{host}_A_lin.npz"))
        M = np.load(os.path.join(R56, "eval", f"{host}_M_lin.npz"))
        N = os.path.join(R56, "raw56", f"{host}_N_lin.npz")
        R = os.path.join(R56, "raw56", f"{host}_R_lin.npz")
        rep["frames"][host] = {}
        for stem in FRAMES:
            a = A[f"{stem}_1_raw"].astype(np.float64)
            n = load(N, stem)
            m = load(os.path.join(R56, "raw56", f"{host}_M_lin.npz"), stem)
            if m is None:
                m = M[f"{stem}_1_raw"].astype(np.float64)
            r = load(R, stem)
            if n is None or m is None or r is None:
                rep["frames"][host][stem] = {"status": "missing",
                                             "N": n is not None, "M": m is not None,
                                             "R": r is not None}
                continue
            fg = cv2.imread(os.path.join(DATA, "masks", stem + ".png"),
                            cv2.IMREAD_GRAYSCALE) > 127
            obj = {}
            for name, mm in (("all", np.ones_like(fg)), ("fg", fg)):
                obj[name] = {"A_plus_N_vs_M_plus_R": rel(n + a, m + r, mm)}
            obj["max_abs"] = float(np.abs((a + n) - (m + r)).max())
            rep["frames"][host][stem] = obj

    # reproducible SSE accounting on both seeds
    for host in ("gs", "nerf"):
        rep["sse_share"][host] = {}
        for stem in FRAMES:
            rec = {}
            obs = cv2.imread(os.path.join(DATA, "images", stem + ".exr"),
                             cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
            fg = cv2.imread(os.path.join(DATA, "masks", stem + ".png"),
                            cv2.IMREAD_GRAYSCALE) > 127
            for seed in (1, 1001):
                A = np.load(os.path.join(R56, "eval", f"{host}_A_lin.npz"))[f"{stem}_{seed}_raw"].astype(np.float64)
                M = np.load(os.path.join(R56, "eval", f"{host}_M_lin.npz"))[f"{stem}_{seed}_raw"].astype(np.float64)
                ch = np.abs(M - A).max(-1) > 1e-6
                eA = (A @ Y - obs @ Y) ** 2
                eM = (M @ Y - obs @ Y) ** 2
                rec[str(seed)] = {
                    "changed_px": int(ch.sum()),
                    "changed_fg_px": int((ch & fg).sum()),
                    "sse_share_of_changed_in_fg": float(eA[fg & ch].sum() / max(eA[fg].sum(), 1e-30)),
                    "sse_removed_on_changed_fg": float(1 - eM[fg & ch].sum() / max(eA[fg & ch].sum(), 1e-30)),
                    "sse_removed_on_fg": float(1 - eM[fg].sum() / max(eA[fg].sum(), 1e-30)),
                    "mean_sq_err_A": float(eA[fg].mean()), "mean_sq_err_M": float(eM[fg].mean())}
            rep["sse_share"][host][stem] = rec
    json.dump(rep, open(os.path.join(OUT, "additivity57.json"), "w"), indent=1)
    for host in ("gs", "nerf"):
        for stem in FRAMES:
            d = rep["frames"][host][stem]
            if "all" in d:
                print(host, stem, "all rel_l1 %.2e fg %.2e max %.2e" %
                      (d["all"]["A_plus_N_vs_M_plus_R"]["rel_l1"],
                       d["fg"]["A_plus_N_vs_M_plus_R"]["rel_l1"], d["max_abs"]))
    print("WROTE additivity57.json")


if __name__ == "__main__":
    main()
