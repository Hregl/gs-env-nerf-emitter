"""§5.5 §6: independent §5.4 errata (LPIPS, point estimates, Q1 stand, shares,
core/ring with both seeds, calibration convergence)."""
import json
import os
import sys

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np

R54 = r"D:/projPaperNew/results/head_radial_54"
OUT = r"D:/projPaperNew/results/head_capacity_55"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
Y = np.array([0.2126, 0.7152, 0.0722])
KEYS = ("0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191"
        .split())


def obs(stem):
    img = cv2.imread(os.path.join(DATA, "images", stem + ".exr"),
                     cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", stem + ".png"), cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    mask = m > 127
    lum = img @ Y
    core = (~mask) & (lum > 20)
    rings = {}
    for k in (5, 15):
        dil = cv2.dilate(core.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        rings[k] = dil & ~core & ~mask
    return mask, lum, core, rings


def core_ring_both_seeds(host):
    zs = {L: np.load(os.path.join(R54, "eval", f"raw_{host}_{L}.npz")) for L in "ABCL"}
    acc = {L: {"core": [], "ring15": [], "ring5": []} for L in "ABCL"}
    for stem in KEYS:
        mask, lum, core, rings = obs(stem)
        for L, z in zs.items():
            preds = [np.asarray(z[f"{stem}_{s}"].astype(np.float64)) @ Y for s in ("1", "1001")
                     if f"{stem}_{s}" in z]
            if not preds:
                continue
            pred = np.mean(preds, 0)
            for name, m in (("core", core), ("ring15", rings[15]), ("ring5", rings[5])):
                if m.sum() == 0:
                    continue
                acc[L][name].append(float(((pred[m] - lum[m]) ** 2).mean()))
    return {f"{L}_{n}": float(np.mean(v)) for L, d in acc.items() for n, v in d.items() if v}


def main():
    rep = {}
    # 1. LPIPS presence and values
    lp = {}
    for h in ("gs", "nerf"):
        for L in "ABCL":
            d = json.load(open(os.path.join(R54, "eval", f"{h}_{L}.json")))
            v = np.array([[d["frames"][k]["seeds"][s]["lpips"] for s in ("1", "1001")]
                          for k in d["frames"]])
            lp[f"{h}_{L}"] = {"mean": float(v.mean()), "seed": v.mean(0).tolist()}
    rep["lpips"] = lp
    # 2. paired point estimates (no bootstrap)
    pe = {}
    for h in ("gs", "nerf"):
        A = json.load(open(os.path.join(R54, "eval", f"{h}_A.json")))
        for L in "BCL":
            B = json.load(open(os.path.join(R54, "eval", f"{h}_{L}.json")))
            d = np.array([np.mean([B["frames"][k]["seeds"][s]["psnr"]
                                   - A["frames"][k]["seeds"][s]["psnr"] for s in ("1", "1001")])
                          for k in A["frames"]])
            pe[f"{h}_{L}-A"] = float(d.mean())
    rep["paired_point_estimates"] = pe
    # 3. Q1 stand (from checks55)
    rep["q1_stand"] = json.load(open(os.path.join(OUT, "checks55.json")))["q1"]
    # 4. Y-weighted shares (from the audit)
    au = json.load(open(os.path.join(OUT, "local_audit55.json")))
    rep["Y_share"] = {k: au["energy"]["q_calib_gs"][k]["Y_share"] for k in "ABCL"}
    rep["g"] = au["energy"]["g"]
    # 5. core/ring with both seeds
    rep["core_ring_both_seeds"] = {h: core_ring_both_seeds(h) for h in ("gs", "nerf")}
    # 6. calibration convergence
    q = json.load(open(os.path.join(R54, "q_calib_gs.json")))
    nb = [v["nband"] for v in q["frames"].values()]
    rep["calibration"] = {"nband": {int(x): nb.count(x) for x in set(nb)},
                          "converged": int(sum(v["converged"] for v in q["frames"].values())),
                          "seed_max": float(max(v["seed_rel_diff"] for v in q["frames"].values()))}
    json.dump(rep, open(os.path.join(OUT, "errata55.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("paired_point_estimates", "calibration")}, indent=1))
    print("LPIPS C-A gs", lp["gs_C"]["mean"] - lp["gs_A"]["mean"],
          "nerf", lp["nerf_C"]["mean"] - lp["nerf_A"]["mean"])
    for h in ("gs", "nerf"):
        cr = rep["core_ring_both_seeds"][h]
        print(h, {k: round(cr[k], 1) for k in sorted(cr)})
    print("DONE")


if __name__ == "__main__":
    main()
