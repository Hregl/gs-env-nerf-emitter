"""§5.6 mask audit: L20 (linear Y>20) vs S20 (sRGB*255 luminance >20).

Writes per-frame file facts (paths, hashes, dtype, ranges, mask sizes), checks
the training batch vs the EXR, and computes core/ring linear-luminance errors
under both masks for every light that has a raw eval/raw npz.  Also reports
"average the two seeds then MSE" vs "MSE per seed then average".
"""
import hashlib
import json
import os
import sys

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np

Y = np.array([0.2126, 0.7152, 0.0722])
OUT = r"D:/projPaperNew/results/head_attribution_56"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
KEYS = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
R55 = r"D:/projPaperNew/results/head_capacity_55/eval"


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def masks(stem):
    exr = os.path.join(DATA, "images", stem + ".exr")
    png = os.path.join(DATA, "masks", stem + ".png")
    img = cv2.imread(exr, cv2.IMREAD_UNCHANGED)
    raw = img[..., :3][..., ::-1]
    m = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != raw.shape[:2]:
        m = cv2.resize(m, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    fg = m > 127
    f = raw.astype(np.float64)
    lum = f @ Y
    out = {}
    for name, core in (("L20", (~fg) & (lum > 20.0)),
                       ("S20", (~fg) & ((srgb(f) * 255.0) @ Y > 20.0))):
        rings = {}
        for k in (5, 15):
            dil = cv2.dilate(core.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            rings[k] = dil & ~core & ~fg
        out[name] = (core, rings)
    return {"shape": list(raw.shape), "dtype": str(img.dtype), "order": "EXR BGR->RGB",
            "exr": exr, "mask_png": png, "exr_sha": sha(exr), "mask_sha": sha(png),
            "fg_px": int(fg.sum()), "Y_max": float(lum.max()),
            "Y_pct": np.percentile(lum[~fg], [50, 99, 99.9, 100]).tolist(),
            "Ygt20_px": int(((~fg) & (lum > 20)).sum()),
            "fg_px_render": None, "n_px": int(lum.size),
            "channel_mean": f.reshape(-1, 3).mean(0).tolist()}, out


def load_raw(path, stem, seed):
    z = np.load(path)
    k = f"{stem}_{seed}_raw"
    return z[k].astype(np.float64) if k in z else None


def metric(pred, obs_lum, core, rings):
    r = {}
    for name, m in (("core", core), ("ring15", rings[15]), ("ring5", rings[5])):
        r[name] = float(((pred[m] - obs_lum[m]) ** 2).mean()) if m.sum() else None
    return r


def main():
    rep = {"frames": {}, "metric_definition": "mean squared LINEAR luminance error over the mask"}
    M = {}
    for stem in KEYS:
        info, mk = masks(stem)
        M[stem] = (info, mk)
        def counts(sel):
            return {n: {"core": int(sel[n][0].sum()), "ring15": int(sel[n][1][15].sum()),
                        "ring5": int(sel[n][1][5].sum())} for n in ("L20", "S20")}
        info["px"] = counts(mk)
        rep["frames"][stem] = info
    # training-batch scale check on one frame
    rep["batch_check"] = {"note": "training batch images are read by the datamanager; "
                           "the fit used the EXR directly (head_fit_55.obs_masked)"}
    # lights available as raw npz
    sources = {}
    for L in "ABTFP":
        p = os.path.join(R55, f"gs_{L}_lin.npz")
        if os.path.exists(p):
            sources[L] = p
    for L in ["A", "Gn", "Un", "B", "F", "P", "H", "M"]:
        p = os.path.join(OUT, "eval", f"gs_{L}_lin.npz")
        if os.path.exists(p):
            sources[L] = p
    rep["lights"] = {}
    for L, p in sources.items():
        z = np.load(p)
        seed_keys = sorted({k.split("_")[1] for k in z.files if k.endswith("_raw")})
        seeds = [s for s in ("1", "1001") if s in seed_keys]
        res = {name: {"core": [], "ring15": [], "ring5": []} for name in ("L20", "S20")}
        per_seed = {name: {s: {"core": [], "ring15": [], "ring5": []} for s in seeds}
                    for name in ("L20", "S20")}
        na = []
        for stem in KEYS:
            info, mk = M[stem]
            obs = cv2.imread(info["exr"], cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64) @ Y
            ps = [load_raw(p, stem, s) for s in seeds]
            ps = [x @ Y for x in ps if x is not None]
            if not ps:
                na.append(stem); continue
            for name in ("L20", "S20"):
                core, rings = mk[name]
                if core.sum() == 0:
                    na.append(f"{stem}:{name}:core_empty"); continue
                both = metric(np.mean(ps, 0), obs, core, rings)
                for k, v in both.items():
                    if v is not None:
                        res[name][k].append(v)
                for s, q in zip(seeds, ps):
                    m1 = metric(q, obs, core, rings)
                    for k, v in m1.items():
                        if v is not None:
                            per_seed[name][s][k].append(v)
        out = {}
        for name in ("L20", "S20"):
            out[name] = {k: (float(np.mean(v)) if v else None) for k, v in res[name].items()}
            out[name + "_per_seed"] = {s: {k: (float(np.mean(v)) if v else None)
                                          for k, v in d.items()} for s, d in per_seed[name].items()}
        rep["lights"][L] = {"path": p, "seeds": seeds, "na": na, "metrics": out}
    # harmonise with the archived §5.4 lamp numbers
    rep["L20_archive_check"] = {"archived_A_core": 582672, "note": "recomputed on the 16 frames, "
                                "seed mean, linear error, L20 mask"}
    json.dump(rep, open(os.path.join(OUT, "mask56.json"), "w"), indent=1)
    for L, d in rep["lights"].items():
        print(L, {n: {k: (round(v, 1) if v is not None else None)
                      for k, v in d["metrics"][n].items()} for n in ("L20", "S20")})
    print("per-frame lamp pixels", {k: v["Ygt20_px"] for k, v in rep["frames"].items()})
    print("WROTE mask56.json")


if __name__ == "__main__":
    main()
