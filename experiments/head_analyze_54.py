"""§5.4 §4-5: paired analysis of the four lights on the two frozen objects.

Reads the 8 evaluation JSONs, forms per-frame paired deltas (seed-averaged),
groups by rotation group, bootstraps frames within groups (10,000 draws) for
a descriptive 95 % interval, and computes the core / ring linear luminance
MSE on the un-denoised images (core = observed background luminance > 20,
ring = 15 px dilation, plus the 5 px historical variant).
"""
import glob
import json
import os
import sys

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"   # before cv2
import cv2
import numpy as np

OUT = r"D:/projPaperNew/results/head_radial_54"
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
HOSTS = ("gs", "nerf")
LIGHTS = ("A", "B", "C", "L")
PAIRS = (("C", "A"), ("B", "A"), ("L", "A"), ("C", "B"), ("C", "L"))


def load(host, light):
    p = os.path.join(OUT, "eval", f"{host}_{light}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def per_frame(rep, seed=("1", "1001")):
    rows = {}
    for stem, r in rep["frames"].items():
        vals = [r["seeds"][s] for s in seed if s in r["seeds"]]
        if not vals:
            continue
        rows[stem] = {"group": r["group"],
                      "psnr": float(np.mean([v["psnr"] for v in vals])),
                      "fg": float(np.mean([v["fg_srgb_psnr"] for v in vals])),
                      "mae": float(np.mean([v["fg_srgb_mae"] for v in vals])),
                      "ssim": float(np.mean([v.get("ssim", np.nan) for v in vals])),
                      "seeds": {s: r["seeds"][s] for s in r["seeds"]}}
    return rows


def paired(rows_a, rows_b, key):
    d = {}
    for s in rows_a:
        if s in rows_b:
            d[s] = rows_a[s][key] - rows_b[s][key]
    return d


def boot_ci(d, rows, draws=10000, seed=0):
    rng = np.random.default_rng(seed)
    groups = {}
    for s, v in d.items():
        groups.setdefault(rows[s]["group"], []).append(v)
    keys = sorted(groups)
    arrs = [np.array(groups[g], dtype=np.float64) for g in keys]
    means = np.empty(draws)
    for i in range(draws):
        pick = [a[rng.integers(0, len(a), len(a))].mean() for a in arrs]
        means[i] = np.mean(pick)
    return {"mean": float(np.mean(means)),
            "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5))}


DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"


def obs_and_masks(stem):
    img = cv2.imread(os.path.join(DATA, "images", stem + ".exr"),
                     cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", stem + ".png"), cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    mask = m > 127
    bg = ~mask
    lum = img @ W_LUM
    core = bg & (lum > 20.0)
    rings = {}
    for k in (5, 15):
        dil = cv2.dilate(core.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        rings[k] = dil & ~core & bg
    return img, mask, lum, core, rings


def core_ring(raws, stems, obs):
    """Linear luminance MSE over core / ring15 / ring5, mean over frames."""
    acc = {}
    for stem in stems:
        img, mask, lum, core, rings = obs[stem]
        for L, arrs in raws.items():
            if stem not in arrs:
                continue
            pred = arrs[stem] @ W_LUM
            for name, m in (("core", core), ("ring15", rings[15]), ("ring5", rings[5])):
                if m.sum() == 0:
                    continue
                e = (pred[m] - lum[m]) ** 2
                acc.setdefault((L, name), []).append(float(e.mean()))
    return {f"{L}_{n}": float(np.mean(v)) for (L, n), v in acc.items()}


def main():
    rep = {"hosts": {}}
    for host in HOSTS:
        reps = {L: load(host, L) for L in LIGHTS}
        if any(r is None for r in reps.values()):
            print("missing", host, [L for L, r in reps.items() if r is None], flush=True)
            continue
        rows = {L: per_frame(reps[L]) for L in LIGHTS}
        hrep = {"per_light": {}, "deltas": {}, "groups": {},
                "per_frame_rows": {L: {k: {kk: vv for kk, vv in v.items() if kk != "seeds"}
                                       for k, v in rows[L].items()} for L in LIGHTS}}
        for L in LIGHTS:
            r = rows[L]
            hrep["per_light"][L] = {
                "psnr": float(np.mean([v["psnr"] for v in r.values()])),
                "fg": float(np.mean([v["fg"] for v in r.values()])),
                "mae": float(np.mean([v["mae"] for v in r.values()])),
                "ssim": float(np.nanmean([v["ssim"] for v in r.values()])),
                "n": len(r)}
        for a, b in PAIRS:
            for key in ("psnr", "fg", "mae", "ssim"):
                d = paired(rows[a], rows[b], key)
                hrep["deltas"][f"{a}-{b}" + "_" + key] = {
                    "mean": float(np.mean(list(d.values()))),
                    **boot_ci(d, rows[a]),
                    "frames_up": int(sum(1 for v in d.values() if v > 0)),
                    "frames_down": int(sum(1 for v in d.values() if v < 0)),
                    "worst_frame": min(d, key=d.get), "worst": float(min(d.values())),
                    "best_frame": max(d, key=d.get), "best": float(max(d.values()))}
        # per rotation group (seed-averaged)
        for L in LIGHTS:
            g = {}
            for s, v in rows[L].items():
                g.setdefault(v["group"], []).append(v["psnr"])
            hrep["groups"][L] = {str(k): float(np.mean(v)) for k, v in sorted(g.items())}
        rep["hosts"][host] = hrep
    # bright / dark split and core-ring from the un-denoised images
    raws = {}
    obs = {}
    stems = set()
    for host in HOSTS:
        for L in LIGHTS:
            p = os.path.join(OUT, "eval", f"raw_{host}_{L}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            raws.setdefault(host, {})[L] = {k.split("_")[0]: z[k].astype(np.float64)
                                            for k in z.keys() if k.endswith("_1")}
            stems |= {k.split("_")[0] for k in z.keys()}
    for stem in sorted(stems):
        try:
            obs[stem] = obs_and_masks(stem)
        except Exception:
            pass
    rep["lamp_visible"] = {s: bool(obs[s][3].sum() > 0) for s in obs}
    lit = sorted([s for s, v in rep["lamp_visible"].items() if v])
    dark = sorted([s for s, v in rep["lamp_visible"].items() if not v])
    rep["groups_lamp"] = {"visible": lit, "hidden": dark}
    for host in HOSTS:
        if host not in raws:
            continue
        rep["hosts"].setdefault(host, {})
        rep["hosts"][host]["core_ring"] = core_ring(raws[host], sorted(stems), obs)
        for a, b in PAIRS:
            d = {}
            for stem in sorted(stems):
                if stem in raws[host].get(a, {}) and stem in raws[host].get(b, {}):
                    pass
            rows = None
        # per light group split on PSNR deltas
        reps = {L: load(host, L) for L in LIGHTS}
        if any(r is None for r in reps.values()):
            continue
        rows = {L: per_frame(reps[L]) for L in LIGHTS}
        for a, b in PAIRS:
            d = paired(rows[a], rows[b], "psnr")
            for name, frames in (("visible", lit), ("hidden", dark)):
                vals = [d[s] for s in frames if s in d]
                rep["hosts"][host].setdefault("lamp_split", {})[
                    f"{a}-{b}_psnr_{name}"] = float(np.mean(vals)) if vals else None
    json.dump(rep, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
    for host in HOSTS:
        if host not in rep["hosts"]:
            continue
        print("==", host)
        for L in LIGHTS:
            v = rep["hosts"][host]["per_light"][L]
            print(f"  {L}: psnr {v['psnr']:.4f} fg {v['fg']:.4f} mae {v['mae']:.5f} ssim {v['ssim']:.5f}")
        for k, v in rep["hosts"][host]["deltas"].items():
            if k.endswith("_psnr") or k.endswith("_mae"):
                print(f"  {k}: {v['mean']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] "
                      f"up {v['frames_up']} down {v['frames_down']}")
    print("DONE")


if __name__ == "__main__":
    main()
