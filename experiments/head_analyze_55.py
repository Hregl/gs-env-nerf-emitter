"""§5.5 analysis: paired deltas, level/spatial decomposition, groups, core/ring.

Reads results/head_capacity_55/eval/{host}_{tag}.json and the raw *_lin.npz
saved by head_render_55.py --mode eval.  Writes analysis55.json.
"""
import json
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np

OUT = r"D:/projPaperNew/results/head_capacity_55"
Y = np.array([0.2126, 0.7152, 0.0722])
HOSTS = ("gs", "nerf")
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
METS = ("psnr", "fg_srgb_psnr", "fg_srgb_mae", "lpips", "ssim")
SEEDS = ("1", "1001")
KEYS = ("0104", "0116", "0028", "0166", "0178")
TAGS = "AGUBTFP"


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def load(h, L):
    p = os.path.join(OUT, "eval", f"{h}_{L}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def arrays(rep, ks):
    return np.array([[[rep["frames"][k]["seeds"][s][m] for m in METS]
                      for s in SEEDS] for k in ks])


def paired(va, vb, ks, seed=55):
    d = (va - vb)[:, :, 0].mean(1)          # per-frame seed-mean PSNR delta
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 4, (10000, 4, 4)) + np.arange(4)[None, :, None] * 4
    lo, hi = np.percentile(d[idx].mean((1, 2)), [2.5, 97.5])
    return {"mean": float(d.mean()), "boot_mean": float(d[idx].mean()),
            "lo": float(lo), "hi": float(hi), "up": int((d > 0).sum()),
            "down": int((d < 0).sum()), "worst": float(d.min()),
            "worst_frame": ks[int(np.argmin(d))],
            "per_seed": [float((va[:, i, 0] - vb[:, i, 0]).mean()) for i in range(2)],
            "groups": d.reshape(4, 4).mean(1).tolist(),
            "keys": {k: float(d[ks.index(k)]) for k in KEYS}}


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def obs_masks(stem):
    """§5.4 region convention (observed background sRGB luminance > 20,
    rings = 5/15 px dilations) applied to the linear observation luminance.
    The archived §5.4 code tested the mask on *linear* luminance, which is
    always < 1 for this EXR, so its masks were empty; the mask is defined on
    the sRGB scale here and the error is measured in linear luminance."""
    img = cv2.imread(os.path.join(DATA, "images", stem + ".exr"),
                     cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", stem + ".png"), cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    mask = m > 127
    lum = img @ Y
    core = (~mask) & ((_srgb(img) * 255.0) @ Y > 20.0)
    rings = {}
    for k in (5, 15):
        dil = cv2.dilate(core.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        rings[k] = dil & ~core & ~mask
    return mask, lum, core, rings


def core_ring(h, Ls, ks):
    acc = {L: {"core": [], "ring15": [], "ring5": []} for L in Ls}
    for stem in ks:
        mask, lum, core, rings = obs_masks(stem)
        for L in Ls:
            p = os.path.join(OUT, "eval", f"{h}_{L}_lin.npz")
            if not os.path.exists(p):
                continue
            zz = np.load(p)
            preds = [np.asarray(zz[f"{stem}_{s}_raw"].astype(np.float64)) @ Y
                     for s in SEEDS if f"{stem}_{s}_raw" in zz]
            if not preds:
                continue
            pred = np.mean(preds, 0)
            for name, m in (("core", core), ("ring15", rings[15]),
                            ("ring5", rings[5])):
                if m.sum() == 0:
                    continue
                acc[L][name].append(float(((pred[m] - lum[m]) ** 2).mean()))
    per_frame = {f"{L}_{n}": v for L, d in acc.items() for n, v in d.items()}
    return ({f"{L}_{n}": float(np.mean(v)) for L, d in acc.items()
             for n, v in d.items() if v}, per_frame)


def main():
    rep = {"hosts": {}, "thresholds": {}}
    pairs = (("B", "A"), ("G", "A"), ("U", "A"), ("B", "U"), ("B", "G"),
             ("T", "A"), ("F", "A"), ("P", "A"), ("F", "T"), ("F", "P"),
             ("T", "P"))
    thr = {}
    for h in HOSTS:
        tags = [t for t in TAGS if load(h, t) is not None]
        if "A" not in tags:
            continue
        ks = sorted(load(h, "A")["frames"])
        arrs = {t: arrays(load(h, t), ks) for t in tags}
        hrep = {"orders": tags, "absolute": {}, "paired": {},
                "seed_means": {}, "groups": {}}
        for t in tags:
            hrep["absolute"][t] = {m: float(arrs[t][:, :, i].mean())
                                   for i, m in enumerate(METS)}
            hrep["seed_means"][t] = {
                "psnr": arrs[t][:, :, 0].mean(0).tolist(),
                "fg_srgb_mae": arrs[t][:, :, 2].mean(0).tolist(),
                "lpips": arrs[t][:, :, 3].mean(0).tolist()}
            hrep["groups"][t] = arrs[t][:, :, 0].mean(1).reshape(4, 4).mean(1).tolist()
        for a, b in pairs:
            if a in arrs and b in arrs:
                hrep["paired"][f"{a}-{b}"] = paired(arrs[a], arrs[b], ks)
        if all(t in arrs for t in "AGUB"):
            d_bg = (arrs["B"] - arrs["G"])[:, :, 0].mean(1)
            d_ua = (arrs["U"] - arrs["A"])[:, :, 0].mean(1)
            d_ba = (arrs["B"] - arrs["A"])[:, :, 0].mean(1)
            d_ga = (arrs["G"] - arrs["A"])[:, :, 0].mean(1)
            d_bu = (arrs["B"] - arrs["U"])[:, :, 0].mean(1)
            inter = d_bg - d_ua
            hrep["decomposition"] = {
                "level_G_A": float(d_ga.mean()), "level_B_U": float(d_bu.mean()),
                "spatial_U_A": float(d_ua.mean()), "spatial_B_G": float(d_bg.mean()),
                "interaction": float(inter.mean()),
                "mean_level": float(0.5 * (d_ga.mean() + d_bu.mean())),
                "mean_spatial": float(0.5 * (d_ua.mean() + d_bg.mean())),
                "level_plus_spatial": float(0.5 * (d_ga.mean() + d_bu.mean())
                                            + 0.5 * (d_ua.mean() + d_bg.mean())),
                "abs_B_G": float(np.abs(d_bg).mean()),
                "abs_U_A": float(np.abs(d_ua).mean()),
                "rms_ratio": float(np.linalg.norm(d_bg) / max(np.linalg.norm(d_ba), 1e-12)),
                "corr_BA_GA": float(np.corrcoef(d_ba, d_ga)[0, 1]),
                "group180_BA": float(d_ba.reshape(4, 4)[2].mean()),
                "group180_GA": float(d_ga.reshape(4, 4)[2].mean()),
                "group180_UA": float(d_ua.reshape(4, 4)[2].mean()),
                "group180_BG": float(d_bg.reshape(4, 4)[2].mean())}
        cr, crf = core_ring(h, tags, ks)
        base = {n: cr[f"A_{n}"] for n in ("core", "ring15", "ring5")}
        hrep["core_ring_abs"] = cr
        hrep["core_ring_pct"] = {f"{t}_{k}": float(100.0 * (cr[f"{t}_{k}"] - base[k]) / base[k])
                                 for t in tags for k in base if f"{t}_{k}" in cr}
        hrep["core_ring_per_frame_ratio"] = {
            f"{t}_{k}": [float(x / max(y, 1e-12)) for x, y in
                         zip(crf[f"{t}_{k}"], crf[f"A_{k}"])]
            for t in tags for k in base if f"{t}_{k}" in crf}
        hrep["core_ring_excl_worst"] = {}
        for t in tags:
            for k in base:
                if f"{t}_{k}" not in crf:
                    continue
                r = np.array(hrep["core_ring_per_frame_ratio"][f"{t}_{k}"])
                a = np.array(crf[f"A_{k}"])
                b = np.array(crf[f"{t}_{k}"])
                j = int(np.argmax(r))
                keep = np.arange(len(a)) != j
                hrep["core_ring_excl_worst"][f"{t}_{k}"] = {
                    "worst_frame": ks[j], "ratio": float(r[j]),
                    "pct_excl_worst": float(100.0 * (b[keep].mean() - a[keep].mean())
                                            / a[keep].mean())}
        rep["hosts"][h] = hrep
        # threshold summary for the locked decision rule 1
        if all(x in hrep["paired"] for x in ("F-A", "F-T", "F-P")):
            fa, ft, fp = (hrep["paired"][x] for x in ("F-A", "F-T", "F-P"))
            thr[h] = {
                "F_A_ge_0.20": fa["mean"] >= 0.20,
                "F_A_seeds_positive": all(v > 0 for v in fa["per_seed"]),
                "F_T_ge_0.10": ft["mean"] >= 0.10,
                "F_P_ge_0.10": fp["mean"] >= 0.10,
                "F_fgmae_lower": (arrs["F"][:, :, 2].mean() < arrs["A"][:, :, 2].mean()),
                "F_lpips_not_up": (arrs["F"][:, :, 3].mean() <= arrs["A"][:, :, 3].mean()),
                "groups_ge_-0.10": all(g >= -0.10 for g in hrep["paired"]["F-A"]["groups"]),
                "F_groups": hrep["paired"]["F-A"]["groups"],
                "core_ring_within_2pct": all(v <= 2.0 for k, v in hrep["core_ring_pct"].items()
                                             if k.startswith("F_")),
                "F_core_ring_pct": {k: v for k, v in hrep["core_ring_pct"].items()
                                    if k.startswith("F_")},
            }
    rep["thresholds"] = thr

    json.dump(_clean(rep), open(os.path.join(OUT, "analysis55.json"), "w"), indent=1)

    for h in HOSTS:
        if h not in rep["hosts"]:
            continue
        hrep = rep["hosts"][h]
        print("==", h, hrep["orders"])
        for t in hrep["orders"]:
            a = hrep["absolute"][t]
            print(f"  {t}: psnr {a['psnr']:.4f} fg {a['fg_srgb_psnr']:.4f} "
                  f"mae {a['fg_srgb_mae']:.5f} lpips {a['lpips']:.5f} ssim {a['ssim']:.5f}")
        for k, v in hrep["paired"].items():
            print(f"  {k}: {v['mean']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] "
                  f"seeds {v['per_seed'][0]:+.4f}/{v['per_seed'][1]:+.4f} "
                  f"{v['up']}/{v['down']} worst {v['worst']:+.3f}@{v['worst_frame']} "
                  f"groups {[round(g, 3) for g in v['groups']]}")
        if "decomposition" in hrep:
            print("  decomposition", {k: round(v, 4) for k, v in
                                      hrep["decomposition"].items()})
        print("  core/ring pct", {k: round(v, 2) for k, v in hrep["core_ring_pct"].items()})
    print("thresholds", json.dumps(_clean(thr), indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
