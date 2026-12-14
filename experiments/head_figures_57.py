"""§5.7 figures: crossed marginals, official contrasts, key-frame error maps.

All inputs are archived JSON/npz outputs; no model access.  Static PNGs for
the report (matplotlib, colour-blind-safe host pair, single-hue magnitude
maps, diverging error maps).
"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
R = r"D:/projPaperNew"
OUT = os.path.join(R, "results/head_cross_57/figures")
F56 = os.path.join(R, "results/head_attribution_56")
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
HOST_COLOR = {"gs": "#0072B2", "nerf": "#D55E00"}
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
Y = np.array([0.2126, 0.7152, 0.0722])


def marginals():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = dict(np.load(os.path.join(R, "results/head_cross_57/table57.npz")))
    n = 64
    z = 2 * (np.arange(n) + .5) / n - 1
    grid = np.full((n, n, 2), np.nan)
    idx = {}
    xs = []
    for i in range(n):
        for j in range(n):
            xs.append((z[j], z[i]))
    xs = np.array(xs)
    keep = (xs ** 2).sum(1) < 1
    xy = t["pos_xy"]
    # match grid coordinates to the node order used by disk_centers
    lut = {}
    for k, p in enumerate(np.round(xy, 12)):
        lut[(float(p[0]), float(p[1]))] = k
    arr = {s: np.full((n, n), np.nan) for s in ("PA", "PN")}
    for (gx, gy), ok in zip(np.round(xs, 12), keep):
        if not ok:
            continue
        k = lut[(float(gx), float(gy))]
        for s in ("PA", "PN"):
            arr[s][int((gy + 1) * n / 2), int((gx + 1) * n / 2)] = float(np.asarray(t[s][k]) @ Y)
    # direction nodes: azimuth around the lamp normal vs angle from the normal
    u = t["ell_u"]; f1 = t["ell_f1"]; f2 = t["ell_f2"]
    d = t["dirs"]
    ang = np.degrees(np.arccos(np.clip(np.abs(d @ u), -1, 1)))
    az = np.degrees(np.arctan2(d @ f2, d @ f1))
    dv = {s: np.asarray(t[s]) @ Y for s in ("DA", "DN")}
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 8.4), constrained_layout=True)
    for row, s in enumerate(("A", "N")):
        im = axs[row, 0].imshow(arr["P" + s], origin="lower", extent=[-1, 1, -1, 1],
                                cmap="Blues", vmin=0)
        axs[row, 0].set_title(f"$P_{s}(x)$  lamp-plane position marginal", fontsize=10)
        axs[row, 0].set_xlabel("$U/a$"); axs[row, 0].set_ylabel("$V/b$")
        axs[row, 0].set_aspect("equal")
        fig.colorbar(im, ax=axs[row, 0], fraction=0.046, label="luminance")
        sc = axs[row, 1].scatter(az, ang, c=dv["D" + s], cmap="Blues", s=10,
                                 vmin=0, linewidths=0)
        axs[row, 1].set_title(f"$D_{s}(\\omega)$  emission-direction marginal", fontsize=10)
        axs[row, 1].set_xlabel("azimuth (deg)"); axs[row, 1].set_ylabel("angle from lamp normal (deg)")
        axs[row, 1].set_xlim(-180, 180)
        fig.colorbar(sc, ax=axs[row, 1], fraction=0.046, label="luminance")
    fig.suptitle("§5.7 crossed-table marginals (64² positions × 2,048 directions; GS A / NeRF N)", fontsize=11)
    p = os.path.join(OUT, "fig_cross_distributions.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def contrasts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from score57 import score
    sc = score(os.path.join(R, "results/head_cross_57/eval"), R)
    keys = ["camera", "uncovered", "level", "discard_A", "position", "direction",
            "interaction", "remaining_N", "net"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    ypos = np.arange(len(keys))[::-1]
    for i, host in enumerate(("gs", "nerf")):
        out = sc["hosts"][host]
        m = [out[k]["mean"]["psnr"] for k in keys]
        lo = [m[j] - out[k]["ci95"][0] for j, k in enumerate(keys)]
        hi = [out[k]["ci95"][1] - m[j] for j, k in enumerate(keys)]
        ax.errorbar(m, ypos + (0.16 if i else -0.16), xerr=[lo, hi], fmt="o",
                    color=HOST_COLOR[host], capsize=3, ms=6,
                    label=("GS host" if host == "gs" else "NeRF host"))
        for x, y in zip(m, ypos):
            ax.text(x + (0.05 if x >= 0 else -0.05), y + (0.16 if i else -0.16),
                    f"{x:+.2f}", va="center", ha="left" if x >= 0 else "right",
                    fontsize=7, color=HOST_COLOR[host])
    ax.axvline(0, color="0.4", lw=1)
    ax.set_yticks(ypos); ax.set_yticklabels(keys)
    ax.set_xlabel("official PSNR contrast (dB), frame-mean with 10,000× group bootstrap 95% CI")
    ax.set_title("§5.7 pre-registered contrasts", fontsize=11)
    ax.grid(axis="x", color="0.9", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    p = os.path.join(OUT, "fig_contrasts.png")
    fig.savefig(p, dpi=170); plt.close(fig)
    return p


def per_frame():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from audit57 import read, scores
    from cross57 import contrasts as con
    import score57  # noqa: F401
    tags = "A K AA NA AN NN W O M".split()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True,
                            sharey=True)
    for ax, host in zip(axs, ("gs", "nerf")):
        arr = {t: scores(read(os.path.join(R, "results/head_cross_57/eval", f"{host}_{t}.json")), host, t)
               for t in tags}
        d = con(arr)
        for k, col, lab in (("position", "#009E73", "position"),
                            ("direction", "#CC79A7", "direction")):
            y = d[k][:, :, 0].mean(1)
            ax.plot(np.arange(16), y, "-o", ms=4, lw=1.6, color=col, label=lab)
        y = d["net"][:, :, 0].mean(1)
        ax.plot(np.arange(16), y, "-s", ms=4, lw=1.4, color="0.35", label="net M−A")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xticks(np.arange(16)); ax.set_xticklabels(FRAMES, rotation=90, fontsize=7)
        ax.set_title("GS host" if host == "gs" else "NeRF host", fontsize=10)
        ax.grid(color="0.92", lw=0.7)
    axs[0].set_ylabel("official PSNR effect (dB)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("§5.7 per-frame effects (two-seed mean)", fontsize=11)
    p = os.path.join(OUT, "fig_effects_per_frame.png")
    fig.savefig(p, dpi=170); plt.close(fig)
    return p


def errors():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2
    keys = ["0104", "0116", "0066", "0166"]
    tags = ["A", "M", "O", "W", "AA", "NA", "AN", "NN"]
    fig, axs = plt.subplots(len(keys), len(tags), figsize=(16, 8.2),
                            constrained_layout=True)
    for i, f in enumerate(keys):
        obs = cv2.imread(os.path.join(DATA, "images", f + ".exr"), cv2.IMREAD_UNCHANGED)
        obs = obs[..., :3][..., ::-1].astype(np.float64)
        mask = cv2.imread(os.path.join(DATA, "masks", f + ".png"), 0) > 127
        for j, tag in enumerate(tags):
            z = np.load(os.path.join(R, "results/head_cross_57/eval", f"gs_{tag}_lin.npz"))
            img = z[f"{f}_1_raw"].astype(np.float64)
            e = (img - obs) @ Y
            e = np.where(mask, e, np.nan)
            v = np.nanpercentile(np.abs(e), 98) if np.isfinite(e).any() else 1
            ax = axs[i, j]
            ax.imshow(e, cmap="RdBu_r", vmin=-v, vmax=v)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(tag, fontsize=9)
            if j == 0:
                ax.set_ylabel(f)
    fig.suptitle("§5.7 GS-host key-frame luminance error (raw, linear; red = brighter than GT)", fontsize=11)
    p = os.path.join(OUT, "fig_error_maps.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    made = []
    for fn in (marginals, per_frame, errors, contrasts):
        try:
            made.append(fn())
        except Exception as exc:
            print("figure failed:", fn.__name__, repr(exc)[:300])
    print(json.dumps(made, indent=1))


if __name__ == "__main__":
    main()
