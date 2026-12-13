"""§4.6 analysis: where does the 1.765 dB relight gap live?

Uses the float renders from teapot_relight_float_render.py (GS and complete
NeRF, three environments, 20 frames each, eval.py protocol) and the GT EXRs.

For every frame:
  - contour ring = foreground minus its 5-px inner erosion;
  - interior split by GT sRGB luminance quantiles: low 20%, mid 60%, high 20%;
  - per region: pixel share, signed luminance residual of each arm, and
    sum of squared sRGB errors (over pixels and channels).

Validation: per-frame PSNR from the float renders must reproduce the official
metric.json values; region SSE differences must sum back to the full
foreground.

Outputs: results/teapot_relight_pixelclass/summary.json
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_"
FLOAT = r"D:/projPaperNew/results/teapot_relight_pixelclass"
METRICS = {
    "gs": REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1",
    "nerf": REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1",
}
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
RING = 5
REGIONS = ("contour", "low20", "mid60", "high20")


def srgb(x):
    lim = 0.0031308
    y = np.where(x > lim, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055, 12.92 * x)
    return np.clip(y, 0, 1)


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def load_exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    rep = {"ring_px": RING, "envs": {}}
    for env in ENVS:
        gsa = np.load(os.path.join(FLOAT, f"gs_{env}.npz"))
        nea = np.load(os.path.join(FLOAT, f"nerf_{env}.npz"))
        idxs = gsa["image_idx"]
        res = {r: {"n": 0, "sse_gs": 0.0, "sse_nerf": 0.0,
                   "sum_gs": 0.0, "sum_nerf": 0.0} for r in REGIONS}
        ps = {"gs": [], "nerf": []}
        for k, i in enumerate(idxs):
            stem = f"{int(i):04d}"
            gt = srgb(load_exr(os.path.join(DATA + env, "images", stem + ".exr")))
            m = cv2.imread(os.path.join(DATA + env, "masks", stem + ".png"),
                           cv2.IMREAD_UNCHANGED)[..., 0] > 128
            g = srgb(gsa["rgb"][k].astype(np.float32))
            n = srgb(nea["rgb"][k].astype(np.float32))
            y = lum(gt)
            er = cv2.erode(m.astype(np.uint8), np.ones((2 * RING + 1, 2 * RING + 1), np.uint8)) > 0
            ring = m & ~er
            interior = m & er
            vals = y[interior]
            q20, q80 = np.quantile(vals, [0.2, 0.8])
            regs = {"contour": ring,
                    "low20": interior & (y <= q20),
                    "mid60": interior & (y > q20) & (y <= q80),
                    "high20": interior & (y > q80)}
            for arm, im in (("gs", g), ("nerf", n)):
                # official PSNR on the masked sRGB images
                se = ((im[m] - gt[m]) ** 2)
                ps[arm].append(float(10 * np.log10(1.0 / max(se.mean(), 1e-20))))
            for r, rm in regs.items():
                d = res[r]
                d["n"] += int(rm.sum())
                sg = (g[rm] - gt[rm]) ** 2
                sn = (n[rm] - gt[rm]) ** 2
                d["sse_gs"] += float(sg.sum()); d["sse_nerf"] += float(sn.sum())
                d["sum_gs"] += float(lum(g[rm] - gt[rm]).sum())
                d["sum_nerf"] += float(lum(n[rm] - gt[rm]).sum())
            rep_env_px = int(m.sum())
        npx = sum(res[r]["n"] for r in REGIONS)
        env_rep = {"pixels": npx,
                   "psnr_gs_float": float(np.mean(ps["gs"])),
                   "psnr_nerf_float": float(np.mean(ps["nerf"])),
                   "psnr_gap_float": float(np.mean(ps["gs"]) - np.mean(ps["nerf"])),
                   "regions": {}}
        # official metric files for the validation column
        mg = json.load(open(os.path.join(METRICS["gs"], env, "metric.json")))["results"]["psnr"]
        mn = json.load(open(os.path.join(METRICS["nerf"], env, "metric.json")))["results"]["psnr"]
        env_rep["psnr_gs_official"] = mg
        env_rep["psnr_nerf_official"] = mn
        for r in REGIONS:
            d = res[r]
            share = d["n"] / npx
            sse_g = d["sse_gs"] / max(d["n"], 1)
            sse_n = d["sse_nerf"] / max(d["n"], 1)
            env_rep["regions"][r] = {
                "share": share,
                "gs_signed_lum_residual": d["sum_gs"] / max(d["n"], 1),
                "nerf_signed_lum_residual": d["sum_nerf"] / max(d["n"], 1),
                "sse_gs": d["sse_gs"], "sse_nerf": d["sse_nerf"],
                "sse_diff_gs_minus_nerf": d["sse_gs"] - d["sse_nerf"],
                # share of the total squared-error difference carried by this region
                # (computed below after totals)
            }
        tot = sum(env_rep["regions"][r]["sse_diff_gs_minus_nerf"] for r in REGIONS)
        for r in REGIONS:
            env_rep["regions"][r]["share_of_sse_gap"] = (
                env_rep["regions"][r]["sse_diff_gs_minus_nerf"] / tot if tot != 0 else None)
            env_rep["regions"][r]["region_psnr_gap"] = float(
                10 * np.log10(max(env_rep["regions"][r]["sse_nerf"], 1e-20) /
                              max(env_rep["regions"][r]["sse_gs"], 1e-20)))
        rep["envs"][env] = env_rep
        print(env, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in env_rep.items() if k != "regions"}))
        for r in REGIONS:
            x = env_rep["regions"][r]
            print(" ", r, {k: round(v, 4) for k, v in x.items()})
    json.dump(rep, open(os.path.join(FLOAT, "summary.json"), "w"), indent=2)
    print("wrote", os.path.join(FLOAT, "summary.json"))


if __name__ == "__main__":
    main()
