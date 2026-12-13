"""§4.6 analysis v3: relight gap by pixel class, using the official 8-bit renders.

The final checkpoints are no longer on disk for the complete NeRF arm, and a
re-render of the GS arm did not reproduce the official images exactly (the
official PNGs and the re-render differ at the MC-noise level with a systematic
offset).  Both arms' official eval renders survive as
`<env>/<idx>-masked-img.png` (GT | prediction, sRGB), and their GT halves are
identical between arms.  This script uses those predictions and keeps the
official metric as the main number; the 8-bit PSNRs reproduce it to 0.03 dB.

Regions per frame: contour ring (5-px inner band), interior split by GT sRGB
luminance quantiles (low 20%, mid 60%, high 20%).  Per region: pixel share,
signed luminance residual of each arm, sum of squared sRGB errors, and the
GS-NeRF difference.

Outputs: results/teapot_relight_pixelclass/summary_v3.json
"""
import json
import os

import cv2
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_"
GSMET = REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1"
NFMET = REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1"
OUT = r"D:/projPaperNew/results/teapot_relight_pixelclass"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
RING = 5
REGIONS = ("contour", "low20", "mid60", "high20")


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def halves(path):
    im = cv2.imread(path)[..., ::-1].astype(np.float32) / 255.0
    w = im.shape[1] // 2
    return im[:, :w], im[:, w:]


def main():
    rep = {"ring_px": RING,
           "source": "official eval 8-bit masked-img PNGs (GT | prediction); official metric is the main number",
           "envs": {}}
    for env in ENVS:
        res = {r: {"n": 0, "sse_gs": 0.0, "sse_nerf": 0.0,
                   "sum_gs": 0.0, "sum_nerf": 0.0} for r in REGIONS}
        ps = {"gs": [], "nerf": []}
        for i in range(20):
            gtl, gp = halves(os.path.join(GSMET, env, f"{i:06d}-masked-img.png"))
            ntl, np_ = halves(os.path.join(NFMET, env, f"{i:06d}-masked-img.png"))
            assert np.abs(gtl - ntl).max() < 1e-6, "GT halves differ between arms"
            m = cv2.imread(os.path.join(DATA + env, "masks", f"{i:04d}.png"),
                           cv2.IMREAD_UNCHANGED)[..., 0] > 128
            y = lum(gtl)
            er = cv2.erode(m.astype(np.uint8), np.ones((2 * RING + 1, 2 * RING + 1), np.uint8)) > 0
            ring = m & ~er
            interior = m & er
            q20, q80 = np.quantile(y[interior], [0.2, 0.8])
            regs = {"contour": ring,
                    "low20": interior & (y <= q20),
                    "mid60": interior & (y > q20) & (y <= q80),
                    "high20": interior & (y > q80)}
            for arm, im in (("gs", gp), ("nerf", np_)):
                ps[arm].append(float(10 * np.log10(
                    1.0 / max(((im[m] - gtl[m]) ** 2).mean(), 1e-20))))
            for r, rm in regs.items():
                d = res[r]
                d["n"] += int(rm.sum())
                d["sse_gs"] += float(((gp[rm] - gtl[rm]) ** 2).sum())
                d["sse_nerf"] += float(((np_[rm] - gtl[rm]) ** 2).sum())
                d["sum_gs"] += float(lum(gp[rm] - gtl[rm]).sum())
                d["sum_nerf"] += float(lum(np_[rm] - gtl[rm]).sum())
        npx = sum(res[r]["n"] for r in REGIONS)
        mg = json.load(open(os.path.join(GSMET, env, "metric.json")))["results"]["psnr"]
        mn = json.load(open(os.path.join(NFMET, env, "metric.json")))["results"]["psnr"]
        env_rep = {"pixels": npx,
                   "psnr_gs_png": float(np.mean(ps["gs"])),
                   "psnr_nerf_png": float(np.mean(ps["nerf"])),
                   "psnr_gap_png": float(np.mean(ps["gs"]) - np.mean(ps["nerf"])),
                   "psnr_gs_official": mg, "psnr_nerf_official": mn,
                   "psnr_gap_official": mg - mn, "regions": {}}
        for r in REGIONS:
            d = res[r]
            env_rep["regions"][r] = {
                "share": d["n"] / npx,
                "gs_signed_lum_residual": d["sum_gs"] / max(d["n"], 1),
                "nerf_signed_lum_residual": d["sum_nerf"] / max(d["n"], 1),
                "sse_gs": d["sse_gs"], "sse_nerf": d["sse_nerf"],
                "sse_diff_gs_minus_nerf": d["sse_gs"] - d["sse_nerf"]}
        tot = sum(env_rep["regions"][r]["sse_diff_gs_minus_nerf"] for r in REGIONS)
        for r in REGIONS:
            x = env_rep["regions"][r]
            x["share_of_sse_gap"] = x["sse_diff_gs_minus_nerf"] / tot if tot else None
        rep["envs"][env] = env_rep
        print(env, {k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in env_rep.items() if k != "regions"})
        for r in REGIONS:
            print(" ", r, {k: round(v, 4) for k, v in env_rep["regions"][r].items()})
    json.dump(rep, open(os.path.join(OUT, "summary_v3.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "summary_v3.json"))


if __name__ == "__main__":
    main()
