"""§4.53 A1: mean-preserving 1-voxel smoothing of the base colour.

Starts from the §4.52 arm-A endpoint (step-2319, original loss), changes only
the base-colour volume, and writes an evaluation-ready checkpoint/config pair:

  a' = a_low + 0.5 * (a - a_low)

with a_low the band-normalised 3x3x3 (one-voxel scale) box average.  The band
is the surface neighbourhood |sdf| < 2 voxels; the per-channel mean over the
band is restored after the blend, and no out-of-band voxel enters the average
(normalised convolution with the band mask).  SDF, normals, roughness and the
GS emitter are untouched.
"""
import json, os, shutil, time
import numpy as np
import torch
from scipy import ndimage

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
A0_CFG_DIR = REPO + "/outputs/synthetic/teapot_alb_srgb_a_u320/sdf-nerfacto/v1"
A0_CK = A0_CFG_DIR + "/nerfstudio_models/step-000002319.ckpt"
OUT_DIR = REPO + "/outputs/synthetic/teapot_alb_smooth_a1_u320/sdf-nerfacto/v1"
OUT_CK = OUT_DIR + "/nerfstudio_models/step-000002319.ckpt"
KEY_SDF = "SamplingIntegrator.sdf.data"
KEY_ALB = "principled-bsdf.base_color.volume.data"
BAND = 1.0 / 256.0   # one voxel around the zero level set
KERNEL = 3  # one voxel


def main():
    os.makedirs(os.path.dirname(OUT_CK), exist_ok=True)
    ck = torch.load(A0_CK, map_location="cpu", weights_only=False)
    pipe = ck["pipeline"]
    sdf = np.asarray(pipe[KEY_SDF], dtype=np.float32)[..., 0]
    base = np.asarray(pipe[KEY_ALB], dtype=np.float32)[..., :3].copy()
    band = np.abs(sdf) < BAND
    t0 = time.perf_counter()
    m = band.astype(np.float32)
    wsum = ndimage.uniform_filter(m, size=KERNEL, mode="constant", cval=0.0)
    a_low = np.stack([
        ndimage.uniform_filter(base[..., c] * m, size=KERNEL, mode="constant", cval=0.0)
        / np.maximum(wsum, 1e-8) for c in range(3)], -1)
    a1 = base.copy()
    a1[band] = a_low[band] + 0.5 * (base[band] - a_low[band])
    delta = base[band].mean(0) - a1[band].mean(0)
    a1[band] += delta
    proc_s = time.perf_counter() - t0
    lo, hi = float(a1.min()), float(a1.max())
    if lo < 0.0 or hi > 1.0:
        a1 = np.clip(a1, 0.0, 1.0)
    def hf(a):
        acc = np.zeros_like(a); cnt = 0
        for ax in range(3):
            for sh in (-1, 1):
                acc += np.roll(a, sh, axis=ax); cnt += 1
        res = (a - acc / cnt)[band]
        return float(np.sqrt((res ** 2).mean()))
    rep = {
        "band_sdf": BAND, "band_voxels": int(band.sum()), "kernel": KERNEL,
        "blend": 0.5, "processing_seconds": proc_s,
        "mean_before": [float(x) for x in base[band].mean(0)],
        "mean_after": [float(x) for x in a1[band].mean(0)],
        "mean_shift_added": [float(x) for x in delta],
        "std_before": [float(x) for x in base[band].std(0)],
        "std_after": [float(x) for x in a1[band].std(0)],
        "hf_before": hf(base), "hf_after": hf(a1),
        "range_after": [lo, hi], "clipped": bool(lo < 0.0 or hi > 1.0),
    }
    print(json.dumps(rep, indent=1), flush=True)
    pipe[KEY_ALB] = torch.from_numpy(a1.astype(np.float32))
    torch.save(ck, OUT_CK)
    # config: A0 trainer config with the new experiment name and no resume
    src = open(A0_CFG_DIR + "/config.yml", encoding="utf-8").read().splitlines()
    out, i = [], 0
    while i < len(src):
        ln = src[i]
        if ln.startswith("experiment_name:"):
            out.append("experiment_name: teapot_alb_smooth_a1_u320"); i += 1; continue
        if ln.startswith("load_dir:"):
            out.append("load_dir: null"); i += 1
            while i < len(src) and src[i].startswith("- "):
                i += 1
            continue
        if ln.startswith("load_step:"):
            out.append("load_step: null"); i += 1; continue
        out.append(ln); i += 1
    open(OUT_DIR + "/config.yml", "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump(rep, open(OUT_DIR + "/smooth_report.json", "w"), indent=2)
    print("wrote", OUT_CK)


if __name__ == "__main__":
    main()
