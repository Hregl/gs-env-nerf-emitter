"""Build 2D HDR environment maps for the resolution/sampling sweep.

Fitted maps: same background-pixel pipeline as head_env.py, but from the first
16 *training* frames (eval frames 9,19,...,198 excluded) and for four configs:
(n_az, n_el) in {96x48, 192x96} x stride in {8, 4}.  Each bin gets the mean
observed radiance; empty bins get the 5th-percentile prior.

Official references: the official env.exr area-averaged over the same bin grid
in linear HDR, weighted by each pixel's solid angle.

Also reports the whole-sphere and bright-spot (top 1% luminance) RGB integrals
for every map, so a filtering/resampling difference is visible directly.

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. \
      .venv/Scripts/python.exe experiments/head_env2d_sweep.py
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

import experiments.head_env as HE

OUTDIR = r"D:/projPaperNew/results"
EVAL_FRAMES = [9, 19, 29, 39, 49, 59, 69, 79, 89, 99,
               109, 119, 129, 139, 149, 159, 169, 179, 189, 198]
N_FIT = 16
CONFIGS = [(96, 48, 8), (96, 48, 4), (192, 96, 8), (192, 96, 4)]


def clean_fit_frames(meta):
    train = [i for i in range(len(meta["frames"])) if i not in set(EVAL_FRAMES)]
    return [meta["frames"][i] for i in train[:N_FIT]]


def collect(meta, frames, stride):
    os_, ds_, rs_ = [], [], []
    for f in frames:
        o, d, r = HE.load_view(meta, f, stride)
        os_.append(o); ds_.append(d); rs_.append(r)
    return np.concatenate(os_), np.concatenate(ds_), np.concatenate(rs_)


def bin_map(d, rad, n_az, n_el, prior):
    az = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
    el = np.arcsin(np.clip(d[:, 2], -1.0, 1.0))
    ia = np.clip((az / (2 * np.pi) * n_az).astype(int), 0, n_az - 1)
    ie = np.clip(((el + np.pi / 2) / np.pi * n_el).astype(int), 0, n_el - 1)
    out = np.zeros((n_el, n_az, 3), np.float64)
    filled = np.zeros((n_el, n_az), bool)
    for e in range(n_el):
        for a in range(n_az):
            sel = (ia == a) & (ie == e)
            if sel.any():
                out[e, a] = rad[sel].mean(0)
                filled[e, a] = True
            else:
                out[e, a] = prior
    return out, filled


def official_area_map(env, n_az, n_el):
    eh, ew = env.shape[:2]
    us = (np.arange(ew) + 0.5) / ew
    vs = (np.arange(eh) + 0.5) / eh
    U, V = np.meshgrid(us, vs)                       # (eh, ew)
    theta = np.pi * V
    phi = 2 * np.pi * U
    st = np.sin(theta)
    dx = -st * np.cos(phi)
    dy = st * np.sin(phi)
    dz = np.cos(theta)
    az = np.arctan2(dy, dx) % (2 * np.pi)
    el = np.arcsin(np.clip(dz, -1.0, 1.0))
    ia = np.clip((az / (2 * np.pi) * n_az).astype(int), 0, n_az - 1)
    ie = np.clip(((el + np.pi / 2) / np.pi * n_el).astype(int), 0, n_el - 1)
    # solid angle per pixel: sin(theta) * dtheta * dphi
    domega = st * (np.pi / eh) * (2 * np.pi / ew)
    out = np.zeros((n_el, n_az, 3), np.float64)
    wsum = np.zeros((n_el, n_az), np.float64)
    for c in range(3):
        np.add.at(out[..., c], (ie, ia), env[..., c] * domega)
    np.add.at(wsum, (ie, ia), domega)
    out /= np.maximum(wsum, 1e-12)[..., None]
    return out, wsum


def bin_solid_angle(n_az, n_el):
    # dOmega for a bin = (2pi/n_az) * (cos(el0) - cos(el1))
    edges = np.linspace(-np.pi / 2, np.pi / 2, n_el + 1)
    w = (2 * np.pi / n_az) * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    return np.repeat(w[:, None], n_az, axis=1)


def integrals(m, n_az, n_el, tag):
    domega = bin_solid_angle(n_az, n_el)
    lum = m @ np.array([0.299, 0.587, 0.114])
    total = float((m * domega[..., None]).sum())
    thr = np.quantile(lum, 0.99)
    bright = float((m * domega[..., None] * (lum >= thr)[..., None]).sum())
    print(f"  {tag}: integral {total:.3f}, bright-top1% {bright:.3f}, "
          f"max bin {m.reshape(-1,3).max(0).round(3)}")
    return {"integral": total, "bright_top1pct": bright}


def main():
    meta = HE.load_meta()
    frames = clean_fit_frames(meta)
    print("fit frames:", [f["file_path"] for f in frames])
    # confirm no eval frame is used
    stems = [int(os.path.basename(f["file_path"]).split(".")[0]) for f in frames]
    assert not (set(stems) & set(EVAL_FRAMES)), stems

    envmap = cv2.imread(os.path.join(HE.DATA, "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
    out = {"fit_frame_stems": stems, "configs": {}}

    for n_az, n_el, stride in CONFIGS:
        o, d, rad = collect(meta, frames, stride)
        prior = np.quantile(rad, HE.DIM_QUANTILE / 100.0, axis=0)
        m, filled = bin_map(d, rad, n_az, n_el, prior)
        name = f"fit2d_{n_az}x{n_el}_s{stride}"
        np.savez_compressed(os.path.join(OUTDIR, name + ".npz"), map=m.astype(np.float32),
                            prior=prior, n_az=n_az, n_el=n_el, stride=stride,
                            convention="az=atan2(d.y,d.x), el=asin(d.z); Z-up")
        print(f"{name}: rays {len(d)}, filled {filled.mean():.3f}")
        rec = {"rays": int(len(d)), "filled_fraction": float(filled.mean()),
               "prior": prior.tolist()}
        rec.update(integrals(m, n_az, n_el, name))
        out["configs"][name] = rec

    for n_az, n_el in ((96, 48), (192, 96)):
        m, wsum = official_area_map(envmap, n_az, n_el)
        name = f"official_area_{n_az}x{n_el}"
        np.savez_compressed(os.path.join(OUTDIR, name + ".npz"), map=m.astype(np.float32),
                            n_az=n_az, n_el=n_el,
                            convention="solid-angle area average of env.exr")
        print(f"{name}: weight sum {wsum.sum():.3f}")
        rec = {"weight_sum": float(wsum.sum())}
        rec.update(integrals(m, n_az, n_el, name))
        out["configs"][name] = rec

    with open(os.path.join(OUTDIR, "head_env2d_sweep.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote head_env2d_sweep.json")


if __name__ == "__main__":
    main()
