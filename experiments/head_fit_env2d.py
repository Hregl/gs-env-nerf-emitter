"""Fit a 2D HDR environment map from the same training background pixels
used for the GS shell.

Same fit views (frames[:16]), stride, background mask, direction convention
(az = atan2(d.y, d.x), el = asin(d.z)) and angular resolution (96 x 48) as
`experiments/head_env.py`'s shell_init.  Each bin gets the mean observed
radiance; empty bins get the same dim prior (5th percentile).

Output: results/head_fitted_env2d.npz with `map` (n_el, n_az, 3), `prior`,
and the convention metadata.

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. \
      .venv/Scripts/python.exe experiments/head_fit_env2d.py
"""
from __future__ import annotations

import json
import os

import numpy as np

import experiments.head_env as HE

OUT = r"D:/projPaperNew/results/head_fitted_env2d.npz"


def main():
    meta = HE.load_meta()
    frames = meta["frames"]
    n_fit, stride = 16, 8
    os_, ds_, rs_ = [], [], []
    for f in frames[:n_fit]:
        o, d, r = HE.load_view(meta, f, stride)
        os_.append(o); ds_.append(d); rs_.append(r)
    d = np.concatenate(ds_)
    rad = np.concatenate(rs_)
    print(f"fit rays {len(d)}")

    n_az, n_el = HE.N_AZ, HE.N_EL
    az = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
    el = np.arcsin(np.clip(d[:, 2], -1.0, 1.0))
    ia = np.clip((az / (2 * np.pi) * n_az).astype(int), 0, n_az - 1)
    ie = np.clip(((el + np.pi / 2) / np.pi * n_el).astype(int), 0, n_el - 1)
    prior = np.quantile(rad, HE.DIM_QUANTILE / 100.0, axis=0)

    env = np.zeros((n_el, n_az, 3), np.float64)
    filled = np.zeros((n_el, n_az), bool)
    for e in range(n_el):
        for a in range(n_az):
            sel = (ia == a) & (ie == e)
            if sel.any():
                env[e, a] = rad[sel].mean(0)
                filled[e, a] = True
            else:
                env[e, a] = prior
    print(f"bins filled {int(filled.sum())}/{filled.size} "
          f"({filled.mean():.3f}); prior {np.round(prior, 4)}")
    np.savez_compressed(OUT, map=env.astype(np.float32), prior=prior,
                        n_az=n_az, n_el=n_el, stride=stride, n_fit=n_fit,
                        convention="az=atan2(d.y,d.x), el=asin(d.z); Z-up",
                        filled=filled)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
