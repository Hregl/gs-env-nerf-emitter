"""Build the selected 192x96 GS environment from the clean training frames.

Same shell_init pipeline as head_env.py (radius 10, per-bin mean radiance,
dim prior), but n_az=192, n_el=96 and the first 16 *training* frames
(eval frames 9,19,...,198 excluded).  This is the config selected by the 2D
sweep (fit192_s8 / fit192_s4).

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. \
      .venv/Scripts/python.exe experiments/head_env_192.py
"""
from __future__ import annotations

import os

import numpy as np
import torch

import experiments.head_env as HE

OUT = r"D:/projPaperNew/results/head_env_192.pt"
EVAL_FRAMES = [9, 19, 29, 39, 49, 59, 69, 79, 89, 99,
               109, 119, 129, 139, 149, 159, 169, 179, 189, 198]
N_AZ, N_EL = 192, 96
STRIDE = 8
N_FIT = 16


def main():
    meta = HE.load_meta()
    train = [i for i in range(len(meta["frames"])) if i not in set(EVAL_FRAMES)]
    frames = [meta["frames"][i] for i in train[:N_FIT]]
    print("fit frames:", [f["file_path"] for f in frames])
    ds_, rs_ = [], []
    for f in frames:
        o, d, r = HE.load_view(meta, f, STRIDE)
        ds_.append(d); rs_.append(r)
    d = np.concatenate(ds_); rad = np.concatenate(rs_)
    print(f"fit rays {len(d)}")
    env, meta0 = HE.shell_init(d, rad, n_az=N_AZ, n_el=N_EL)
    print(f"bins {meta0['n_bins']}, filled {meta0['n_filled']}, prior {meta0['n_prior']}")
    torch.save({"centers": env.centers, "scales": env.scales, "quats": env.quats,
                "opacities": env.opacities, "sh": env.sh,
                "meta": meta0, "n_az": N_AZ, "n_el": N_EL, "stride": STRIDE,
                "fit_frames": [int(os.path.basename(f["file_path"]).split(".")[0]) for f in frames]},
               OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
