"""§2.69: background lamp-region error versus the near lamp's global gain.

The background is independent of the object's SDF/albedo, so this scan is
checkpoint-free.  For the training cameras that see the chandelier (the fit's
inlier frames) and the held-out eval frames that see it, the observed bright
pixels (lum > 5, mask > 128 excluded) are the lamp region; the queried
radiance along those rays is compared with the observation for each gain of
the original lamp (radiance scaled by g, shell unchanged).  chunk 512 is used
(§2.67 shows the query is chunk-invariant).

Writes results/gain_scan_background.json.
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

import head_depth_phase1 as H
import head_phase2b_lamp as P2

ROOT = r"D:/projPaperNew/results"
DATA = (r"D:/projPaperNew/third_party/nerf-emitter-main/data/"
        "instant-ngp/head_in_staircase_v2_rotated")
GAINS = (0.037, 0.2, 0.4, 0.66, 1.0, 1.3)
MAX_PIX = 400
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_env(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    from gs_env import GaussianEnv
    return GaussianEnv(*(d[k].double().to(DEV) for k in
                         ("centers", "scales", "quats", "opacities", "sh")))


def main():
    H.DATA = DATA
    P2.DATA = DATA
    Ms, _ = H.load_frames()
    fit = torch.load(os.path.join(ROOT, "head_env_final_near.pt"),
                     map_location="cpu", weights_only=False)["meta"]["fit"]
    train_frames = [int(i) for i in fit["frames"]]
    hold_frames = []
    for i in P2.EVAL_FRAMES:
        st = H.bright_stats(i)
        if st is not None and st["n"] >= H.MIN_BRIGHT:
            hold_frames.append(int(i))
    print(f"training lamp-seeing cameras {len(train_frames)}, "
          f"held-out {len(hold_frames)}: {hold_frames}", flush=True)

    envs = {g: load_env(os.path.join(ROOT, f"head_env_gain{g}.pt")) for g in GAINS}
    from gs_env import QueryConfig, query
    cfg = QueryConfig(max_depth=16, support="icosphere", chunk_size=512)

    sets = {"train": train_frames, "heldout": hold_frames}
    out = {"gains": list(GAINS), "train_cameras": train_frames,
           "heldout_cameras": hold_frames, "sets": {}}
    for name, frames in sets.items():
        per_gain = {g: {"pred": 0.0, "obs": 0.0, "abs": 0.0, "n": 0} for g in GAINS}
        for i in frames:
            st = H.bright_stats(i)
            if st is None or st["n"] < H.MIN_BRIGHT:
                continue
            xs, ys, wobs = st["xs"], st["ys"], st["w"]
            if len(xs) > MAX_PIX:
                pick = np.linspace(0, len(xs) - 1, MAX_PIX).astype(int)
                xs, ys, wobs = xs[pick], ys[pick], wobs[pick]
            C, dirs = [], []
            for x, y in zip(xs, ys):
                c, dd = H.ray(Ms[i], x + 0.5, y + 0.5)
                C.append(c); dirs.append(dd)
            o = torch.tensor(np.array(C) * P2.SCENE_SCALE, dtype=torch.float64, device=DEV)
            dd = torch.tensor(np.array(dirs), dtype=torch.float64, device=DEV)
            obs = np.asarray(wobs, np.float64)  # luminance of the bright pixels
            for g in GAINS:
                with torch.no_grad():
                    L = query(envs[g], o, dd, cfg=cfg).mean(-1).cpu().numpy()
                a = per_gain[g]
                a["pred"] += float(L.sum()); a["obs"] += float(obs.sum())
                a["abs"] += float(np.abs(L - obs).sum()); a["n"] += len(xs)
        out["sets"][name] = {}
        for g in GAINS:
            a = per_gain[g]
            out["sets"][name][str(g)] = {
                "n_pixels": a["n"],
                "pred_over_obs": a["pred"] / max(a["obs"], 1e-12),
                "norm_l1": a["abs"] / max(a["obs"], 1e-12)}
            print(f"{name} gain {g}: pred/obs {a['pred']/max(a['obs'],1e-12):.4f} "
                  f"normL1 {a['abs']/max(a['obs'],1e-12):.4f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "gain_scan_background.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
