"""Item 2: calibrate the frozen GS light on training background pixels only.

The environment is split into its two components (background shell and the
near lamp) by zeroing the *emitted radiance* of the other component while
keeping its opacity, so transmittance and occlusion are unchanged.  With a
multiplicative RGB gain per component the compositing stays exact:

    L(g) = g_lamp * L_lamp + g_shell * L_shell

because the transmittance depends only on the opacities and the hit order.

Gains are fitted on background pixels of one set of cameras and selected on a
disjoint set of cameras; the 20 relight-evaluation frames are never used.
Four candidates are compared: original (1,1), lamp-only, shell-only, both.

Outputs:
    results/gs_light_calibration.json
    results/head_env_final_near_calib.pt   (baked gains, same Gaussians)

The gain is baked into the SH coefficients exactly:
    c'_0 = g*c_0 + 0.5*(g-1)/SH_C0,   c'_k = g*c_k  (k >= 1)
which gives emission' = g * emission.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")

import experiments.head_env as HE          # noqa: E402
from gs_env import GaussianEnv, QueryConfig, query  # noqa: E402

DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
ENV_PT = r"D:/projPaperNew/results/head_env_final_near.pt"
OUT_JSON = r"D:/projPaperNew/results/gs_light_calibration.json"
OUT_ENV = r"D:/projPaperNew/results/head_env_final_near_calib.pt"
SH_C0 = 0.28209479177387814
EVAL_FRAMES = {9, 19, 29, 39, 49, 59, 69, 79, 89, 99,
               109, 119, 129, 139, 149, 159, 169, 179, 189, 198}
STRIDE = 16
ORIG_SHELL_FIT = 16      # the shell was built from the first 16 training frames
N_FIT_CAMS = 24
N_VAL_CAMS = 16
CFG = QueryConfig(max_depth=16, support="sigma3")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_env():
    d = torch.load(ENV_PT, map_location="cpu", weights_only=False)
    env = GaussianEnv(d["centers"], d["scales"], d["quats"], d["opacities"], d["sh"])
    return env, d["meta"]


def zero_component(env: GaussianEnv, sl: slice) -> GaussianEnv:
    sh = env.sh.clone()
    sh[sl] = 0.0
    sh[sl, 0, :] = -0.5 / SH_C0       # emission = 0.5 + c0*Y0 = 0
    return GaussianEnv(env.centers, env.scales, env.quats, env.opacities, sh)


def collect(meta, frames, stride):
    os_, ds_, rs_ = [], [], []
    for f in frames:
        o, d, r = HE.load_view(meta, f, stride)
        os_.append(o); ds_.append(d); rs_.append(r)
    return (torch.tensor(np.concatenate(os_), dtype=torch.float64),
            torch.tensor(np.concatenate(ds_), dtype=torch.float64),
            torch.tensor(np.concatenate(rs_), dtype=torch.float64))


def lq(env, o, d):
    with torch.no_grad():
        return query(env, o.to(DEV), d.to(DEV), cfg=CFG).cpu()


def nnls2(A, b):
    """Non-negative least squares for 2 columns, by active-set enumeration."""
    best = None
    for mask in ((1, 1), (1, 0), (0, 1), (0, 0)):
        idx = [i for i, m in enumerate(mask) if m]
        if not idx:
            x = np.zeros(2)
        else:
            sol, *_ = np.linalg.lstsq(A[:, idx], b, rcond=None)
            if np.any(sol < 0):
                continue
            x = np.zeros(2)
            x[idx] = sol
        res = float(np.sum((A @ x - b) ** 2))
        if best is None or res < best[0]:
            best = (res, x)
    return best[1]


def rel_err(pred, obs):
    return float(np.abs(pred - obs).mean() / max(np.abs(obs).mean(), 1e-12))


def main():
    HE.DATA = DATA
    meta = HE.load_meta()
    train = [i for i in range(len(meta["frames"])) if i not in EVAL_FRAMES]
    fit_idx = train[ORIG_SHELL_FIT:ORIG_SHELL_FIT + N_FIT_CAMS]
    val_idx = train[ORIG_SHELL_FIT + N_FIT_CAMS:ORIG_SHELL_FIT + N_FIT_CAMS + N_VAL_CAMS]
    print("fit cams", fit_idx)
    print("val cams", val_idx)

    env, emeta = load_env()
    n_far, n_near = int(emeta["n_far"]), int(emeta["n_near"])
    print(f"env: {n_far} shell + {n_near} lamp = {len(env)}")

    env_shell = zero_component(env, slice(n_far, None))     # lamp zeroed
    env_lamp = zero_component(env, slice(0, n_far))         # shell zeroed

    out = {"fit_cameras": fit_idx, "val_cameras": val_idx,
           "original_shell_fit_cameras": train[:ORIG_SHELL_FIT],
           "stride": STRIDE, "n_far": n_far, "n_near": n_near,
           "note": "background pixels only; fit and val cameras are disjoint "
                   "from the 16 frames used to build the shell and from the 20 "
                   "relight-evaluation frames"}

    data = {}
    for name, idx in (("fit", fit_idx), ("val", val_idx)):
        frames = [meta["frames"][i] for i in idx]
        o, d, r = collect(meta, frames, STRIDE)
        L_full = lq(env, o, d)
        L_lamp = lq(env_lamp, o, d)
        L_shell = lq(env_shell, o, d)
        ident = float((L_lamp + L_shell - L_full).abs().max()
                      / max(float(L_full.abs().max()), 1e-12))
        print(f"{name}: {len(o)} rays, decomposition rel max err {ident:.2e}")
        data[name] = {"o": o, "d": d, "r": r.numpy(),
                      "Lf": L_full.numpy(), "Ll": L_lamp.numpy(),
                      "Ls": L_shell.numpy()}
        out[f"{name}_rays"] = int(len(o))
        out[f"{name}_decomposition_rel_err"] = ident

    fit = data["fit"]
    val = data["val"]
    cfg = {"orig": np.array([1.0, 1.0])}
    gains = {"orig": np.ones((2, 3))}
    for ch in range(3):
        a = fit["Ll"][:, ch]
        b = fit["Ls"][:, ch]
        r = fit["r"][:, ch]
        A = np.stack([a, b], 1)
        # lamp only (shell gain fixed to 1): solve for the lamp offset
        g = max(float(a @ (r - b) / (a @ a + 1e-30)), 0.0)
        gains.setdefault("lamp", np.ones((2, 3)))[0, ch] = g
        g2 = max(float(b @ (r - a) / (b @ b + 1e-30)), 0.0)
        gains.setdefault("shell", np.ones((2, 3)))[1, ch] = g2
        gains.setdefault("both", np.ones((2, 3)))[:, ch] = nnls2(A, r)
    for k, g in gains.items():
        print("gains", k, np.round(g, 4).tolist())
        out[f"gains_{k}"] = g.tolist()

    # evaluation on the held-out cameras, per component-dominated region
    def eval_model(g):
        pred = g[0][None] * val["Ll"] + g[1][None] * val["Ls"]
        obs = val["r"]
        lam = val["Ll"].mean(-1)
        sh = val["Ls"].mean(-1)
        lamp_dom = lam > sh
        res = {"all": {"rel": rel_err(pred, obs), "n": int(obs.shape[0])},
               "lamp_dominated": {"rel": rel_err(pred[lamp_dom], obs[lamp_dom]),
                                  "n": int(lamp_dom.sum())},
               "shell_dominated": {"rel": rel_err(pred[~lamp_dom], obs[~lamp_dom]),
                                   "n": int((~lamp_dom).sum())}}
        for c, nm in enumerate("rgb"):
            res[f"all_{nm}_rel"] = rel_err(pred[:, c], obs[:, c])
        return res

    out["val"] = {k: eval_model(np.asarray(g)) for k, g in gains.items()}
    # fit-side error too, for reference
    fit_pred = lambda g: g[0][None] * fit["Ll"] + g[1][None] * fit["Ls"]
    out["fit"] = {k: {"rel": rel_err(fit_pred(np.asarray(g)), fit["r"])}
                  for k, g in gains.items()}
    best = min(("orig", "lamp", "shell", "both"),
               key=lambda k: out["val"][k]["all"]["rel"])
    out["selected"] = best
    print("val errors:", {k: round(out["val"][k]["all"]["rel"], 4) for k in out["val"]})
    print("selected:", best)

    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=2)

    g = np.asarray(gains[best])
    if not np.allclose(g, 1.0):
        sh = env.sh.clone()
        scale = torch.tensor(g, dtype=sh.dtype)     # (2, 3)
        for sl, gi in ((slice(0, n_far), scale[1]),
                       (slice(n_far, None), scale[0])):
            sh[sl, 0, :] = sh[sl, 0, :] * gi + (0.5 * (gi - 1.0)) / SH_C0
            sh[sl, 1:, :] = sh[sl, 1:, :] * gi
        d = torch.load(ENV_PT, map_location="cpu", weights_only=False)
        d["sh"] = sh
        d.setdefault("meta", {})["calibration"] = {
            "model": best, "gains": g.tolist(),
            "fit_cameras": fit_idx, "val_cameras": val_idx,
            "val_rel": out["val"][best]["all"]["rel"]}
        torch.save(d, OUT_ENV)
        print("wrote", OUT_ENV)
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
