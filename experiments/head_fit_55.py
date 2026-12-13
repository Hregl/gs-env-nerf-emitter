"""§5.5 response fit: build [3,14,14] matrices, validate the linear model,
run the four-group leave-one-out fits and produce T/F/P.

All inputs are raw (un-denoised) 256-spp linear renders on the GS object and
the linear EXR observations; the fit uses seed 2001 and the check seed 3001.
"""
import json
import os
import sys

import cv2
import numpy as np
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
sys.path.insert(0, r"D:/projPaperNew/Head_5_5/Head_5_5")
sys.path.insert(0, r"D:/projPaperNew/experiments")
from head55_fit import block, cost, fit  # noqa: E402

OUT = r"D:/projPaperNew/results/head_capacity_55"
DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
LIGHTS = ("S",) + tuple(f"P{j:02d}" for j in range(13)) + ("A", "V")
FIT_SEED, CHECK_SEED = 2001, 3001


def obs_masked(stem):
    img = cv2.imread(os.path.join(DATA, "images", stem + ".exr"),
                     cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", stem + ".png"), cv2.IMREAD_GRAYSCALE)
    if m.shape[:2] != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    return img[m > 127]


def main():
    qz = np.load(os.path.join(OUT, "..", "head_radial_54", "q_calib_gs.npz"))
    q, q_frames = qz["q"], qz["q_frames"]
    meta = json.load(open(os.path.join(OUT, "..", "head_radial_54", "lights.json")))
    rl = json.load(open(os.path.join(OUT, "response_lights.json")))
    m = np.array(rl["probe_max_rgb"])
    frames = sorted(json.load(open(os.path.join(OUT, "resp", "A.json")))["frames"],
                    key=lambda s: s)
    nfr = len(frames)
    resp = {}
    for L in LIGHTS:
        p = os.path.join(OUT, "resp", f"gs_{L}_lin.npz")
        resp[L] = np.load(p)
        meta[L] = json.load(open(os.path.join(OUT, "resp", f"{L}.json")))
    masks = {}
    obs = {}
    for stem in frames:
        obs[stem] = obs_masked(stem)
    # A's near emission (13,3) from the base checkpoint
    import torch
    ck = torch.load(r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt",
                    map_location="cpu", weights_only=False)
    eA = torch.clamp(0.5 + 0.28209479177387814 * ck["sh"].double()[:, 0, :], min=0)[4605:].numpy()
    scale = np.tile(m, (13, 1))
    rep = {"frames": frames, "n_frames": nfr, "probe_scale": scale.tolist(),
           "validation": {}, "spectra": {}, "dark_rows": {}, "folds": {}, "final": {}}

    # ---- linear-model validation on A and V
    def predict(lightname, stem, seed, e_light):
        S = resp["S"][f"{stem}_{seed}"].astype(np.float64)
        out = S.copy()
        for j in range(13):
            Pj = resp[f"P{j:02d}"][f"{stem}_{seed}"].astype(np.float64)
            out += (Pj - S) * (e_light[j] / scale[j])[None, :]
        return out

    val = {}
    for light, e_light in (("A", eA), ("V", None)):
        if light == "V":
            V = torch.load(os.path.join(OUT, "lights", "V.pt"), map_location="cpu",
                           weights_only=False)
            e_light = torch.clamp(0.5 + 0.28209479177387814 * V["sh"].double()[:, 0, :],
                                  min=0)[4605:].numpy()
        for seed in (FIT_SEED, CHECK_SEED):
            for stem in frames:
                pred = predict(light, stem, seed, e_light)
                act = resp[light][f"{stem}_{seed}"].astype(np.float64)
                S = resp["S"][f"{stem}_{seed}"].astype(np.float64)
                dn, da = pred - S, act - S
                den = max(np.abs(da).sum(), 1e-30)
                val.setdefault(light, {}).setdefault(str(seed), []).append(
                    {"stem": stem, "rel_l1": float(np.abs(dn - da).sum() / den),
                     "abs_err": float(np.abs(dn - da).sum()),
                     "max": float(np.abs(dn - da).max()),
                     "p999": float(np.percentile(np.abs(dn - da), 99.9)),
                     "den": float(np.abs(da).sum())})
            v = val[light][str(seed)]
            print(f"predict {light} seed {seed}: relL1 max {max(x['rel_l1'] for x in v):.2e} "
                  f"median {np.median([x['rel_l1'] for x in v]):.2e}", flush=True)
    rep["validation"] = val

    # ---- blocks and spectra
    blocks = {}
    for seed in (FIT_SEED, CHECK_SEED):
        arr = np.zeros((nfr, 3, 14, 14))
        for i, stem in enumerate(frames):
            S = resp["S"][f"{stem}_{seed}"].astype(np.float64)
            probes = np.stack([resp[f"P{j:02d}"][f"{stem}_{seed}"].astype(np.float64)
                               for j in range(13)], 0)
            A = resp["A"][f"{stem}_{seed}"].astype(np.float64)
            arr[i] = block(S, probes, obs[stem], A, eA, scale)
        blocks[seed] = arr
        np.savez(os.path.join(OUT, f"blocks_{seed}.npz"), blocks=arr)
        print("blocks", seed, arr.shape, "finite", bool(np.isfinite(arr).all()), flush=True)
    # spectra per channel (mean over frames)
    for seed in (FIT_SEED, CHECK_SEED):
        H = blocks[seed][:, :, :13, :13].mean(0)
        sp = {}
        for c in range(3):
            # singular values of the response matrix (H = X X^T / norm)
            sv = np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (H[c] + H[c].T))[::-1], 0.0))
            sp[str(c)] = {"singular": sv.tolist(),
                          "n_over_1pct": int((sv > sv[0] * 0.01).sum()),
                          "n_over_5pct": int((sv > sv[0] * 0.05).sum())}
        rep["spectra"][str(seed)] = sp
        print("spectra", seed, {c: sp[c]["n_over_1pct"] for c in sp}, flush=True)
    # dark / bright row response magnitudes
    dr = {}
    for j in range(13):
        mags = [np.linalg.norm(resp[f"P{j:02d}"][f"{st}_{FIT_SEED}"]
                               - resp["S"][f"{st}_{FIT_SEED}"]) for st in frames]
        dr[f"P{j:02d}"] = {"emission": eA[j].tolist(),
                           "response_norm_mean": float(np.mean(mags))}
    rep["dark_rows"] = dr
    print("rows", {k: (round(v["emission"][0], 1), round(v["response_norm_mean"], 3))
                for k, v in dr.items()}, flush=True)

    # ---- folds: leave one rotation group out
    grp = np.array([json.load(open(os.path.join(OUT, "resp", "A.json")))["frames"][s]["group"]
                    for s in frames])
    groups = sorted(set(grp.tolist()))
    folds = {}
    lam_note = {}
    for g in groups:
        tr = grp != g
        te = grp == g
        q_tr = q_frames[tr].mean(0)
        lamps, diag = fit(blocks[FIT_SEED][tr], eA, q_tr)
        row = {"n_train": int(tr.sum()), "n_hold": int(te.sum()),
               "proxy_loss_train": diag["proxy_loss"],
               "holdout": {}}
        for seed in (FIT_SEED, CHECK_SEED):
            Mh = blocks[seed][te].mean(0)
            row["holdout"][str(seed)] = {
                k: cost(Mh, v, eA) for k, v in dict(A=eA, **lamps).items()}
        row["E_ratio_F_over_A"] = ((q_tr @ lamps["F"]) / (q_tr @ eA)).tolist()
        row["E_ratio_T_over_A"] = ((q_tr @ lamps["T"]) / (q_tr @ eA)).tolist()
        row["E_ratio_P_over_A"] = ((q_tr @ lamps["P"]) / (q_tr @ eA)).tolist()
        row["param_F"] = lamps["F"].tolist()
        row["param_T"] = lamps["T"].tolist()
        folds[str(int(g))] = row
        print("fold", int(g), "holdout", {s: {k: round(x, 5) for k, x in
                                              row["holdout"][s].items()}
                                          for s in row["holdout"]}, flush=True)
    rep["folds"] = folds

    # ---- final fit on all 32 frames (seed 2001)
    q_all = q_frames.mean(0)
    lamps, diag = fit(blocks[FIT_SEED], eA, q_all)
    rep["final"] = {"proxy_loss": diag["proxy_loss"],
                    "channels": diag["channels"],
                    "E_A": (q_all @ eA).tolist(),
                    "E_T": (q_all @ lamps["T"]).tolist(),
                    "E_F": (q_all @ lamps["F"]).tolist(),
                    "E_P": (q_all @ lamps["P"]).tolist(),
                    "lamps": {k: v.tolist() for k, v in lamps.items()}}
    # second solve with the check seed for stability
    lamps2, diag2 = fit(blocks[CHECK_SEED], eA, q_all)
    rep["final_check_seed"] = {
        "rel_F": float(np.linalg.norm(lamps2["F"] - lamps["F"]) /
                       max(np.linalg.norm(lamps["F"]), 1e-30)),
        "rel_T": float(np.linalg.norm(lamps2["T"] - lamps["T"]) /
                       max(np.linalg.norm(lamps["T"]), 1e-30)),
        "lamps": {k: v.tolist() for k, v in lamps2.items()}}
    # write the three locked lamps (near rows only; shell untouched)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import head_55_lib as H
    for name in ("T", "F", "P"):
        e = torch.clamp(0.5 + 0.28209479177387814 * ck["sh"].double()[:, 0, :], min=0).clone()
        e[4605:] = torch.tensor(lamps[name])
        r = H.write_light(e, name, base_ck=ck,
                          meta_extra={"capacity_light": name})
        rep["final"][f"light_{name}"] = r
        print("wrote", name, "changed", r["changed_rows"], flush=True)
    json.dump(rep, open(os.path.join(OUT, "fit55.json"), "w"), indent=1)
    ea = np.array(rep["final"]["E_A"])
    print("final E ratios", {k: np.round(np.array(rep["final"][k]) / ea, 6).tolist()
                             for k in ("E_T", "E_F", "E_P")}, flush=True)
    print("proxy loss", {k: round(v, 6) for k, v in diag["proxy_loss"].items()}, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
