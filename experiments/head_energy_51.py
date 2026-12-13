"""§5.1.4–5.1.5: energy-matched controls and the tau cross-validation.

The near-lamp emitted energy is measured on a fixed object-position probe set
(unique surface origins x Fibonacci directions, equal solid angle) and the
soft-boundary variants are rescaled so that their emitted near energy matches
Q2.  Both the raw and the energy-matched variants are then scored on the
camera ROI and on the object-side NeRF diagnostic, with a 4-fold
leave-one-rotation-group-out split for the camera side.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
from gs_env.nearfield_50 import W_LUM, load_light
from gs_env.nearfield_51 import Decomp, G, H, load_meta, probe_dirs, radial
from gs_env.angular import AngularIndex
from gs_env.gaussians import GaussianEnv

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_support_51"
TAUS = (0.025, 0.05, 0.10, 0.20)
NPOINT = 400
NDIR = 512


def solid_weights(O, D, ell, rmax):
    t = ((ell["cen"][None] - O) @ ell["u"]) / np.where(
        np.abs(D @ ell["u"]) > 1e-9, D @ ell["u"], 1e-9)
    du = np.abs(D @ ell["u"])
    dA = np.pi * ell["a"] * ell["b"] * rmax * rmax / 26.0
    return dA * du / np.maximum(t * t, 1e-12)


def main():
    light = load_light(LIGHT)
    gs = GaussianEnv(*(torch.as_tensor(light[k], device="cuda")
                       for k in ("centers", "scales", "quats", "opacities", "sh"))
                     ).to(dtype=torch.float64)
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    cand = min(ix.k_bin, max(64, ix.k_req))
    dc = Decomp(light, ix)
    ell = load_meta(light)
    W = torch.tensor(W_LUM, dtype=torch.float64, device="cuda")
    rep = {"n_probe_points": NPOINT, "n_dirs": NDIR}

    # ---------------- probe set on the object surfaces
    zg = np.load(os.path.join(OUT, "rays_obj_gs.npz"))
    Oall = np.stack([zg["ox"], zg["oy"], zg["oz"]], 1)
    uniq = Oall[np.unique(Oall.round(6), axis=0, return_index=True)[1]]
    rng = np.random.default_rng(0)
    pts = uniq[rng.choice(len(uniq), min(NPOINT, len(uniq)), replace=False)]
    dirs = probe_dirs(NDIR)
    O = np.repeat(pts, NDIR, axis=0)
    D = np.tile(dirs, (len(pts), 1))
    r, pos = radial(O, D, ell)
    comp = dc.decompose(O, D, K=2, cand_k=cand, ell=ell)
    near = (comp["near"] @ W).cpu().numpy()
    omega = 4 * np.pi / NDIR
    Ht = np.where(pos, H(np.where(pos, r, 0)), 1.0)
    # near energy per probe point (mean over points), isotropic measure
    E_q2 = float((near * Ht).reshape(len(pts), NDIR).sum(1).mean() * omega)
    rep["probe_E_q2_near"] = E_q2
    scale = {}
    for tau in TAUS:
        Gt = np.where(pos, G(np.where(pos, r, 0), tau), 1.0)
        E = float((near * Gt).reshape(len(pts), NDIR).sum(1).mean() * omega)
        scale[tau] = E_q2 / max(E, 1e-12)
        rep.setdefault("probe", {})[str(tau)] = {"E_near": E, "scale_to_Q2": scale[tau]}
    print("[energy] probe", json.dumps(rep["probe"]), flush=True)

    # ---------------- apply energy matching to the saved variants
    def load_values(name):
        z = np.load(os.path.join(OUT, f"values_{name}.npz"))
        return z

    def matched_variants(z, tau, s):
        r = z["r"].astype(np.float64); pos = z["pos"]
        near = z["comp_near"].astype(np.float64) @ W_LUM
        far = z["comp_far"].astype(np.float64) @ W_LUM
        shell = z["comp_shell"].astype(np.float64) @ W_LUM
        full = near + far
        rr = np.where(pos, r, 0.0)
        Ht = np.where(pos, H(rr), 1.0)
        Gt = np.where(pos, G(rr, tau), 1.0)
        out = {"A": far + Ht * near,
               "B_s": Ht * (s * near + far) + (1 - Ht) * shell,
               "C_s": far + s * Gt * near,
               "D_s": Gt * (s * near + far) + (1 - Gt) * shell}
        # energy accounting on this set
        w = z["w"].astype(np.float64) if "w" in z else np.ones(len(r))
        out["_E"] = {"near_Q2": float((near * Ht * w).sum()),
                     "near_variant": float((s * near * Gt * w).sum()),
                     "full_Q2": float(((near * Ht + far) * w).sum()),
                     "shell": float((shell * w).sum())}
        return out

    for name in ("cam", "obj_gs", "obj_nerf"):
        z = load_values(name)
        ref = (z["obs"] if name == "cam" else z["nerf"]).astype(np.float64)
        rows = {}
        for tau in TAUS:
            s = scale[tau]
            mv = matched_variants(z, tau, s)
            row = {"scale": float(s)}
            for k in ("A", "B_s", "C_s", "D_s"):
                d = mv[k] - ref
                row[k] = {"mae": float(np.abs(d).mean()),
                          "rmse": float(np.sqrt((d * d).mean())),
                          "rel_l1": float(np.abs(d).sum() / max(np.abs(ref).sum(), 1e-12))}
            # raw D for reference (R unsuffixed variants)
            row["D_raw"] = {"mae": float(np.abs(z[f"D{tau}"].astype(np.float64) - ref).mean())}
            row["C_raw"] = {"mae": float(np.abs(z[f"C{tau}"].astype(np.float64) - ref).mean())}
            row["energy"] = mv["_E"]
            rows[str(tau)] = row
        rep.setdefault("variants", {})[name] = rows
        # 4-fold group split for the camera side (§5.1.5)
        if name == "cam":
            group = z["group"].astype(int)
            folds = {}
            for tau in TAUS:
                s = scale[tau]
                mv = matched_variants(z, tau, s)
                per = {}
                for g in sorted(set(group.tolist())):
                    te = group == g
                    per[str(g)] = {k: float(np.abs(mv[k][te] - ref[te]).mean())
                                   for k in ("A", "B_s", "C_s", "D_s")}
                folds[str(tau)] = per
            rep["camera_folds"] = folds
    json.dump(rep, open(os.path.join(OUT, "energy.json"), "w"), indent=1)
    for name in ("cam", "obj_gs", "obj_nerf"):
        print(f"[energy] {name}", json.dumps(
            {t: {k: round(v[k]["mae"], 2) for k in ("A", "B_s", "C_s", "D_s", "D_raw")}
             for t, v in rep["variants"][name].items()}), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
