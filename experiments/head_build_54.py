"""§5.4 §3: build the four candidate lights and verify the write-back.

A: base light.
B: D = {4610, 4614} rows times (1 - beta).
C: B plus M / q_c on the centre row 4612.
L: B plus the three already-emissive rows H = {4607, 4611, 4613} scaled per
   channel by 1 + M_k / sum_{j in H} q_j e_jk.
beta = 0.5, M = beta * sum_{j in D} q_j e_j.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")

C0 = 0.28209479177387814
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_radial_54"
D = (4610, 4614)
CENTRE = 4612
H = (4607, 4611, 4613)
BETA = 0.5


def build(ck, q_local, kind):
    sh0 = ck["sh"].double().clone()
    e0 = torch.clamp(0.5 + C0 * sh0[:, 0, :], min=0)
    e = e0.clone()
    # q is stored for local rows 4605..4617
    q = {4605 + i: float(q_local[i]) for i in range(len(q_local))}
    M = BETA * sum(q[j] * e0[j] for j in D)
    info = {"kind": kind}
    if kind == "A":
        pass
    elif kind == "B":
        for j in D:
            e[j] = e0[j] * (1.0 - BETA)
    elif kind == "C":
        for j in D:
            e[j] = e0[j] * (1.0 - BETA)
        info.update({"M": M.tolist(), "q_centre": q[CENTRE]})
        e[CENTRE] = e0[CENTRE] + M / q[CENTRE]
    elif kind == "L":
        for j in D:
            e[j] = e0[j] * (1.0 - BETA)
        denom = torch.stack([sum(q[j] * e0[j][k] for j in H) for k in range(3)])
        info.update({"M": M.tolist(), "denom_H": denom.tolist()})
        scale = 1.0 + M / denom
        info["H_scale"] = scale.tolist()
        for j in H:
            e[j] = e0[j] * scale
    changed = (e != e0).any(dim=1)
    sh = sh0.clone()
    sh[changed, 0, :] = (e[changed] - 0.5) / C0
    info["changed_rows"] = changed.nonzero().flatten().tolist()
    return sh, e, e0, info


def main():
    os.makedirs(os.path.join(OUT, "lights"), exist_ok=True)
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    qz = np.load(os.path.join(OUT, "q_calib_gs.npz"))
    q_local = qz["q"]
    e0 = torch.clamp(0.5 + C0 * ck["sh"].double()[:, 0, :], min=0)
    EA = sum(float(q_local[i]) * e0[4605 + i] for i in range(len(q_local)))
    rep = {"beta": BETA, "D": list(D), "centre": CENTRE, "H": list(H),
           "q_local": q_local.tolist(), "E_A": EA.tolist(),
           "rows": {}}
    for kind in ("A", "B", "C", "L"):
        sh, e, _, info = build(ck, q_local, kind)
        ck2 = dict(ck)
        ck2["sh"] = sh.float()
        ck2["meta"] = dict(ck["meta"])
        ck2["meta"]["radial_candidate"] = kind
        ck2["meta"]["beta"] = BETA
        path = os.path.join(OUT, "lights", f"{kind}.pt")
        torch.save(ck2, path)
        # reload and verify the write-back
        ck3 = torch.load(path, map_location="cpu", weights_only=False)
        e3 = torch.clamp(0.5 + C0 * ck3["sh"].double()[:, 0, :], min=0)
        wb = float((e3 - e).abs().max())
        E = sum(float(q_local[i]) * e3[4605 + i] for i in range(len(q_local)))
        dev = (E - EA).abs() / EA.clamp_min(1e-30)
        info.update({"writeback_max_abs": wb, "E": E.tolist(), "E_dev": dev.tolist(),
                     "path": path})
        rep["rows"][kind] = info
        print(kind, "changed", info["changed_rows"], "writeback",
              f"{wb:.2e}", "E", np.round(E.tolist(), 6).tolist(),
              "dev", np.round(dev.tolist(), 3).tolist(), flush=True)
    # A/C/L must preserve the integral to 1e-5 per channel (B intentionally not)
    ok = all(float(v) <= 1e-5 for k in ("A", "C", "L")
             for v in rep["rows"][k]["E_dev"])
    rep["energy_preserved_1e-5"] = bool(ok)
    json.dump(rep, open(os.path.join(OUT, "lights.json"), "w"), indent=1)
    print("energy_preserved_1e-5:", ok)
    print("DONE")


if __name__ == "__main__":
    main()
