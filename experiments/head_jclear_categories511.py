"""Targeted JClear category coverage: shell-near, near-shell, two-near,
shell-only, empty/fallback, ties-candidate and boundary/far rays.

Covers in-bound aimed rays (validation-style), out-of-bound near origins
(fallback brute-force path) aimed at near centers (shell_near), and random
out-of-bound origins/directions (empty keep=false).  Keeps the frozen
ShellCuda geometry and compares only JClear keep=false rows to the
independent shell-only brute-force top-2 reference.
"""
import json
import os
import sys
import numpy as np
import torch

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("PYTHONUTF8", "1")


def classify(qc, qcfg, clear511, mod, jkey, O, D):
    ot = torch.tensor(O, dtype=torch.float64, device="cuda")
    dt = torch.tensor(D, dtype=torch.float64, device="cuda")
    _, aux = qc.forward(ot, dt, qcfg)
    ids = aux["ids"].cpu().numpy()
    valid = aux["valid"].bool().cpu().numpy()
    keep = aux["keep"].bool().cpu().numpy()
    kf = ~keep
    v0, v1 = valid[:, 0], valid[:, 1]
    i0, i1 = ids[:, 0], ids[:, 1]
    cat = {
        "two_near": kf & v0 & v1 & (i0 >= 4605) & (i1 >= 4605),
        "near_shell": kf & v0 & v1 & (i0 >= 4605) & (i1 < 4605),
        "shell_near": kf & v0 & v1 & (i0 < 4605) & (i1 >= 4605),
        "shell_only": kf & (valid & (ids < 4605)).any(1) & ~(valid & (ids >= 4605)).any(1),
        "empty": kf & ~valid.any(1),
        "near_only": kf & (valid & (ids >= 4605)).any(1),
    }
    return keep, cat


def main():
    import head_jclear_validate511 as V
    s = V.setup()
    qc, qcfg, mod, jkey, clear511 = (s["qc"], s["qcfg"], s["compiled"],
                                     s["jkey"], s["clear511"])
    rng = np.random.default_rng(1201)
    found = {k: [] for k in ("shell_near", "empty", "two_near", "near_shell",
                             "shell_only", "near_only")}
    seen = {k: 0 for k in found}
    keep_true_samples = []

    def harvest(O, D, want, cap=120):
        keep, masks = classify(qc, qcfg, clear511, mod, jkey, O, D)
        if keep.any() and len(keep_true_samples) < 200:
            ix = np.flatnonzero(keep)
            take = rng.choice(ix, min(200 - len(keep_true_samples), len(ix)),
                              replace=False)
            for t in take:
                keep_true_samples.append((O[t], D[t]))
        for k, m in masks.items():
            seen[k] += int(m.sum())
            need = cap - len(found[k])
            if need > 0 and m.any():
                ix = np.flatnonzero(m)
                take = rng.choice(ix, min(need, len(ix)), replace=False)
                for t in take:
                    found[k].append((O[t], D[t]))

    # 1. in-bound aimed rays (validation style): two_near / near_shell / shell_only
    n = 60000
    O = rng.normal(size=(n, 3)); O /= np.linalg.norm(O, axis=1, keepdims=True)
    O *= 0.55 * np.cbrt(rng.random(n))[:, None]
    ci = rng.integers(0, 13, n)
    T = qc.cen_n.cpu().numpy()[ci] + rng.normal(size=(n, 3)) * 0.015
    D = T - O; D /= np.linalg.norm(D, axis=1, keepdims=True)
    harvest(O, D, "aimed_in")

    # 2. out-of-bound origins aimed near centers (fallback path): shell_near
    n = 80000
    O = rng.normal(size=(n, 3)); O /= np.linalg.norm(O, axis=1, keepdims=True)
    O *= rng.uniform(1.0, 2.5, (n, 1))
    ci = rng.integers(0, 13, n)
    T = qc.cen_n.cpu().numpy()[ci] + rng.normal(size=(n, 3)) * 0.04
    D = T - O; D /= np.linalg.norm(D, axis=1, keepdims=True)
    harvest(O, D, "outside_aim_near")

    # 3. random out-of-bound origins/directions (fallback): empty keep=false
    n = 80000
    O = rng.normal(size=(n, 3)); O /= np.linalg.norm(O, axis=1, keepdims=True)
    O *= rng.uniform(1.0, 2.5, (n, 1))
    D = rng.normal(size=(n, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True)
    harvest(O, D, "outside_rand")

    # 4. shell-shell bisector candidates (equal angular radius; near-tie stress)
    bf = qc.bf
    sh = qc.shell_global.cpu().numpy()
    cen = bf.centers[sh].cpu().numpy()
    ties = []
    for a in range(0, min(len(cen), 600), 2):
        d = np.linalg.norm(cen - cen[a], axis=1)
        for b in np.argsort(d)[1:3]:
            mid = cen[a] + cen[b]
            nm = np.linalg.norm(mid)
            if nm > 1e-9:
                ties.append((np.zeros(3), mid / nm))
    Ot = np.array([x[0] for x in ties]); Dt = np.array([x[1] for x in ties])
    keep_t, masks_t = classify(qc, qcfg, clear511, mod, jkey, Ot, Dt)
    tie_candidates = int(len(ties))

    order = ["shell_near", "empty", "two_near", "near_shell", "shell_only",
             "near_only"]
    OO = np.stack([x[0] for k in order for x in found[k]] +
                  [x[0] for x in keep_true_samples] +
                  [x[0] for x in ties[:200]])
    DD = np.stack([x[1] for k in order for x in found[k]] +
                  [x[1] for x in keep_true_samples] +
                  [x[1] for x in ties[:200]])
    ot = torch.tensor(OO, dtype=torch.float64, device="cuda")
    dt = torch.tensor(DD, dtype=torch.float64, device="cuda")
    outJ, auxJ = qc.forward(ot, dt, qcfg)
    keep = auxJ["keep"].bool()
    fb = auxJ["fb"].bool()
    with clear511.jclear(qc, mod, jkey):
        outC, auxC = qc.forward(ot, dt, qcfg)
    kf = ~keep
    ids_ref, val_ref, ref_out, tmin, tsec = V.brute_shell_ref(qc, qcfg, ot, dt, kf)
    res = {
        "n_extra": int(len(OO)),
        "categories": {k: len(v) for k, v in found.items()},
        "pool_counts": seen,
        "tie_candidates_tested": tie_candidates,
        "ties_in_injected": 200,
        "ties_count_from_shell_minmax": int(((tmin - tsec).abs() < 1e-12).sum().item()),
        "keep_false_rows": int(kf.sum()),
        "keep_true_rows": int(keep.sum().item()),
        "fallback_keepfalse_rows": int((fb & kf).sum().item()),
        "ids_eq_ref": bool(torch.equal(auxC["ids"][kf], ids_ref)),
        "valid_eq_ref": bool(torch.equal(auxC["valid"][kf], val_ref)),
        "output_rel_l1": V.rel_l1_t(outC[kf], ref_out),
        "output_maxabs": float((outC[kf] - ref_out).abs().max().item()) if kf.any() else 0.0,
        "keep_true_bitwise": bool(torch.equal(outC[keep], outJ[keep])),
    }
    res["pass"] = bool(
        all(res["categories"][k] > 0 for k in
            ("shell_near", "empty", "two_near", "near_shell", "shell_only")) and
        res["fallback_keepfalse_rows"] > 0 and res["keep_true_rows"] > 0 and
        res["ids_eq_ref"] and res["valid_eq_ref"] and res["output_rel_l1"] <= 1e-9 and
        res["keep_true_bitwise"])
    with open(ROOT + "/results/head_partition_511/jclear_categories.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("[jclear_categories]", json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
