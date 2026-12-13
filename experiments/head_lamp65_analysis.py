"""§4.65 step-1 analysis: learnable lamp-face error structure + object coverage."""
import json, os, sys
import numpy as np

OUT = r"D:/projPaperNew/results/head_lamp_learn_65"
NOLAMP = ["0004", "0028", "0066", "0104", "0141", "0154", "0166", "0191"]
LAMP = ["0016", "0041", "0054", "0078", "0091", "0116", "0128", "0178"]
PB = 6
CB_EDGES = np.array([0.25, 0.5, 0.75])
PH_EDGES = np.linspace(-np.pi, np.pi, 9)[1:-1]


def pbin(X, Y):
    ex = np.linspace(-1, 1, PB + 1)
    bx = np.clip(np.digitize(X, ex[1:-1]), 0, PB - 1)
    by = np.clip(np.digitize(Y, ex[1:-1]), 0, PB - 1)
    return bx * PB + by


def dbin(ct, ph):
    cb = np.clip(np.digitize(ct, CB_EDGES), 0, 3)
    pb = np.clip(np.digitize(ph, PH_EDGES), 0, 7)
    return cb * 8 + pb


def feats(X, Y, ct, ph, mode):
    one = np.ones_like(X)
    base = [one]
    if mode in ("pos", "dir"):
        base += [X, Y]
    if mode == "dir":
        base += [ct, ct * ct, np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)]
    return np.stack(base, 1)


def main():
    d = np.load(os.path.join(OUT, "camera_obs.npz"))
    frame, group = d["frame"], d["group"]
    X, Y, ct, ph = d["X"], d["Y"], d["cos_theta"], d["phi"]
    obs, gs = d["obs"], d["gs"]
    ok = np.isfinite(obs) & np.isfinite(gs) & (obs > 0) & (gs > 1e-4) & np.isfinite(X) & np.isfinite(Y)
    frame, group = frame[ok], group[ok]
    X, Y, ct, ph = X[ok], Y[ok], ct[ok], ph[ok]
    obs, gs = obs[ok], gs[ok]
    w = np.log(obs / gs)
    res = {"n_obs": int(len(w)), "n_frames_with_obs": int(len(np.unique(frame))),
           "groups": sorted(np.unique(group).tolist()),
           "w_mean": float(w.mean()), "w_std": float(w.std())}
    print("obs", res["n_obs"], "frames", res["n_frames_with_obs"], "w mean %.3f std %.3f" % (w.mean(), w.std()))
    # position-bin structure
    pb = pbin(X, Y); db = dbin(ct, ph)
    means, within, counts = [], [], []
    for b in range(PB * PB):
        m = pb == b
        if m.sum() >= 20:
            means.append(w[m].mean()); within.append(w[m].std()); counts.append(int(m.sum()))
    res["position_bins"] = {"n_bins_used": len(means), "between_std": float(np.std(means)),
                            "within_mean": float(np.mean(within)), "counts": counts}
    print("position bins used %d between std %.3f within mean %.3f" % (
        len(means), np.std(means), np.mean(within)))
    # leave-one-group-out models
    folds = {}
    for g in sorted(np.unique(group)):
        tr = group != g; te = ~tr
        if te.sum() < 50 or tr.sum() < 200:
            continue
        row = {}
        for name, mode in (("M0", "const"), ("Mpos", "pos"), ("Mdir", "dir")):
            Ftr = feats(X[tr], Y[tr], ct[tr], ph[tr], mode)
            Fte = feats(X[te], Y[te], ct[te], ph[te], mode)
            coef, *_ = np.linalg.lstsq(Ftr, w[tr], rcond=None)
            pred = Fte @ coef
            row[name] = float(np.sqrt(np.mean((w[te] - pred) ** 2)))
        row["n_te"] = int(te.sum())
        row["red_pos"] = 1 - row["Mpos"] / row["M0"]
        row["red_dir_vs_pos"] = 1 - row["Mdir"] / row["Mpos"]
        row["red_dir_vs_0"] = 1 - row["Mdir"] / row["M0"]
        folds[str(g)] = row
        print("fold %s n_te %d rms0 %.3f rms_pos %.3f rms_dir %.3f  red_pos %+.3f red_dir_vs_pos %+.3f" % (
            g, row["n_te"], row["M0"], row["Mpos"], row["Mdir"], row["red_pos"], row["red_dir_vs_pos"]))
    res["folds"] = folds
    folds_ok = len(folds) == 4
    pos_ok = folds_ok and sum(1 for r in folds.values() if r["red_pos"] >= 0.10) >= 3
    dir_ok = folds_ok and sum(1 for r in folds.values() if r["red_dir_vs_pos"] >= 0.05) >= 3
    res["model_reading"] = {"pos_dominated": bool(pos_ok and not dir_ok),
                            "direction_stable": bool(dir_ok),
                            "neither": bool(not (pos_ok or dir_ok))}
    # observation cells for coverage
    cells = pb * 32 + db
    dframes = {}
    cell_n = {}; cell_frames = {}
    for c, f in zip(cells, frame):
        cell_n[c] = cell_n.get(c, 0) + 1
        cell_frames.setdefault(c, set()).add(int(f))
    covered = {c for c in cell_n if cell_n[c] >= 5 and len(cell_frames[c]) >= 3}
    res["obs_cells"] = {"n_cells_with_obs": len(cell_n), "n_covered": len(covered)}
    print("obs cells", len(cell_n), "covered", len(covered))
    # object coverage + NeRF diagnostic
    cov = {}
    for host in ("gs", "nerf"):
        p = os.path.join(OUT, f"object_{host}.npz")
        if not os.path.exists(p):
            print("missing", p); continue
        o = np.load(p)
        R = json.load(open(os.path.join(OUT, f"object_{host}.json")))
        stems = list(R["frames"].keys())
        fu = list(dict.fromkeys(o["frame"].tolist()))
        fmap = {int(j): stems[i] for i, j in enumerate(fu)} if len(fu) == len(stems) else {}
        opb = pbin(o["gx"], o["gy"]); odb = dbin(np.clip(o["cos_theta"], 0, 1), o["phi"])
        ocell = opb * 32 + odb
        iscov = np.array([c in covered for c in ocell])
        name = np.array([fmap.get(int(j), "?") for j in o["frame"]])
        grp = np.where(np.isin(name, LAMP), "lamp", np.where(np.isin(name, NOLAMP), "nolamp", "?"))
        rel = (o["gs"] - o["nerf"]) / (np.abs(o["gs"]) + np.abs(o["nerf"]) + 1e-9)
        c = {"n_q": int(len(ocell)),
             "coverage_all": float(iscov.mean()),
             "coverage_lamp": float(iscov[grp == "lamp"].mean()) if (grp == "lamp").any() else None,
             "coverage_nolamp": float(iscov[grp == "nolamp"].mean()) if (grp == "nolamp").any() else None,
             "gs_nerf_rel_abs_mean": float(np.abs(rel).mean()),
             "cells": {}}
        # per-cell NeRF diagnostic vs observed residual
        for cc in np.unique(ocell):
            m = ocell == cc
            if m.sum() < 20:
                continue
            obs_w = None
            if cc in cell_n:
                mm = cells == cc
                if mm.sum() >= 5:
                    obs_w = float(w[mm].mean())
            c["cells"][int(cc)] = {"n": int(m.sum()), "rel": float(rel[m].mean()),
                                   "obs_w": obs_w}
        cov[host] = c
        print("%s coverage all %.3f lamp %s nolamp %s  |gs-nerf| %.3f" % (
            host, c["coverage_all"],
            "%.3f" % c["coverage_lamp"] if c["coverage_lamp"] is not None else "-",
            "%.3f" % c["coverage_nolamp"] if c["coverage_nolamp"] is not None else "-",
            c["gs_nerf_rel_abs_mean"]))
        # worst object cells by |rel|
        top = sorted(c["cells"].items(), key=lambda kv: -abs(kv[1]["rel"]))[:8]
        print("  top |gs-nerf| cells:", [(k, round(v["rel"], 3), v["n"], None if v["obs_w"] is None else round(v["obs_w"], 3)) for k, v in top])
        # correlation between object rel and observed w over shared cells
        shared = [(v["rel"], v["obs_w"]) for v in c["cells"].values() if v["obs_w"] is not None]
        if len(shared) >= 5:
            a = np.array([s[0] for s in shared]); b = np.array([s[1] for s in shared])
            c["corr_rel_obs"] = float(np.corrcoef(a, b)[0, 1])
            print("  corr(object rel, observed w) over %d cells: %+.3f" % (len(shared), c["corr_rel_obs"]))
    res["coverage"] = cov
    # decision
    cov_ok = all(cov.get(h, {}).get("coverage_all", 0) >= 0.5 for h in ("gs", "nerf"))
    mr = res["model_reading"]
    if not cov_ok:
        dec = {"coverage_ok": False, "category": "insufficient_observations"}
    elif mr["pos_dominated"]:
        dec = {"coverage_ok": True, "category": "position_dominated"}
    elif mr["direction_stable"]:
        dec = {"coverage_ok": True, "category": "direction_stable"}
    else:
        dec = {"coverage_ok": True, "category": "neither_reproduces"}
    res["decision"] = dec
    print("decision", json.dumps(dec))
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
