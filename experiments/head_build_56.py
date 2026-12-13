"""§5.6 build the corrected near-only lights Gn, Un, H (and Pcalc check).

Reads the §5.5 light files, constructs targets with head56.near_design,
edits ONLY the near SH rows of the A checkpoint, and verifies the written
files: decoded values, shell SH byte identity, changed rows, calibration and
independent integrals (overall and per rotation group).
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
import head56 as ref

C0 = ref.C0
START, N = ref.START, ref.N
OUT = r"D:/projPaperNew/results/head_attribution_56"
R55 = r"D:/projPaperNew/results/head_capacity_55"
R54 = r"D:/projPaperNew/results/head_radial_54"
LIGHTS = os.path.join(OUT, "lights")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_ck(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def decode_t(ck):
    return torch.clamp(0.5 + C0 * ck["sh"].double()[:, 0, :], min=0).numpy()


def main():
    os.makedirs(LIGHTS, exist_ok=True)
    l55 = json.load(open(os.path.join(R55, "lights55.json")))
    fit = json.load(open(os.path.join(R55, "fit55.json")))
    paths = {"A": l55["A"]["path"], "B": l55["B"]["path"],
             "F": fit["final"]["light_F"]["path"],
             "P": fit["final"]["light_P"]["path"],
             "T": fit["final"]["light_T"]["path"]}
    cks = {k: load_ck(p) for k, p in paths.items()}
    e = {k: decode_t(c) for k, c in cks.items()}
    qz = np.load(os.path.join(R54, "q_calib_gs.npz"))
    q, qb, qf = qz["q"], qz["q_band"], qz["q_frames"]
    qj = json.load(open(os.path.join(R54, "q_calib_gs.json")))
    assert np.abs(qb.sum(0) - q).max() < 1e-14, "q_band does not sum to q"
    assert np.abs(qf.mean(0) - q).max() < 1e-9, "q_frames mean != q"
    order = sorted(qj["frames"], key=int)
    groups = np.array([qj["frames"][k]["group"] for k in order])
    files = [qj["frames"][k]["file"] for k in order]
    print("calib frames", len(order), "groups", {float(g): int((groups == g).sum())
                                                 for g in sorted(set(groups))})

    near = {k: e[k][START:] for k in e}
    targets = ref.near_design(near["A"], near["B"], near["F"], q)
    g, h = (q @ near["B"]) / (q @ near["A"]), (q @ near["F"]) / (q @ near["A"])
    print("g", g.tolist(), "1/h", (1 / h).tolist())
    np.testing.assert_allclose(targets["Pcalc"], near["P"], rtol=1e-6, atol=1e-6)
    print("Pcalc == archived P near rows")

    base_sh = np.asarray(cks["A"]["sh"].numpy())
    rep = {"source": "86014d2", "g": g.tolist(), "h": h.tolist(),
           "base_sha256": {k: sha(p) for k, p in paths.items()},
           "calib_frames": order, "calib_files": files,
           "calib_groups": groups.tolist(),
           "q": q.tolist(), "q_band": qb.tolist(), "q_frames": qf.tolist(), "lights": {}}
    for tag in ("Gn", "Un", "H"):
        t = np.asarray(targets[tag])
        sh = ref.edit_sh(base_sh, t)
        ck = dict(cks["A"])
        ck["sh"] = torch.from_numpy(sh).float()
        ck["meta"] = dict(cks["A"]["meta"], capacity_light=tag, capacity_round="5.6")
        p = os.path.join(LIGHTS, tag + ".pt")
        torch.save(ck, p)
        back = load_ck(p)
        rgb = ref.check_sh(np.asarray(cks["A"]["sh"].numpy()),
                           np.asarray(back["sh"].numpy()), t)
        ch = np.flatnonzero(np.any(np.asarray(t) != near["A"], axis=1))
        assert all(int(i) < 13 for i in ch), "indexing bug"
        ent = {"path": p, "sha256": sha(p), "changed_near": [START + int(i) for i in ch],
               "shell_changed": int((back["sh"][:START] != cks["A"]["sh"][:START]).sum()),
               "nonDC_changed": int((back["sh"][:, 1:] != cks["A"]["sh"][:, 1:]).sum()),
               "reload_max_abs": float(np.abs(rgb - t).max()),
               "integral": {}}
        assert ent["shell_changed"] == 0 and ent["nonDC_changed"] == 0
        for name, qq in (("calib", q), ("check_gs", np.load(os.path.join(R54, "q_check_gs.npz"))["q"]),
                         ("check_nerf", np.load(os.path.join(R54, "q_check_nerf.npz"))["q"])):
            E = qq @ rgb
            ent["integral"][name] = E.tolist()
        # calibration deviations (target vs matched reference, per channel)
        match = {"Gn": ("B", near["B"]), "Un": ("A", near["A"]), "H": ("A", near["A"])}[tag]
        Eg, Er = q @ rgb, q @ match[1]
        ent["calib_rel"] = (np.abs(Eg - Er) / Er).tolist()
        ent["check_rel"] = {}
        for name in ("check_gs", "check_nerf"):
            qq = np.load(os.path.join(R54, "q_" + name + ".npz"))["q"]
            Et, Erd = qq @ rgb, qq @ match[1]
            ent["check_rel"][name] = (np.abs(Et - Erd) / Erd).tolist()
        gq = []
        for grp in sorted(set(groups)):
            qgrp = qf[groups == grp].mean(0)
            gq.append(float(np.abs(qgrp @ rgb - qgrp @ match[1]).max() / (qgrp @ match[1]).min()))
        ent["group_rel_max"] = gq
        rep["lights"][tag] = ent
        print(tag, "sha", ent["sha256"][:12], "near", ent["changed_near"],
              "calib_rel", np.round(ent["calib_rel"], 10).tolist(),
              "group_rel", np.round(gq, 6).tolist(), "reload", ent["reload_max_abs"])

    # S: the near lamp switched off (shell and occlusion unchanged)
    s_target = np.zeros((13, 3))
    s_sh = ref.edit_sh(base_sh, s_target)
    s_ck = dict(cks["A"])
    s_ck["sh"] = torch.from_numpy(s_sh).float()
    s_ck["meta"] = dict(cks["A"]["meta"], capacity_light="S")
    s_path = os.path.join(LIGHTS, "S.pt")
    torch.save(s_ck, s_path)
    ref.check_sh(base_sh, np.asarray(load_ck(s_path)["sh"].numpy()), s_target)
    rep["lights"]["S"] = {"path": s_path, "sha256": sha(s_path),
                          "changed_near": [START + i for i in range(13) if near["A"][i].any()],
                          "shell_changed": 0, "integral": {}}
    print("S sha", rep["lights"]["S"]["sha256"][:12])

    # reference integrals of the matched lights
    rep["reference"] = {}
    for k in ("A", "B", "F", "P", "T"):
        rep["reference"][k] = {
            "calib": (q @ near[k]).tolist(),
            "check_gs": (np.load(os.path.join(R54, "q_check_gs.npz"))["q"] @ near[k]).tolist(),
            "check_nerf": (np.load(os.path.join(R54, "q_check_nerf.npz"))["q"] @ near[k]).tolist()}
    # negative control: the archived whole-table G must be caught by the guard
    oldG = l55["G"]["path"]
    if os.path.exists(oldG):
        ock = load_ck(oldG)
        try:
            ref.check_sh(base_sh, np.asarray(ock["sh"].numpy()), near["A"])
        except Exception as ex:
            rep["negative_control_old_G"] = {"caught": True, "error": str(ex)[:120],
                                             "shell_changed": int((ock["sh"][:START] != cks["A"]["sh"][:START]).sum())}
            print("negative control: old G rejected,", rep["negative_control_old_G"]["shell_changed"], "shell rows")
        else:
            rep["negative_control_old_G"] = {"caught": False}
    # synthetic negative: change one shell SH coefficient
    bad = base_sh.copy(); bad[0, 0, 0] = bad[0, 0, 0] + np.float32(1e-3)
    try:
        ref.check_sh(base_sh, bad, near["A"])
    except Exception as ex:
        rep["negative_control_synthetic"] = {"caught": True, "error": str(ex)[:120]}
    else:
        raise AssertionError("synthetic shell mutation not caught")

    # decoded near matrix of every candidate for the record
    rep["near_rgb"] = {k: near[k].round(6).tolist() for k in near}
    for tag in ("Gn", "Un", "H"):
        sh56 = np.asarray(load_ck(os.path.join(LIGHTS, tag + ".pt"))["sh"].numpy())
        rep["near_rgb"][tag] = ref.decode(sh56)[START:].round(6).tolist()
    json.dump(rep, open(os.path.join(OUT, "build56.json"), "w"), indent=1)
    print("WROTE", os.path.join(OUT, "build56.json"))


if __name__ == "__main__":
    main()
