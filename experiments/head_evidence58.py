"""§5.8 evidence chain for the §5.7 interpretation (RUN §2.1).

Pure NumPy/JSON: table provenance and hashes, main-table marginal
recomputation, per-group gain energies on the 5703 calibration probes and
the 5704 check probes, and the ratio-dump sourcing facts.  No model access.
"""
import hashlib
import json
import os

import numpy as np

R = r"D:/projPaperNew"
C = os.path.join(R, "results/head_cross_57")
O = os.path.join(R, "results/head_sampling_58")
TAGS = ["AA", "NA", "AN", "NN", "K"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(O, exist_ok=True)
    rep = {"baseline": "f37a720"}
    # --- table provenance ---
    tables = {k: sha(os.path.join(C, k)) for k in
              ("table57.npz", "table57_s5702.npz", "table57_s96.npz",
               "table57_esc_a.npz", "table57_esc_b.npz")}
    b = json.load(open(os.path.join(C, "build57.json")))
    man = json.load(open(os.path.join(C, "manifest57.json")))
    match = {k: v[:16] == b["table_sha16"] for k, v in tables.items()}
    rep["tables"] = {
        "sha256": tables,
        "build57_internal_table_sha16": b["table_sha16"],
        "build57_matches": [k for k, v in match.items() if v],
        "build57_seed_shape": [b["direction_seed"], b["nx"], b["nd"], b["n_origin_per_frame"]],
        "manifest57_table57_sha16": man["inputs"]["table57"]["sha256"][:16],
        "render57_loads": "experiments/head_render_57.py TABLE = results/head_cross_57/table57.npz",
        "render57_mixed57_loads": "head_mixed_light_57.install(TABLE, GAINS, host) with the same path",
        "build57_overwritten": "build57.json was rewritten by the pre-registered 128-dir/96-pos build; its internal table_sha16 is esc_b, so its marginal/same-line diagnostics describe esc_b, not the formal table",
        "formal_table_sha16": tables["table57.npz"][:16],
        "validate57_A_cell_note": "validate57.json integral 18548.566 is a script-state artefact of the auxiliary A-cell check after the 96-grid comparison; the standalone identical check (validate57_cellsdbg.json, 512 cells, same seed/transform) gives 1.0321e-5",
    }
    # recompute the main table marginals
    t = dict(np.load(os.path.join(C, "table57.npz")))
    nx, nd = t["A_table"].shape[0], t["A_table"].shape[1]
    A = t["A_table"].astype(np.float64).reshape(nx, nd, 3)
    N = t["N_table"].astype(np.float64).reshape(nx, nd, 3)
    a = np.full(nx, 1.0 / nx); bb = np.full(nd, 1.0 / nd)
    vA = np.einsum("ijc,j->ic", A, bb); uA = np.einsum("ijc,i->jc", A, a)
    vN = np.einsum("ijc,j->ic", N, bb); uN = np.einsum("ijc,i->jc", N, a)
    muA = np.einsum("i,ic->c", a, vA); muN = np.einsum("i,ic->c", a, vN)
    rep["main_table_recompute"] = {
        "nx": int(nx), "nd": int(nd),
        "marginal_consistency_A": float(np.abs(muA - np.einsum("j,jc->c", bb, uA)).max()),
        "marginal_consistency_N": float(np.abs(muN - np.einsum("j,jc->c", bb, uN)).max()),
        "PA_vs_stored": float(np.abs(t["PA"].astype(np.float64) - vA).max()),
        "PN_vs_stored": float(np.abs(t["PN"].astype(np.float64) - vN).max()),
        "DA_vs_stored": float(np.abs(t["DA"].astype(np.float64) - uA).max()),
        "DN_vs_stored": float(np.abs(t["DN"].astype(np.float64) - uN).max()),
        "float16_step_note": "table arrays are float16; stored marginals are float64",
    }
    # --- per-group gain energies on 5703 (calibration) and 5704 (check) ---
    rep["gain_groups"] = {}
    for host in ("gs", "nerf"):
        cal = json.load(open(os.path.join(C, f"calib57_{host}.json")))
        gz = np.load(os.path.join(C, "gains57.npz"))
        gains = {k[len(f"gain_{host}_"):]: np.asarray(gz[k]) for k in gz.files
                 if k.startswith(f"gain_{host}_")}
        gs_gains = {k[len("gain_gs_"):]: np.asarray(gz[k]) for k in gz.files
                    if k.startswith("gain_gs_")}
        for seed in (5703, 5704):
            p = os.path.join(C, f"groups57_{host}_{seed}.json")
            if not os.path.exists(p):
                rep["gain_groups"][f"{host}_{seed}"] = {"status": "missing"}
                continue
            g = json.load(open(p))
            groups = sorted(set(float(x["group"]) for x in g["frames"]))
            out = {"per_group": {}, "gain_fixed": {k: v.tolist() for k, v in gains.items()},
                   "gs_scale_on_this_host": {}}
            for grp in groups:
                fr = [x for x in g["frames"] if float(x["group"]) == grp]
                row = {}
                for tag in TAGS:
                    V = np.mean([np.asarray(x["modes"][tag]["V"]) for x in fr], 0)
                    N = np.mean([np.asarray(x["modes"][tag]["N"]) for x in fr], 0)
                    if tag in gains:
                        gg = gains[tag]
                        rel = np.where(np.abs(N) > 1e-12, gg * V / N - 1, np.nan)
                        row[tag] = {"V": V.tolist(), "N": N.tolist(),
                                    "same_energy_rel": rel.tolist(),
                                    "abs_max": float(np.nanmax(np.abs(rel)))
                                    if np.isfinite(rel).any() else None}
                    if tag in gs_gains:
                        gg = gs_gains[tag]
                        rel = np.where(np.abs(N) > 1e-12, gg * V / N - 1, np.nan)
                        out["gs_scale_on_this_host"][f"{int(grp)}_{tag}"] = {
                            "same_energy_rel": rel.tolist(),
                            "abs_max": float(np.nanmax(np.abs(rel)))
                            if np.isfinite(rel).any() else None}
                out["per_group"][str(int(grp))] = row
            rep["gain_groups"][f"{host}_{seed}"] = out
    # --- ratio dump sourcing ---
    rep["ratio57_sourcing"] = {
        "dump_rows": "only queries inside the ellipse reach the NeRF op under M, so the dump is an inside subset, not all hits",
        "ratio_used": "hit-subset mean/luminance ratio without object labels or transport weights",
        "scale": "op dumps rgb before m_scale; the renderer multiplies by m_scale",
        "counter_note": "nerf_emitter_op defines its counter on a function-local class; repeated calls can overwrite same-name dumps",
        "0.435": "GS-host probe R-channel gain_K, not a render-query ratio",
        "1.08_1.13": "luminance ratios of frames 0004 and 0104 from the two dumps",
        "transport_weighted": "computed by head_replay58.py with T=var_dict['rgb'] before the light is multiplied",
    }
    json.dump(rep, open(os.path.join(O, "evidence58.json"), "w"), indent=1)
    print("build57 matches", rep["tables"]["build57_matches"])
    print("marg main", rep["main_table_recompute"]["marginal_consistency_A"],
          rep["main_table_recompute"]["marginal_consistency_N"])
    for k, v in rep["gain_groups"].items():
        if "per_group" not in v:
            print(k, v["status"]); continue
        grp = {g: {t: (round(x["abs_max"] * 100, 2) if x["abs_max"] is not None else None)
                   for t, x in row.items()} for g, row in v["per_group"].items()}
        print(k, grp)
    print("WROTE", os.path.join(O, "evidence58.json"))


if __name__ == "__main__":
    main()
