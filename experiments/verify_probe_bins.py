"""Offline verification of the incident-direction probes (§2.42).

For every probe and seed, recompute the per-light totals and the mean
irradiance from the raw per-direction contributions, check that the 45-degree
bin sums reproduce the totals, and print the shell/lamp/NeRF breakdown of the
repeatable cam 102 (4,14) bin (az 112.5, el 22.5).

Writes results/probe_bin_verification.json.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results"
BIN_DEG = 45.0


def main():
    d = json.load(open(os.path.join(ROOT, "dark_side_probes.json")))
    out = {"n_spp": d["n_spp"], "bin_deg": BIN_DEG, "rows": []}
    for p in d["probes"]:
        for s in p["seeds"]:
            r = s["raw"]
            shell = np.asarray(r["shell_gb"])
            lamp = np.asarray(r["lamp_gb"])
            nerf = np.asarray(r["nerf_gb"])
            n = shell.shape[0]
            tot = {"shell": shell.sum(0), "lamp": lamp.sum(0),
                   "nerf": nerf.sum(0)}
            stored = {"shell": np.array(s["total_shell_gb"]),
                      "lamp": np.array(s["total_lamp_gb"]),
                      "nerf": np.array(s["total_nerf_gb"])}
            az = np.asarray(r["az"])
            el = np.asarray(r["el"])
            ia = (az // BIN_DEG).astype(int)
            ie = ((el + 90.0) // BIN_DEG).astype(int)
            bins = {}
            for j in range(n):
                b = bins.setdefault((int(ia[j]), int(ie[j])),
                                    {"shell": 0.0, "lamp": 0.0, "nerf": 0.0})
                b["shell"] += shell[j, 0]
                b["lamp"] += lamp[j, 0]
                b["nerf"] += nerf[j, 0]
            bsum = {k: sum(v[k] for v in bins.values())
                    for k in ("shell", "lamp", "nerf")}
            row = {"camera": p["camera"], "u": p["u"], "v": p["v"],
                   "seed": s["seed"], "n_dirs": int(n),
                   "total_from_raw": {k: float(v[0]) for k, v in tot.items()},
                   "total_stored": {k: float(v[0]) for k, v in stored.items()},
                   "total_raw_minus_stored_max": float(max(
                       np.abs(tot[k] - stored[k]).max() for k in tot)),
                   "bin_sum_minus_total_max": float(max(
                       abs(bsum[k] - float(tot[k][0])) for k in tot)),
                   "mean_E_from_raw": float((tot["shell"][0] + tot["lamp"][0]) / n),
                   "mean_E_stored": float(s["mean_irradiance_gb"][0]),
                   "mean_nerf_from_raw": float(tot["nerf"][0] / n)}
            out["rows"].append(row)
            if p["camera"] == 102 and (p["u"], p["v"]) == (4, 14):
                key = (int(112.5 // BIN_DEG), int((22.5 + 90.0) // BIN_DEG))
                b = bins.get(key)
                if b is not None:
                    out.setdefault("cam102_4_14_bin112_22", {})[f"seed{s['seed']}"] = {
                        "n_samples": int(sum(1 for j in range(n)
                                             if (ia[j], ie[j]) == key)),
                        "shell_g": b["shell"], "lamp_g": b["lamp"],
                        "nerf_g": b["nerf"], "gs_g": b["shell"] + b["lamp"],
                        "d_gs_nerf_g": b["shell"] + b["lamp"] - b["nerf"],
                        "shell_share_of_gs": b["shell"] / max(b["shell"] + b["lamp"], 1e-12),
                        "bin_share_of_total_d_gs_nerf_g":
                            (b["shell"] + b["lamp"] - b["nerf"]) /
                            max(out["rows"][-1]["total_from_raw"]["shell"]
                                + out["rows"][-1]["total_from_raw"]["lamp"]
                                - out["rows"][-1]["total_from_raw"]["nerf"], 1e-12)}
    with open(os.path.join(ROOT, "probe_bin_verification.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out.get("cam102_4_14_bin112_22", {}), indent=1))
    worst = max(out["rows"], key=lambda r: r["bin_sum_minus_total_max"])
    print("max |bin_sum-total| over all probes/seeds:",
          worst["bin_sum_minus_total_max"])
    print("max |raw-stored|:", max(r["total_raw_minus_stored_max"]
                                  for r in out["rows"]))
    print("max |mean raw-stored|:", max(abs(r["mean_E_from_raw"] - r["mean_E_stored"])
                                        for r in out["rows"]))


if __name__ == "__main__":
    main()
