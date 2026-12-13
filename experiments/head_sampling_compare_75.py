"""§4.75 reading 1: convergence of the two samplers to the same high-spp image."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_sampling_75"


def rel(a, b, m):
    d = np.abs(a - b)[m]
    return {"mean_rel": float(np.mean(d) / max(np.mean(np.abs(b[m])), 1e-12)),
            "p95_rel": float(np.percentile(d / np.maximum(np.abs(b[m]), 1e-9), 95))}


def main():
    m = np.load(os.path.join(OUT, "mask.npy"))
    L = {(arm, spp): np.load(os.path.join(OUT, f"{arm}_{spp}.npy"))
         for arm in ("A", "B") for spp in (64, 256, 1024)}
    rep = {}
    for arm in ("A", "B"):
        ref = L[(arm, 1024)]
        rep[arm] = {"mean_lum_1024": float(ref[m].mean())}
        for spp in (64, 256):
            rep[arm][f"vs1024_{spp}"] = rel(L[(arm, spp)], ref, m)
    rep["A_vs_B_1024"] = rel(L[("A", 1024)], L[("B", 1024)], m)
    rep["A_vs_B_256"] = rel(L[("A", 256)], L[("B", 256)], m)
    rep["A_vs_B_64"] = rel(L[("A", 64)], L[("B", 64)], m)
    for k, v in rep.items():
        print(k, v)
    json.dump(rep, open(os.path.join(OUT, "convergence_75.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
