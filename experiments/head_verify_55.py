"""§5.5 integral verification for A/G/U/B/T/F/P on the three q sets."""
import json, os, sys
import numpy as np, torch
C0 = 0.28209479177387814
OUT = r"D:/projPaperNew/results/head_capacity_55"
R54 = r"D:/projPaperNew/results/head_radial_54"
def main():
    qz = np.load(os.path.join(R54, "q_calib_gs.npz")); q = qz["q"]
    qs = {"calib": q}
    for n in ("q_check_gs", "q_check_nerf"):
        qs[n] = np.load(os.path.join(R54, n + ".npz"))["q"]
    tags = "AGUBTFP"
    e = {}
    for t in tags:
        ck = torch.load(os.path.join(OUT, "lights", f"{t}.pt"), map_location="cpu",
                        weights_only=False)
        e[t] = torch.clamp(0.5 + C0 * ck["sh"].double()[:, 0, :], min=0)[4605:].numpy()
    rep = {"q_sets": {}, "lamps": {t: e[t].tolist() for t in tags}}
    for name, qq in qs.items():
        E = {t: (qq @ e[t]) for t in tags}
        rep["q_sets"][name] = {
            t: {"E": E[t].tolist(),
                "ratio_vs_A": (E[t] / E["A"]).tolist() if name == "calib" else None}
            for t in tags}
    E = rep["q_sets"]["calib"]
    # G vs B and U vs A on the calibration set (1e-5)
    rep["calib_checks"] = {
        "G_vs_B": float(np.abs(np.array(E["G"]["E"]) - np.array(E["B"]["E"])).max()
                        / np.abs(np.array(E["B"]["E"])).max()),
        "U_vs_A": float(np.abs(np.array(E["U"]["E"]) - np.array(E["A"]["E"])).max()
                        / np.abs(np.array(E["A"]["E"])).max()),
        "P_vs_F": float(np.abs(np.array(E["P"]["E"]) - np.array(E["F"]["E"])).max()
                        / np.abs(np.array(E["F"]["E"])).max())}
    # check-set drifts vs the defining light, per host
    for name, ref_map in (("q_check_gs", {"G": "B", "U": "A", "P": "F"}),
                          ("q_check_nerf", {"G": "B", "U": "A", "P": "F"})):
        Ec = rep["q_sets"][name]
        rep.setdefault("check_drift", {})[name] = {
            f"{t}_vs_{r}": (np.abs(np.array(Ec[t]["E"]) - np.array(Ec[r]["E"]))
                            / np.abs(np.array(Ec[r]["E"]))).tolist()
            for t, r in ref_map.items()}
    json.dump(rep, open(os.path.join(OUT, "verify55.json"), "w"), indent=1)
    print("calib E ratios:", {t: np.round(np.array(rep["q_sets"]["calib"][t]["E"]) /
                                         np.array(rep["q_sets"]["calib"]["A"]["E"]), 4).tolist()
                              for t in tags})
    print("calib checks", {k: f"{v:.2e}" for k, v in rep["calib_checks"].items()})
    for n in ("q_check_gs", "q_check_nerf"):
        print(n, {k: np.round(v, 4).tolist() for k, v in rep["check_drift"][n].items()})
    print("DONE")
if __name__ == "__main__":
    main()
