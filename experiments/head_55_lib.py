"""§5.5 shared helpers: light construction and integral bookkeeping."""
import json
import os

import numpy as np
import torch

C0 = 0.28209479177387814
BASE = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_capacity_55"
Y = np.array([0.2126, 0.7152, 0.0722])


def load_ck(path=BASE):
    return torch.load(path, map_location="cpu", weights_only=False)


def emission(ck):
    return torch.clamp(0.5 + C0 * ck["sh"].double()[:, 0, :], min=0)


def write_light(e, name, base_ck=None, meta_extra=None, out_dir=None):
    """Write a light with the decoded emission e (4618,3) as sh_dc, changing
    only the rows that differ from the base."""
    ck = base_ck if base_ck is not None else load_ck()
    e0 = emission(ck)
    sh = ck["sh"].double().clone()
    changed = (e != e0).any(dim=1)
    sh[changed, 0, :] = (e[changed] - 0.5) / C0
    ck2 = dict(ck)
    ck2["sh"] = sh.float()
    ck2["meta"] = dict(ck["meta"])
    if meta_extra:
        ck2["meta"].update(meta_extra)
    out = out_dir or os.path.join(OUT, "lights")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"{name}.pt")
    torch.save(ck2, p)
    # reload and verify
    e3 = emission(torch.load(p, map_location="cpu", weights_only=False))
    return {"path": p, "changed_rows": changed.nonzero().flatten().tolist(),
            "writeback_max_abs": float((e3 - e).abs().max())}


def lights_from_q(q, meta=None):
    """A/B/C/L (the §5.4 lights) plus G = g*A and U = B/g from the calibration q."""
    ck = load_ck()
    e0 = emission(ck)
    m = meta or json.load(open(os.path.join(OUT, "..", "head_radial_54", "lights.json")))
    D = list(m["D"]); centre = m["centre"]; H = list(m["H"]); beta = m["beta"]
    e = {}
    e["A"] = e0.clone()
    b = e0.clone(); b[D] = e0[D] * (1 - beta); e["B"] = b
    c = b.clone(); c[centre] = e0[centre] + torch.tensor(m["rows"]["C"]["M"]) / m["rows"]["C"]["q_centre"]
    e["C"] = c
    l = b.clone(); l[H] = e0[H] * torch.tensor(m["rows"]["L"]["H_scale"])
    e["L"] = l
    EA = sum(float(q[i]) * e0[4605 + i] for i in range(13))
    EB = sum(float(q[i]) * b[4605 + i] for i in range(13))
    g = EB / EA
    # §5.6 fix: scale ONLY the 13 near rows.  Scaling the whole table also
    # rescaled the 4,591 shell rows, which silently changed the far-field
    # light (the entire basis of the §5.5 G/U near-lamp control was wrong).
    e["G"] = e0.clone()
    e["G"][4605:4618] = e0[4605:4618] * g
    e["U"] = b.clone()
    e["U"][4605:4618] = b[4605:4618] / g
    for tag in ("G", "U"):
        assert torch.equal(e[tag][:4605], e0[:4605]), \
            f"shell changed in {tag}: scaling must be near-only"
    return e, g, EA, EB


def integral(q, e):
    return sum(float(q[i]) * e[4605 + i] for i in range(13)).numpy() if torch.is_tensor(e) else None


def qvec(path):
    z = np.load(path)
    return z["q"]


def band_share(q_band, e):
    el = np.asarray(e)[4605:] if np.shape(e)[0] > 13 else np.asarray(e)
    E = np.stack([np.asarray(q_band[b]) @ el for b in range(3)])   # (band, channel)
    return (E @ Y) / (E.sum(axis=0) @ Y)


def main():
    os.makedirs(OUT, exist_ok=True)
    qz = np.load(r"D:/projPaperNew/results/head_radial_54/q_calib_gs.npz")
    q, qb = qz["q"], qz["q_band"]
    e, g, EA, EB = lights_from_q(q)
    rep = {"g": g.tolist(), "E_A": EA.tolist(), "E_B": EB.tolist(),
           "g_check": (EB / EA).tolist()}
    for k in "ABCLGU":
        r = write_light(e[k], k, meta_extra={"capacity_light": k})
        E = sum(float(q[i]) * e[k][4605 + i] for i in range(13))
        rep[k] = {"E": E.tolist(),
                  "dev_vs_A": ((E - EA).abs() / EA).tolist(),
                  "dev_vs_B": ((E - EB).abs() / EB).tolist(),
                  "Y_share": band_share(qb, e[k].numpy()).tolist(),
                  **r}
        print(k, "E", np.round(E.numpy(), 6).tolist(),
              "share", np.round(rep[k]["Y_share"], 4).tolist(), flush=True)
    # G and U must match B and A on the calibration set
    rep["G_matches_B"] = bool(all(x <= 1e-5 for x in rep["G"]["dev_vs_B"]))
    rep["U_matches_A"] = bool(all(x <= 1e-5 for x in rep["U"]["dev_vs_A"]))
    for name in ("q_check_gs", "q_check_nerf"):
        z = np.load(os.path.join(r"D:/projPaperNew/results/head_radial_54", name + ".npz"))
        qc = z["q"]
        El = {k: sum(float(qc[i]) * e[k][4605 + i] for i in range(13)).numpy()
              for k in "ABCLGU"}
        rep[name] = {"drift_G_vs_B": (np.abs(El["G"] - El["B"]) / El["B"]).tolist(),
                     "drift_U_vs_A": (np.abs(El["U"] - El["A"]) / El["A"]).tolist(),
                     "E": {k: v.tolist() for k, v in El.items()}}
    json.dump(rep, open(os.path.join(OUT, "lights55.json"), "w"), indent=1)
    print("G_matches_B", rep["G_matches_B"], "U_matches_A", rep["U_matches_A"])
    # §5.5 response set: S, the 13 probes and the validation light V
    e0, m, S, probes, V, u = response_lights()
    rl = {"probe_max_rgb": m.tolist(), "V_u": u.tolist()}
    r = write_light(S, "S", meta_extra={"capacity_light": "S"})
    rl["S"] = r
    for j in range(13):
        r = write_light(probes[j], f"P{j:02d}", meta_extra={"capacity_light": f"probe{j}"})
        rl[f"P{j:02d}"] = r
    rl["V"] = write_light(V, "V", meta_extra={"capacity_light": "validation"})
    json.dump(rl, open(os.path.join(OUT, "response_lights.json"), "w"), indent=1)
    print("probe max", m.tolist(), "S changed", len(rl["S"]["changed_rows"]))
    print("DONE")




def response_lights():
    """S (13 rows dark), the 13 probes I_j and the mixed validation light V."""
    ck = load_ck()
    e0 = emission(ck)
    near = e0[4605:].numpy()
    m = near.max(axis=0)                      # (3,) per-channel maximum
    S = e0.clone(); S[4605:] = 0.0
    probes = {}
    for j in range(13):
        e = S.clone()
        e[4605 + j] = torch.tensor(m)
        probes[j] = e
    rng = np.random.default_rng(5501)
    u = rng.uniform(0.05, 0.45, (13, 3))
    V = S.clone()
    V[4605:] = torch.tensor(u * m)
    return e0, m, S, probes, V, u


if __name__ == "__main__":
    main()
