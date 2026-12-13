"""§5.0.2 H3: does the ellipse-boundary rule change radiance beyond the rim?

Equal-area rings of rays on the lamp plane, inside (m in [0.9, 1.0]) and
outside (m in [1.0, 1.1]) the locked ellipse, composited with and without the
§4.49 rule.  Outside rays keep the local Gaussians' attenuation but lose their
emission; the difference quantifies H3.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew")
from gs_env.nearfield_50 import W_LUM, composite, load_light

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"


def ring_rays(light, m0, m1, n, seed=0):
    ell = light["ellipse"]
    rng = np.random.default_rng(seed)
    u1 = rng.random(n); u2 = rng.random(n)
    m = np.sqrt(m0 * m0 + u1 * (m1 * m1 - m0 * m0))
    th = 2 * np.pi * u2
    X = ell["a"] * m * np.cos(th)
    Y = ell["b"] * m * np.sin(th)
    P = ell["cen"][None] + X[:, None] * ell["f1"][None] + Y[:, None] * ell["f2"][None]
    o = np.zeros_like(P)
    d = P / np.linalg.norm(P, axis=1, keepdims=True)
    return o, d


def main():
    light = load_light(LIGHT)
    rep = {}
    for name, (m0, m1) in {"inside": (0.0, 1.0), "rim_in": (0.9, 1.0),
                           "rim_out": (1.0, 1.1), "far_out": (1.1, 1.5)}.items():
        o, d = ring_rays(light, m0, m1, 20000)
        row = {}
        for K in (2, 13):
            Lb = composite(o, d, light, K=K, near_only=True, boundary=True)
            Ln = composite(o, d, light, K=K, near_only=True, boundary=False)
            lb, ln = Lb @ W_LUM, Ln @ W_LUM
            row[str(K)] = {
                "mean_boundary": float(lb.mean()),
                "mean_no_boundary": float(ln.mean()),
                "zero_boundary": float((lb <= 0).mean()),
                "zero_no_boundary": float((ln <= 0).mean()),
                "energy_kept_frac": float(lb.sum() / max(ln.sum(), 1e-12)),
                "rays_changed": float((np.abs(lb - ln) > 1e-9).mean()),
            }
        rep[name] = row
        print(name, json.dumps(row), flush=True)
    json.dump(rep, open(os.path.join(OUT, "boundary.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
