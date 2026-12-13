"""§5.2.4 stress audit: fallback rays, boundary/tangent/degenerate cases."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, stress_rays, take
from head_comp50_audit import Deployed
from gs_env.nearfield_50 import load_light
OUT = r"D:/projPaperNew/results/fast_query_52"
def main():
    light, gs, ix, fe, cfg, q2mod = build()
    dep = Deployed(load_light(r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"))
    O, D = stress_rays(200000, seed=3)
    oc, dc = take(O, D, 200000)
    # fallback flags from the shell index
    _, _, _, fb = fe.index_shell.select(oc.double(), dc.double(), cfg.candidate_k)
    q1, parts = dep.q1(oc, dc, K=2, return_parts=True)
    id1 = torch.cat([p["first"] for p in parts]); id2 = torch.cat([p["second"] for p in parts])
    q2 = q2mod.bounded(gs, oc, dc, ix, cfg).detach()
    rep = {"n": int(len(oc)), "fallback_frac": float(fb.double().mean())}
    def sc(L, ref, ida=None, idb=None):
        d = (L - ref)
        out = {"rel_l1": float(d.abs().sum() / max(ref.abs().sum(), 1e-12)),
               "max": float(d.abs().max()), "mae": float(d.abs().mean())}
        if ida is not None:
            out["id1"] = float((ida == id1).double().mean())
            out["id2"] = float((idb == id2).double().mean())
        return out
    rep["q2_vs_q1"] = sc(q2, q1.float())
    for mode in ("v1", "v2", "v3"):
        L, aux = fe.forward(oc, dc, cfg, mode=mode)
        rep[f"{mode}_vs_q1"] = sc(L.float(), q1.float(), aux["ids"][:, 0], aux["ids"][:, 1])
    # the same restricted to fallback rays
    fbm = fb.bool()
    if fbm.any():
        rep["fallback_only"] = {
            "n": int(fbm.sum()),
            "q2_vs_q1_rel": float((q2[fbm] - q1.float()[fbm]).abs().sum() / max(q1.float()[fbm].abs().sum(), 1e-12)),
            "v3_vs_q1_rel": None}
        L3, aux3 = fe.forward(oc[fbm.nonzero().flatten()], dc[fbm.nonzero().flatten()], cfg, mode="v3")
        rep["fallback_only"]["v3_vs_q1_rel"] = float((L3.float() - q1.float()[fbm]).abs().sum()
                                                      / max(q1.float()[fbm].abs().sum(), 1e-12))
        rep["fallback_only"]["v3_id1"] = float((aux3["ids"][:, 0] == id1[fbm]).double().mean())
    json.dump(rep, open(os.path.join(OUT, "stress_audit.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1)); print("DONE")
if __name__ == "__main__":
    main()
