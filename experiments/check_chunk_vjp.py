"""§2.67: fixed-upstream VJP check for the query chunk size.

Same 400 real training rays, same upstream pixel gradient, same forward
numbers; only the query's inner chunk changes.  Computes dL/do, dL/dd and
dL/dSH(light) for chunk 128 twice (rerun baseline) and chunk 512, and reports
the differences.  This isolates the query's own backward from the renderer's
Russian-roulette path changes that dominate the full-step comparison.

Writes results/chunk_vjp_check.json.
"""
import json
import os
import sys

import torch

sys.path.insert(0, r"D:/projPaperNew")
ROOT = r"D:/projPaperNew/results"
DEV = "cuda"


def main():
    from gs_env import GaussianEnv, QueryConfig, query
    d = torch.load(os.path.join(ROOT, "head_env_final_near.pt"),
                   map_location="cpu", weights_only=False)
    sh = d["sh"].double().to(DEV).requires_grad_(True)
    env = GaussianEnv(d["centers"].double().to(DEV), d["scales"].double().to(DEV),
                      d["quats"].double().to(DEV), d["opacities"].double().to(DEV), sh)
    rays = torch.load(os.path.join(ROOT, "real_rays_diag.pt"), map_location="cpu")
    o0 = rays["o"][:400].double().to(DEV)
    d0 = rays["d"][:400].double().to(DEV)
    g = torch.Generator(device="cpu").manual_seed(0)
    grad_out = torch.randn(400, 3, generator=g).double().to(DEV)
    grad_out = grad_out / grad_out.norm() * 10.0

    def vjp(chunk):
        o = o0.clone().detach().requires_grad_(True)
        dd = d0.clone().detach().requires_grad_(True)
        cfg = QueryConfig(max_depth=16, support="sigma3", chunk_size=chunk)
        L = query(env, o, dd, cfg=cfg)
        go, gd, gs = torch.autograd.grad(L, (o, dd, sh), grad_out,
                                         allow_unused=True)
        return {"L": L.detach(), "go": go.detach(), "gd": gd.detach(),
                "gsh": None if gs is None else gs.detach()}

    runs = {"128a": vjp(128), "128b": vjp(128), "512": vjp(512)}
    out = {"upstream": "fixed N(0,1) scaled to norm 10", "rays": 400}
    for k, v in runs.items():
        if v["gsh"] is None:
            print(k, "no SH gradient"); continue
        print(k, "|go| %.3e |gd| %.3e |gsh| %.3e" %
              (v["go"].norm(), v["gd"].norm(), v["gsh"].norm()))
    for a, b in (("128a", "128b"), ("128a", "512")):
        A, B = runs[a], runs[b]
        row = {}
        for key in ("go", "gd", "gsh"):
            x, y = A[key], B[key]
            dd = (x - y).norm()
            row[key] = {"rel_l2": float(dd / max(x.norm(), 1e-30)),
                        "max_abs": float((x - y).abs().max()),
                        "corr": float(torch.corrcoef(torch.stack([x.flatten(), y.flatten()]))[0, 1])}
        out[f"{a}_vs_{b}"] = row
        print(f"{a} vs {b}: " + ", ".join(
            f"{k} relL2 {v['rel_l2']:.3e} corr {v['corr']:.6f}"
            for k, v in row.items()))
    out["L_maxdiff_128_vs_512"] = float((runs["128a"]["L"] - runs["512"]["L"]).abs().max())
    out["L_maxdiff_128a_vs_128b"] = float((runs["128a"]["L"] - runs["128b"]["L"]).abs().max())
    json.dump(out, open(os.path.join(ROOT, "chunk_vjp_check.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
