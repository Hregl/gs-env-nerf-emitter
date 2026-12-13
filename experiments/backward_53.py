"""§5.3.5 C4 analytic backward: correctness (V4, autograd, finite differences)."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, boundary_tensors, load_sets, take
from gs_env.shell_cuda import ShellCuda, load_extension
OUT = r"D:/projPaperNew/results/shell_query_53"
def rel(a, b):
    den = max(float(b.abs().sum()), 1e-30)
    cos = float((a * b).sum() / (torch.linalg.norm(a) * torch.linalg.norm(b) + 1e-30))
    return {"rel_l1": float((a - b).abs().sum() / den), "max": float((a - b).abs().max()),
            "cos": cos, "rel_l1_abs": float((a - b).abs().sum())}
def main():
    light, gs, ix, fe, cfg, q2mod = build()
    B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
    sc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
    load_extension()
    O, D = take(*load_sets()["obj"], 4096)
    oc = O.cuda().double(); dc = D.cuda().double()
    G = torch.randn(len(oc), 3, dtype=torch.float64, device="cuda")
    L, aux = sc.forward(oc, dc, cfg)
    t0 = torch.cuda.Event(True); t1 = torch.cuda.Event(True)
    torch.cuda.synchronize(); t0.record(); sc.backward(oc, dc, G, aux, cfg); t1.record()
    torch.cuda.synchronize(); cuda_ms = t0.elapsed_time(t1)
    g4 = sc.backward(oc, dc, G, aux, cfg)
    gv4 = sc.bf.backward_hits(oc, dc, G, aux, cfg)
    # autograd through the same composition
    o = oc.clone().requires_grad_(True); d = dc.clone().requires_grad_(True)
    La = sc.bf._compose(o, d, aux["ids"], aux["valid"], aux["keep"], aux["local"], cfg)
    ga = torch.autograd.grad(La, (o, d), G)
    rep = {"n": int(len(oc)), "cuda_backward_ms": cuda_ms,
           "c4_vs_v4_do": rel(g4[0], gv4[0]), "c4_vs_v4_dd": rel(g4[1], gv4[1]),
           "c4_vs_autograd_do": rel(g4[0], ga[0]), "c4_vs_autograd_dd": rel(g4[1], ga[1])}
    # finite differences on a subset (avoid the knife-edge classes)
    idx = torch.nonzero(aux["valid"][:, 1])[:128].flatten()
    eps = 1e-5
    rng = np.random.default_rng(3)
    fd = {"eps": eps, "n": int(len(idx)), "dirs": {}}
    for name, dir_o, dir_d in (("o", True, False), ("d", False, True)):
        u = torch.tensor(rng.normal(size=(len(idx), 3)), dtype=torch.float64, device="cuda")
        u = u / torch.linalg.norm(u, dim=1, keepdim=True)
        def Lval(op_, dp_):
            oo = oc.clone(); dd = dc.clone()
            if dir_o: oo[idx] += op_ * u
            else: dd[idx] += dp_ * u
            return sc.forward(oo, dd, cfg)[0]
        Lp = Lval(eps, eps); Lm = Lval(-eps, -eps)
        fdv = ((Lp[idx] - Lm[idx]) / (2 * eps) * G[idx]).sum(1)   # dL/ds along u
        an = (g4[0][idx] if dir_o else g4[1][idx])
        anv = (an * u).sum(1)
        nz = anv.abs() > 1e-3 * max(float(anv.abs().max()), 1e-30)
        fd["dirs"][name] = {"rel_l1": float((fdv - anv).abs().sum() / max(float(anv.abs().sum()), 1e-30)),
                            "max_abs": float((fdv - anv).abs().max()),
                            "n_nonzero": int(nz.sum()),
                            "rel_on_nonzero": float((fdv[nz] - anv[nz]).abs().sum() /
                                                    max(float(anv[nz].abs().sum()), 1e-30))}
    rep["finite_difference"] = fd
    json.dump(rep, open(os.path.join(OUT, "backward.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1)); print("DONE")
if __name__ == "__main__":
    main()
