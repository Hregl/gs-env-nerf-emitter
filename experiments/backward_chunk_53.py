"""§5.3.5 sparse-backward chunk sweep on a full 8.65 M-ray wavefront."""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, boundary_tensors, load_sets
from gs_env.shell_cuda import ShellCuda
OUT = r"D:/projPaperNew/results/shell_query_53"
NR = 8652800
def main():
    light, gs, ix, fe, cfg, q2mod = build()
    B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
    sc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
    O, D = load_sets()["obj"]
    idx = torch.randint(0, len(O), (NR,))
    oc = O[idx].cuda().double(); dc = D[idx].cuda().double()
    rep = {"n_rays": NR}
    t0 = time.perf_counter(); L, aux = sc.forward(oc, dc, cfg); torch.cuda.synchronize()
    rep["forward_s"] = time.perf_counter() - t0
    G = torch.randn(NR, 3, dtype=torch.float64, device="cuda")
    rep["tables"] = {}
    for ch in (8192, 32768, 65536, 131072, 262144):
        def run():
            for st in range(0, NR, ch):
                en = min(st + ch, NR)
                a = {k: aux[k][st:en] for k in ("ids", "valid", "keep", "local")}
                sc.bf.backward_hits(oc[st:en], dc[st:en], G[st:en], a, cfg)
        if ch == 8192:
            run()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        run(); torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rep["tables"][str(ch)] = {"s": dt, "us_per_ray": dt * 1e6 / NR,
                                  "chunks": (NR + ch - 1) // ch}
        print(ch, round(dt, 2), "s", round(dt * 1e6 / NR, 4), "us/ray", flush=True)
    torch.cuda.empty_cache()
    json.dump(rep, open(os.path.join(OUT, "backward_chunk.json"), "w"), indent=1)
    print("DONE")
if __name__ == "__main__":
    main()
