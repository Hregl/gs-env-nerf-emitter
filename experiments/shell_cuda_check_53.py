"""§5.3.3 build + correctness of the fused shell kernel against V3."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, boundary_tensors, load_sets, take
from gs_env.shell_cuda import ShellCuda, load_extension

OUT = r"D:/projPaperNew/results/shell_query_53"


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {}
    t0 = time.time()
    load_extension()
    rep["cold_build_s"] = time.time() - t0
    light, gs, ix, fe, cfg, q2mod = build()
    B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
    t0 = time.time()
    sc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
    rep["index_build_s"] = time.time() - t0
    rep["k_bin"] = int(sc.ix.k_bin)
    sets = load_sets()
    rep["sets"] = {}
    for name in ("cam", "obj", "stress"):
        O, D = sets[name]
        n = min(65536, len(O))
        O, D = take(O, D, n)
        L3, aux3 = fe.forward(O, D, cfg, mode="v3")
        Lc, auxc = sc.forward(O, D, cfg)
        d = (Lc - L3).abs()
        rep["sets"][name] = {
            "n": int(n), "max_abs": float(d.max()),
            "rel_l1": float(d.sum() / L3.abs().sum()),
            "id0_agree": float((auxc["ids"][:, 0] == aux3["ids"][:, 0]).double().mean()),
            "id1_agree": float((auxc["ids"][:, 1] == aux3["ids"][:, 1]).double().mean()),
            "fallback_rays": int(auxc["fb"].sum())}
        print(name, rep["sets"][name], flush=True)
    json.dump(rep, open(os.path.join(OUT, "cuda_shell.json"), "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
