"""§5.3.0A stage timing for the shell kernel and V3 (no double counting)."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, boundary_tensors, load_sets, take
from gs_env.shell_cuda import ShellCuda, load_extension
OUT = r"D:/projPaperNew/results/shell_query_53"
def ev(): return torch.cuda.Event(True)
def timed(fn, warm=5, iters=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(iters):
        e0,e1=ev(),ev(); torch.cuda.synchronize(); e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    a=np.array(ts); return {"median": float(np.median(a)), "p10": float(np.percentile(a,10)), "p90": float(np.percentile(a,90))}
def main():
    light, gs, ix, fe, cfg, q2mod = build()
    B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
    sc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
    mod = load_extension()
    O, D = take(*load_sets()["obj"], 65536)
    oc, dc = O.cuda().double(), D.cuda().double()
    rep = {"n": int(len(oc))}
    rep["v3_complete"] = timed(lambda: fe.forward(O, D, cfg, mode="v3"))
    rep["shell_complete"] = timed(lambda: sc.forward(O, D, cfg))
    def kernel_only():
        return mod.shell_forward(oc, dc, sc.cen_s, sc.sig2_s, sc.opac_s, sc.e_s,
                                 sc.lists, sc.counts, sc.n_az, sc.n_el, 1, 128,
                                 sc.cen_n, sc.sig2_n, sc.opac_n, sc.e_n, sc.gmap, sc.bnd,
                                 1.5, 0.6, 0.9999, 0.01, 0)
    rep["kernel_only"] = timed(kernel_only)
    out, ids, valid, keep, fb = kernel_only()
    def decode_only():
        return sc._decode(ids.long())
    rep["decode"] = timed(decode_only)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    sc.forward(O, D, cfg); torch.cuda.synchronize()
    rep["peak_MB_shell"] = (torch.cuda.max_memory_allocated() - before) / 1e6
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    fe.forward(O, D, cfg, mode="v3"); torch.cuda.synchronize()
    rep["peak_MB_v3"] = (torch.cuda.max_memory_allocated() - before) / 1e6
    rep["index_bytes"] = int(sc.lists.numel() * 4 + sc.counts.numel() * 4)
    rep["index_k_bin"] = int(sc.ix.k_bin)
    json.dump(rep, open(os.path.join(OUT, "stage.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1)); print("DONE")
if __name__ == "__main__":
    main()
