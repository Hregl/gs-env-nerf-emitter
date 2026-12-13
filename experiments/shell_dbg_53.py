import sys, os, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, boundary_tensors, load_sets, take
from gs_env.shell_cuda import ShellCuda, load_extension
print("A", flush=True)
m = load_extension(); print("B module ok", flush=True)
light, gs, ix, fe, cfg, q2mod = build(); print("C env ok", flush=True)
B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
sc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit"); print("D index", sc.ix.k_bin, flush=True)
O, D = take(*load_sets()["obj"], 8); print("E rays", flush=True)
out, ids, valid, keep, fb = m.shell_forward(
    O.cuda().double(), D.cuda().double(), sc.cen_s, sc.sig2_s, sc.opac_s, sc.e_s,
    sc.lists, sc.counts, sc.n_az, sc.n_el, 1, 128, sc.cen_n, sc.sig2_n, sc.opac_n,
    sc.e_n, sc.bnd, 1.5, 0.6, 0.9999, 0.01, 1)
print("F launched", flush=True)
torch.cuda.synchronize(); print("G kernel done", out[0], ids[0], flush=True)
