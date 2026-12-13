import sys, os, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, boundary_tensors, load_sets, take
from gs_env.shell_cuda import ShellCuda, load_extension
light, gs, ix, fe, cfg, q2mod = build()
B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
sc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
m = load_extension()
O, D = take(*load_sets()["obj"], 8)
oc, dc = O.cuda().double(), D.cuda().double()
def run(tag, lists, counts, dbg=0):
    out = m.shell_forward(oc, dc, sc.cen_s, sc.sig2_s, sc.opac_s, sc.e_s, lists, counts,
                          sc.n_az, sc.n_el, 1, 128, sc.cen_n, sc.sig2_n, sc.opac_n, sc.e_n,
                          sc.bnd, 1.5, 0.6, 0.9999, 0.01, dbg)
    torch.cuda.synchronize()
    print(tag, "ok", float(out[0].mean()), flush=True)
zero_counts = torch.zeros_like(sc.counts)
e_n = sc.cen_n[:0].contiguous(); e_s2 = sc.sig2_n[:0].contiguous()
e_op = sc.opac_n[:0].contiguous(); e_e = sc.e_n[:0].contiguous()
def run2(tag, lists, counts, cn, s2n, opn, en):
    if tag == "empty":
        oc2 = oc[:0].contiguous(); dc2 = dc[:0].contiguous()
        out = m.shell_forward(oc2, dc2, sc.cen_s, sc.sig2_s, sc.opac_s, sc.e_s, lists, counts,
                              sc.n_az, sc.n_el, 1, 128, cn, s2n, opn, en,
                              sc.bnd, 1.5, 0.6, 0.9999, 0.01, 0)
        torch.cuda.synchronize(); print("empty ok", out[0].shape, flush=True); return
    out = m.shell_forward(oc, dc, sc.cen_s, sc.sig2_s, sc.opac_s, sc.e_s, lists, counts,
                          sc.n_az, sc.n_el, 1, 128, cn, s2n, opn, en,
                          sc.bnd, 1.5, 0.6, 0.9999, 0.01, 0)
    torch.cuda.synchronize()
    print(tag, "ok", float(out[0].mean()), flush=True)
print("start", flush=True)
run2("empty", sc.lists, zero_counts, e_n, e_s2, e_op, e_e)
run2("nothing", sc.lists, zero_counts, e_n, e_s2, e_op, e_e)
run2("near-only", sc.lists, zero_counts, sc.cen_n, sc.sig2_n, sc.opac_n, sc.e_n)
run2("shell-only", sc.lists, sc.counts, e_n, e_s2, e_op, e_e)
run2("both", sc.lists, sc.counts, sc.cen_n, sc.sig2_n, sc.opac_n, sc.e_n)
print("DONE", flush=True)
