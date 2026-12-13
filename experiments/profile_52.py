"""§5.2 stage decomposition: Q2 entry vs FastQuery V3/V4 (CUDA events)."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, load_sets, take
OUT = r"D:/projPaperNew/results/fast_query_52"
def ev(): return torch.cuda.Event(True)
def timeit(fn, warm=3, iters=7):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(iters):
        e0,e1=ev(),ev(); torch.cuda.synchronize(); e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(np.median(ts))
def main():
    light, gs, ix, fe, cfg, q2mod = build()
    sets = load_sets(); O, D = sets['obj']; oc, dc = take(O, D, 65536)
    rep = {'n': 65536}
    # Q2 stages
    o64, d64 = oc.double(), dc.double()
    rep['q2_select_ms'] = timeit(lambda: ix.select(o64, d64, cfg.candidate_k))
    rep['q2_total_ms'] = timeit(lambda: q2mod.bounded(gs, oc, dc, ix, cfg))
    rep['q2_composite_ms'] = rep['q2_total_ms'] - rep['q2_select_ms']
    # V3 stages
    rep['v3_select_ms'] = timeit(lambda: fe.index_shell.select(o64, d64, cfg.candidate_k))
    gidx, mask, count, fb = fe.index_shell.select(o64, d64, cfg.candidate_k)
    gmap = fe.shell_ids[gidx.clamp_min(0)]
    rep['v3_hit_far_ms'] = timeit(lambda: fe._hit(o64, d64, fe.centers[gmap], fe.sigma2[gmap], fe.support2[gmap]))
    near = fe.near_ids[None].expand(len(o64), -1)
    def near_hit(): return fe._hit(o64, d64, fe.centers[near], fe.sigma2[near], fe.support2[near])
    rep['v3_hit_near_ms'] = timeit(near_hit)
    t_f, v_f = fe._hit(o64, d64, fe.centers[gmap], fe.sigma2[gmap], fe.support2[gmap]); v_f = v_f & mask
    t_n, v_n = near_hit()
    rep['v3_merge_ms'] = timeit(lambda: fe._top2_merge(t_f, gmap, v_f, t_n, v_n, near))
    gsel, vsel = fe._top2_merge(t_f, gmap, v_f, t_n, v_n, near)
    keep, pos, r = fe._boundary(o64, d64)
    rep['v3_compose_ms'] = timeit(lambda: fe._compose(o64, d64, gsel, vsel, keep, fe.local[gsel], cfg))
    rep['v3_total_ms'] = timeit(lambda: fe.forward(oc, dc, cfg, mode='v3'))
    # V4 backward stages
    G = torch.randn(len(oc), 3, dtype=torch.float64, device='cuda')
    L, aux = fe.forward(oc, dc, cfg, mode='v3')
    rep['v4_bwd_ms'] = timeit(lambda: fe.backward_hits(oc, dc, G, aux, cfg))
    def full_fwd_bwd():
        o = oc.clone().requires_grad_(True); d = dc.clone().requires_grad_(True)
        L = fe.forward(o, d, cfg, mode='v3')[0]
        torch.autograd.grad(L, (o, d), G)
    rep['v3_fwd_bwd_ms'] = timeit(full_fwd_bwd, iters=5)
    # Q2 fwd+bwd
    def q2_fb():
        o = oc.clone().requires_grad_(True); d = dc.clone().requires_grad_(True)
        L = q2mod.bounded(gs, o, d, ix, cfg)
        torch.autograd.grad(L, (o, d), G)
    rep['q2_fwd_bwd_ms'] = timeit(q2_fb, iters=5)
    json.dump(rep, open(os.path.join(OUT, 'profile.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1)); print('DONE')
if __name__ == '__main__': main()
