"""§5.2.6 build + verify + time the fused CUDA forward against V3."""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from bench_52 import build, load_sets, take
OUT = r"D:/projPaperNew/results/fast_query_52"
def main():
    light, gs, ix, fe, cfg, q2mod = build()
    O, D = load_sets()['obj']; oc, dc = take(O, D, 65536)
    o64, d64 = oc.double(), dc.double()
    rep = {'n': int(len(o64))}
    # union candidate list (shell top-k + near), matching the V3 set
    gidx, mask, fb = fe._candidates_split(o64, d64, cfg.candidate_k)
    near = fe.near_ids[None].expand(len(o64), -1)
    idx = torch.cat([gidx, near], 1)
    msk = torch.cat([mask, torch.ones_like(near, dtype=torch.bool)], 1)
    keep, pos, r = fe._boundary(o64, d64)
    L3, aux3 = fe.forward(oc, dc, cfg, mode='v3')
    try:
        from torch.utils.cpp_extension import load
        HERE = r"D:/projPaperNew/gs_env/csrc"
        mod = load(name='fast_query_cuda', sources=[os.path.join(HERE, 'fast_query_kernel.cu')],
                   extra_cuda_cflags=['-O3'], verbose=False)
        rep['build'] = 'ok'
    except Exception as e:
        rep['build'] = 'failed'
        rep['build_error'] = repr(e)[:2000]
        json.dump(rep, open(os.path.join(OUT, 'cuda.json'), 'w'), indent=1)
        print(json.dumps(rep, indent=1)); print('DONE'); return
    local_b = fe.local.to(torch.uint8).contiguous()
    out, ids, valid = mod.fast_forward(o64.contiguous(), d64.contiguous(),
                                       fe.centers.contiguous(), fe.sigma2.contiguous(),
                                       fe.support2.contiguous(), fe.opac.contiguous(),
                                       fe.e.contiguous(), local_b, keep.to(torch.uint8).contiguous(),
                                       idx.contiguous(), msk.to(torch.uint8).contiguous(),
                                       float(cfg.alpha_clamp), float(cfg.transmittance_cutoff))
    d = (out - L3).abs()
    rep['max_abs'] = float(d.max()); rep['rel_l1'] = float(d.sum() / max(L3.abs().sum(), 1e-12))
    rep['id0_agree'] = float((ids[:, 0] == aux3['ids'][:, 0]).double().mean())
    rep['id1_agree'] = float((ids[:, 1] == aux3['ids'][:, 1]).double().mean())
    def ev(): return torch.cuda.Event(True)
    def timed(fn, warm=3, iters=7):
        for _ in range(warm): fn()
        torch.cuda.synchronize(); ts=[]
        for _ in range(iters):
            e0,e1=ev(),ev(); torch.cuda.synchronize(); e0.record(); fn(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return float(np.median(ts))
    rep['cuda_ms'] = timed(lambda: mod.fast_forward(o64.contiguous(), d64.contiguous(),
        fe.centers.contiguous(), fe.sigma2.contiguous(), fe.support2.contiguous(),
        fe.opac.contiguous(), fe.e.contiguous(), local_b, keep.to(torch.uint8).contiguous(),
        idx.contiguous(), msk.to(torch.uint8).contiguous(), float(cfg.alpha_clamp),
        float(cfg.transmittance_cutoff))) + 0.0
    rep['v3_ms'] = timed(lambda: fe.forward(oc, dc, cfg, mode='v3'))
    # kernel body only, inputs already contiguous
    oc64 = o64.contiguous(); dc64 = d64.contiguous(); cen = fe.centers.contiguous()
    s2 = fe.sigma2.contiguous(); sup = fe.support2.contiguous(); op = fe.opac.contiguous()
    ee = fe.e.contiguous(); kb = keep.to(torch.uint8).contiguous(); ib = idx.contiguous(); mb = msk.to(torch.uint8).contiguous()
    rep['cuda_body_ms'] = timed(lambda: mod.fast_forward(oc64, dc64, cen, s2, sup, op, ee, local_b, kb, ib, mb,
                                                         float(cfg.alpha_clamp), float(cfg.transmittance_cutoff)))
    rep['speedup_vs_v3'] = rep['v3_ms'] / max(rep['cuda_body_ms'], 1e-9)
    json.dump(rep, open(os.path.join(OUT, 'cuda.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1)); print('DONE')
if __name__ == '__main__':
    main()
