"""§5.3.1-5.3.2 ShellExitIndex: statistics and conservativeness on real rays."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, r"D:/projPaperNew"); sys.path.insert(0, r"D:/projPaperNew/experiments"); sys.path.insert(0, r"D:/projPaperNew/tools")
from gs_env.shell_index import ShellExitIndex
from gs_env.angular import AngularIndex
from gs_env.gaussians import GaussianEnv
from gs_env.support import SupportSurface
from bench_52 import boundary_tensors  # noqa
from gs_env.nearfield_50 import load_light
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/shell_query_53"

def main():
    light = load_light(LIGHT)
    gs = GaussianEnv(*(torch.as_tensor(light[k], device="cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh"))).to(dtype=torch.float64)
    r = gs.centers.norm(dim=1); shell = r >= 1.0
    sig = gs.scales.max(dim=1).values * 3
    rep = {"structure": {
        "n_shell": int(shell.sum()), "n_near": int((~shell).sum()),
        "shell_radius_min": float(r[shell].min()), "shell_radius_max": float(r[shell].max()),
        "shell_radius_mean": float(r[shell].mean()), "shell_radius_std": float(r[shell].std()),
        "sigma_min": float(gs.scales.min()), "sigma_max": float(gs.scales.max()),
        "support_min": float(sig.min()), "support_max": float(sig.max())}}
    # ray origin statistics
    zc = np.load(r"D:/projPaperNew/results/head_support_51/rays_cam_gs.npz")
    zo = np.load(r"D:/projPaperNew/results/head_support_51/rays_obj_gs.npz")
    Oo = np.stack([zo["ox"], zo["oy"], zo["oz"]], 1)
    rep["rays"] = {"cam_origin_norm": [float(np.linalg.norm(np.stack([zc["ox"], zc["oy"], zc["oz"]], 1), axis=1).min()),
                                       float(np.linalg.norm(np.stack([zc["ox"], zc["oy"], zc["oz"]], 1), axis=1).max())],
                   "obj_origin_norm_max": float(np.linalg.norm(Oo, axis=1).max())}
    idx = {}
    for n_az, n_el in ((64, 32), (128, 64), (256, 128)):
        t0 = time.time()
        ix = ShellExitIndex(gs, 1.5, 0.6, n_az, n_el)
        idx[(n_az, n_el)] = ix
        cnt = ix.counts.double()
        rep.setdefault("index", {})[f"{n_az}x{n_el}"] = {
            "build_s": time.time() - t0, "k_bin": ix.k_bin,
            "count_mean": float(cnt.mean()), "count_max": int(cnt.max()),
            "count_min": int(cnt.min()),
            "n_entries": int(ix.counts.sum()), "bytes": int(ix.lists.numel() * 4)}
    # conservativeness on continuous rays
    sets = {"cam": (torch.tensor(np.stack([zc["ox"], zc["oy"], zc["oz"]], 1)),
                    torch.tensor(np.stack([zc["dx"], zc["dy"], zc["dz"]], 1))),
            "obj": (torch.tensor(Oo), torch.tensor(np.stack([zo["dx"], zo["dy"], zo["dz"]], 1)))}
    sup = SupportSurface("sigma3", dtype=torch.float64)
    for name, (O, D) in sets.items():
        sel = np.random.default_rng(0).choice(len(O), min(200000, len(O)), replace=False)
        O = O[sel].cuda().double(); D = D[sel].cuda().double()
        # all real support hits (brute force over the shell, chunked)
        m = len(O); hit_mask = torch.zeros((m, 0))
        all_hits = []
        for st in range(0, m, 512):
            en = min(st + 512, m)
            oo, dd = O[st:en], D[st:en]
            v = oo[:, None, :] - gs.centers[None]
            a = (dd * dd).sum(-1)[:, None]
            b = (v * dd[:, None, :]).sum(-1)
            c = (v * v).sum(-1) - (sig ** 2)[None]
            disc = b * b - a * c
            valid = (disc > 0) & (a > 0) & (c > 0)
            t_near = (-b - torch.sqrt(torch.clamp(disc, min=0))) / torch.clamp(a, min=1e-30)
            valid = valid & (t_near > 0)          # the operator's hit rule
            all_hits.append(valid & shell[None])
        hits = torch.cat(all_hits, 0)
        for key, ix in idx.items():
            ids, cnt, fb = ix.select(O, D, return_fallback=True)
            # map local -> global
            gmap = ix.shell_global[ids.clamp_min(0)]
            cov = torch.zeros_like(hits)
            allids = torch.arange(len(gs.centers), device='cuda')
            for col in range(ids.shape[1]):
                msk = ids[:, col] >= 0
                cov |= msk[:, None] & (gmap[:, col:col + 1] == allids[None])
            missed = hits & ~cov
            # restrict to non-fallback rays
            nn = ~fb
            rec = {"n_rays": int(m), "fallback": int(fb.sum()),
                   "mean_cand": float(cnt.double()[nn].mean()),
                   "max_cand": int(cnt[nn].max()),
                   "hit_total": int(hits[nn].sum()),
                   "missed_hits": int(missed[nn].sum()),
                   "rays_with_miss": float((missed[nn].any(1)).double().mean())}
            rep.setdefault("coverage", {}).setdefault(name, {})[f"{key[0]}x{key[1]}"] = rec
            print(name, key, rec, flush=True)
    json.dump(rep, open(f"{OUT}/shell_index.json", "w"), indent=1)
    print("DONE")

if __name__ == "__main__":
    main()
