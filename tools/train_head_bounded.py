"""§4.49 launcher: Head GS full-budget inverse rendering with the bounded query.

Applies the validated ellipse-boundary patch to gs_env.query before the
training pipeline is built, then runs the nerfstudio trainer with the same
protocol as the complete Head NeRF run (2320 iterations: 2000 pretrain + 320
Mitsuba updates), using the 180-frame final light.
"""
import importlib, os, sys
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ["GS_MAX_DEPTH"] = "2"
os.environ["GS_CANDIDATE_K"] = "64"
os.environ["GS_QUERY_CHUNK"] = "8192"
os.environ["GS_OP_FORWARD_CHUNK"] = "65536"
os.environ["GS_OP_BACKWARD_CHUNK"] = "8192"
import json
import numpy as np
import torch
C0 = 0.28209479177387814
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
m = ck["meta"]
cen = np.array(m["boundary_center"]); u = np.array(m["boundary_u"])
a_, b_, phi = float(m["a"]), float(m["b"]), float(m["phi"])
tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
B = {"cen": cen.tolist(), "u": u.tolist(),
     "f1": (np.cos(phi) * e1 + np.sin(phi) * e2).tolist(),
     "f2": (-np.sin(phi) * e1 + np.cos(phi) * e2).tolist(), "a": a_, "b": b_}
gq = importlib.import_module("gs_env.query")
from gs_env.gaussians import quat_to_matrix
from gs_env.support import SupportSurface


def bounded(gs, o, d, index, cfg):
    if index is None:
        return gq.__orig_query_indexed__(gs, o, d, index, cfg)
    dev = gs.centers.device
    o = o.to(dev).double(); d = d.to(dev).double()
    centers = gs.centers.double().to(dev); scales = gs.scales.double().to(dev)
    quats = gs.quats.double().to(dev); opac = gs.opacities.double().to(dev)
    e = torch.clamp(0.5 + C0 * gs.sh.double().to(dev), min=0)[:, 0, :]
    rotm = quat_to_matrix(quats)
    rad = centers.norm(dim=1); local = rad < 1.0
    cen_t = torch.tensor(B["cen"], dtype=torch.float64, device=dev)
    u_t = torch.tensor(B["u"], dtype=torch.float64, device=dev)
    f1t = torch.tensor(B["f1"], dtype=torch.float64, device=dev)
    f2t = torch.tensor(B["f2"], dtype=torch.float64, device=dev)
    out = torch.zeros((len(o), 3), dtype=torch.float64, device=dev)
    for st in range(0, len(o), 32768):
        en = min(st + 32768, len(o))
        oo, dd = o[st:en], d[st:en]
        idxs, mask, count, fb = index.select(oo, dd, cfg.candidate_k)
        mm, k = idxs.shape
        cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
        o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
        sup = SupportSurface("sigma3", dtype=oo.dtype)
        th, valid = sup.hit(o_l, d_l); valid = valid & mask
        th = torch.where(valid, th, torch.full_like(th, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1); tp = -b / torch.clamp(a, min=1e-30)
        pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
        al = torch.clamp(og * dens, max=cfg.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
        steps = max(1, min(cfg.max_depth, k)); order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
        nv = valid.sum(1); beta = torch.ones(mm, dtype=oo.dtype, device=dev); alive = nv > 0
        du = dd @ u_t; t = ((cen_t - oo) @ u_t) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
        x = oo + t[:, None] * dd; dx = x - cen_t; X = dx @ f1t; Yc = dx @ f2t
        outside = (du > 1e-6) & (t > 0) & (((X / a_) ** 2 + (Yc / b_) ** 2) > 1.0)
        acc = torch.zeros((en - st, 3), dtype=torch.float64, device=dev)
        for kk in range(steps):
            ok = order[:, kk]; sa = alive & (kk < nv); ak = al.gather(1, ok[:, None]).squeeze(1)
            w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
            gj = idxs.gather(1, ok[:, None]).squeeze(1)
            loc = local[torch.where(gj >= 0, gj, torch.zeros_like(gj))]
            w = torch.where(loc & outside, torch.zeros_like(w), w)
            gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
            acc += torch.where((gj >= 0)[:, None], w[:, None] * e[gcl], torch.zeros_like(e[gcl]))
            beta = torch.where(sa, beta * (1 - ak), beta); alive = sa & (beta > cfg.transmittance_cutoff)
        out[st:en] = acc
    return out.float()


gq.__orig_query_indexed__ = gq.query_indexed
gq.query_indexed = bounded

if __name__ == "__main__":
    sys.argv = ["nerfstudio/scripts/train.py", "sdf-nerfacto",
                "--experiment-name", "head_staircase_v2_gs_bounded",
                "--output-dir", "outputs/synthetic", "--timestamp", "v1",
                "--machine.num-devices", "1", "--machine.seed", "42",
                "--pipeline.mi-opt-config-name", "diffuse-12-relativemaxl1-hqq",
                "--pipeline.gs-env-checkpoint", LIGHT,
                "--pipeline.no-update-nerf", "True",
                "--save-only-latest-checkpoint", "True",
                "--max-num-iterations", "2320",
                "--steps-per-save", "10",
                "--steps-per-eval-image", "100000",
                "--steps-per-eval-batch", "100000",
                "--steps-per-eval-all-images", "100000",
                "instant-ngp-data", "--data", "data/instant-ngp/head_in_staircase_v2_rotated",
                "--load-mask", "True"]
    import runpy
    runpy.run_path("nerfstudio/scripts/train.py", run_name="__main__")
