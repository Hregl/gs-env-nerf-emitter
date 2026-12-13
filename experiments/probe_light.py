"""K-probe spatially varying light (diagnostic prototype).

L(x, w) = sum_k softmax_k(-|x-p_k|^2 / sigma^2) * L_k(w),
with L_k(w) a direction lookup table sampled from the frozen NeRF teacher at
probe p_k.  Radiance lookups use the nearest Fibonacci direction (piecewise
constant, forward-only), sufficient for the image comparison.
"""
from __future__ import annotations

import numpy as np
import torch


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


class ProbeLight:
    def __init__(self, probes_gl, tables, sigma, device="cuda"):
        # probes_gl: (K,3) in GL coords; tables: (K, nd, 3) radiance per direction
        self.p = torch.tensor(np.asarray(probes_gl), dtype=torch.float64, device=device)
        self.tab = torch.tensor(np.asarray(tables), dtype=torch.float64, device=device)
        self.dir = torch.tensor(fib(self.tab.shape[1]), dtype=torch.float64, device=device)
        self.sigma = float(sigma)
        self.sh = torch.zeros((1, 1, 3), dtype=torch.float64, device=device)  # op API stub

    def probe_query(self, o, d):
        d = d / torch.clamp(d.norm(dim=-1, keepdim=True), min=1e-12)
        out = torch.zeros(o.shape[0], 3, dtype=o.dtype, device=o.device)
        for st in range(0, o.shape[0], 4096):
            en = min(st + 4096, o.shape[0])
            oo = o[st:en].double()
            dd = d[st:en].double()
            nn = torch.argmin(((dd[:, None, :] - self.dir[None]) ** 2).sum(-1), dim=1)
            dist2 = ((oo[:, None, :] - self.p[None]) ** 2).sum(-1)
            w = torch.softmax(-dist2 / (self.sigma ** 2), dim=1)
            L = torch.einsum("pk,kpj->pj", w, self.tab[:, nn, :])
            out[st:en] = L
        return out


def build_from_teacher(env, w2c, scene_scale, probes_mi, ndir=1024):
    """Sample the frozen teacher at the probes (mi coords) and build the light."""
    import mitsuba as mi
    d = fib(ndir)
    P = np.repeat(np.asarray(probes_mi), ndir, axis=0)
    D = np.tile(d, (len(probes_mi), 1))
    sie = mi.SurfaceInteraction3f()
    sie.p = mi.Point3f(*[P[:, k].astype(np.float32) for k in range(3)])
    sie.wi = mi.Vector3f(*[(-D[:, k]).astype(np.float32) for k in range(3)])
    env.set_guiding_weight(mi.Float(np.ones(len(P), np.float32)))
    with torch.no_grad():
        L = np.asarray(env.eval(sie)).reshape(len(probes_mi), ndir, 3).astype(np.float64)
    # probes and directions in GL coords (the op's mapping)
    pc = w2c.transform_affine(mi.Point3f(*[np.asarray(probes_mi)[:, k].astype(np.float32)
                                           for k in range(3)]))
    probes_gl = np.stack([(np.asarray(pc.z) * 2 - 1) * scene_scale,
                          (np.asarray(pc.x) * 2 - 1) * scene_scale,
                          (np.asarray(pc.y) * 2 - 1) * scene_scale], 1)
    # nearest-probe distance for sigma
    dist = np.linalg.norm(probes_gl[:, None] - probes_gl[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    sigma = float(np.median(dist.min(1)) * 1.5)
    return ProbeLight(probes_gl, L, sigma)
