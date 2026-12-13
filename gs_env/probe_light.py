"""K-probe spatially varying light (diagnostic prototype).

L(x, w) = sum_k softmax_k(-|x-p_k|^2 / sigma^2) * L_k(w),
with L_k(w) a direction lookup table (nearest Fibonacci direction).  The
radiance is piecewise constant in direction (forward uses a nearest lookup),
which is the representation being tested; the op's backward therefore has no
dL/dd term through the light, only through the per-probe tables' weights.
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
    def __init__(self, probes_gl, tables, sigma, ndir=None, device="cuda"):
        self.p = torch.tensor(np.asarray(probes_gl), dtype=torch.float64, device=device)
        self.tab = torch.tensor(np.asarray(tables), dtype=torch.float64, device=device)
        nd = int(self.tab.shape[1]) if ndir is None else int(ndir)
        self.dir = torch.tensor(fib(nd), dtype=torch.float64, device=device)
        self.sigma = float(sigma)
        self.sh = torch.zeros((1, 1, 3), dtype=torch.float64, device=device)
        self.kind = "probe"

    def probe_query(self, o, d):
        d = d / torch.clamp(d.norm(dim=-1, keepdim=True), min=1e-12)
        out = torch.zeros(o.shape[0], 3, dtype=o.dtype, device=o.device)
        for st in range(0, o.shape[0], 4096):
            en = min(st + 4096, o.shape[0])
            oo = o[st:en].to(self.p.dtype)
            dd = d[st:en].to(self.p.dtype)
            nn = torch.argmin(((dd[:, None, :] - self.dir[None]) ** 2).sum(-1), dim=1)
            dist2 = ((oo[:, None, :] - self.p[None]) ** 2).sum(-1)
            w = torch.softmax(-dist2 / (self.sigma ** 2), dim=1)
            out[st:en] = torch.einsum("pk,kpj->pj", w, self.tab[:, nn, :]).to(out.dtype)
        return out


def make_state(probes_gl, tables, sigma):
    return {"kind": "probe", "probes": np.asarray(probes_gl, np.float32),
            "tables": np.asarray(tables, np.float32), "sigma": float(sigma)}


def load_probe(path, device="cuda"):
    st = torch.load(path, map_location="cpu", weights_only=False)
    return ProbeLight(st["probes"], st["tables"], st["sigma"], device=device)
