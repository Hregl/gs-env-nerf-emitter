"""§5.1 continuous spatial support modeling for the near-field emitter.

Decomposes the Q2 radiance into its near-lamp and attenuated-far-field parts
under the deployed ordering, and builds the four support-domain variants:

  L_A = L_far_att + H(r) L_near                  (must equal Q2)
  L_B = H(r) L_full + (1-H(r)) L_shell           (hard boundary, no halo)
  L_C = L_far_att + G(r,tau) L_near              (soft emission boundary)
  L_D = G(r,tau) L_full + (1-G(r,tau)) L_shell   (soft mixing)

with H(r) = 1{r<=1}, G(r,tau) = sigmoid((1-r)/tau), r the normalized radial
coordinate of the ray's positive intersection with the lamp plane.  Rays with
no positive intersection keep the frozen baseline (H=G=1).

Q2 semantics (index + all 13 near Gaussians appended, depth 2, sigma3,
cutoff/alpha as deployed) are the correctness baseline throughout.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .gaussians import GaussianEnv, quat_to_matrix
from .query import QueryConfig, query
from .support import SupportSurface

C0 = 0.28209479177387814
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)


def load_meta(light):
    m = light["meta"]
    cen = np.array(m["boundary_center"], np.float64)
    u = np.array(m["boundary_u"], np.float64)
    u = u / np.linalg.norm(u)
    a, b, phi = float(m["a"]), float(m["b"]), float(m["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    return {"cen": cen, "u": u, "f1": f1, "f2": f2, "a": a, "b": b}


def radial(o, d, ell):
    """(r, positive_intersection) per ray; r=inf where there is none."""
    o = np.asarray(o, np.float64).reshape(-1, 3)
    d = np.asarray(d, np.float64).reshape(-1, 3)
    du = d @ ell["u"]
    t = ((ell["cen"][None] - o) @ ell["u"]) / np.where(np.abs(du) > 1e-9, du, 1e-9)
    x = o + t[:, None] * d
    dx = x - ell["cen"][None]
    X = (dx @ ell["f1"]) / ell["a"]
    Y = (dx @ ell["f2"]) / ell["b"]
    pos = (du > 1e-6) & (t > 0)
    r = np.where(pos, np.sqrt(X * X + Y * Y), np.inf)
    return r, pos


def region_id(r, pos):
    """R1..R7; 0 for no positive intersection."""
    rid = np.zeros(len(r), np.int64)
    ok = pos
    rid[ok & (r < 0.70)] = 1
    rid[ok & (r >= 0.70) & (r < 0.90)] = 2
    rid[ok & (r >= 0.90) & (r < 1.00)] = 3
    rid[ok & (r >= 1.00) & (r < 1.10)] = 4
    rid[ok & (r >= 1.10) & (r < 1.30)] = 5
    rid[ok & (r >= 1.30) & (r < 1.60)] = 6
    rid[ok & (r >= 1.60)] = 7
    return rid


def H(r):
    return (r <= 1.0).astype(np.float64)


def G(r, tau):
    return 1.0 / (1.0 + np.exp(-(1.0 - r) / tau))


class Decomp:
    """Q2-candidate decomposition into near / far-att / full, plus L_shell."""

    def __init__(self, light, index, dev="cuda"):
        self.dev = dev
        self.light = light
        self.index = index
        self.gs = GaussianEnv(*(torch.as_tensor(light[k], device=dev)
                                for k in ("centers", "scales", "quats",
                                          "opacities", "sh"))).to(dtype=torch.float64)
        self.cand_k = int(index.k_bin) if False else None  # set by caller
        self.centers = self.gs.centers.detach()
        self.scales = self.gs.scales.detach()
        self.opac = self.gs.opacities.detach()
        self.e = torch.clamp(0.5 + C0 * self.gs.sh.detach(), min=0)[:, 0, :]
        self.rotm = quat_to_matrix(self.gs.quats.detach())
        rad = self.centers.norm(dim=1)
        self.local = rad < 1.0
        loc_ids = torch.nonzero(self.local).flatten().to(dev)
        self.loc_ids = loc_ids
        shell = torch.nonzero(~self.local).flatten()
        self.shell_env = self.gs.index(shell)

    def decompose(self, o, d, K=2, chunk=16384, cand_k=305, ell=None):
        o_t = torch.as_tensor(o, dtype=torch.float64, device=self.dev)
        d_t = torch.as_tensor(d, dtype=torch.float64, device=self.dev)
        m = len(o_t)
        Lnear = torch.zeros((m, 3), dtype=torch.float64, device=self.dev)
        Lfar = torch.zeros((m, 3), dtype=torch.float64, device=self.dev)
        for st in range(0, m, chunk):
            en = min(st + chunk, m)
            oo, dd = o_t[st:en], d_t[st:en]
            idxs, mask, count, fb = self.index.select(oo, dd, cand_k)
            extra = self.loc_ids[None].expand(len(oo), -1)
            dup = (idxs[:, :, None] == extra[:, None, :]).any(1)
            idxs = torch.cat([idxs, extra], 1)
            mask = torch.cat([mask, ~dup], 1)
            mm, k = idxs.shape
            cg = self.centers[idxs]; sg = self.scales[idxs]
            rg = self.rotm[idxs]; og = self.opac[idxs]
            o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype)
            th, valid = sup.hit(o_l, d_l)
            valid = valid & mask
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
            tp = -b / torch.clamp(a, min=1e-30)
            pl = o_l + tp[..., None] * d_l
            dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=0.9999)
            al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(K, k))
            order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1)
            beta = torch.ones(en - st, dtype=oo.dtype, device=self.dev)
            alive = nv > 0
            for kk in range(steps):
                sa = alive & (kk < nv)
                ok = order[:, kk]
                ak = al.gather(1, ok[:, None]).squeeze(1)
                w = torch.where(sa, beta * ak, torch.zeros_like(ak))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
                loc = self.local[gcl] & (gj >= 0)
                w_n = torch.where(loc, w, torch.zeros_like(w))
                w_f = torch.where(loc, torch.zeros_like(w), w)
                Lnear[st:en] += w_n[:, None] * self.e[gcl]
                Lfar[st:en] += w_f[:, None] * self.e[gcl]
                beta = torch.where(sa, beta * (1 - ak), beta)
                alive = sa & (beta > 0.01)
        # shell-only composite (near Gaussians removed; own ordering)
        Lshell = query(self.shell_env, o_t, d_t,
                       cfg=QueryConfig(max_depth=K, support="sigma3",
                                       fast_topk=True, chunk_size=8192))
        return {"near": Lnear, "far": Lfar, "full": Lnear + Lfar,
                "shell": Lshell}


def variants(dc, r, pos, taus):
    """A..D luminance per variant (dict name -> tensor) plus A-check."""
    W = torch.tensor(W_LUM, dtype=torch.float64, device=dc["near"].device)
    near_l = dc["near"] @ W
    far_l = dc["far"] @ W
    full_l = dc["full"] @ W
    shell_l = dc["shell"] @ W
    Ht = torch.tensor(H(np.where(pos, r, 0.0)), dtype=torch.float64,
                      device=near_l.device)
    out = {"A": far_l + Ht * near_l,
           "B": Ht * full_l + (1 - Ht) * shell_l}
    for tau in taus:
        Gt = torch.tensor(G(np.where(pos, r, 0.0), tau), dtype=torch.float64,
                          device=near_l.device)
        out[f"C{tau}"] = far_l + Gt * near_l
        out[f"D{tau}"] = Gt * full_l + (1 - Gt) * shell_l
    out["full"] = full_l; out["near"] = near_l; out["far"] = far_l
    out["shell"] = shell_l
    return out


def probe_dirs(n=1024):
    """Equal-solid-angle Fibonacci directions."""
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(np.clip(1 - z * z, 0, 1))
    phi = i * (np.pi * (3 - np.sqrt(5)))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)
