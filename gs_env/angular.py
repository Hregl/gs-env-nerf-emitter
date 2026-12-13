"""Conservative angular candidate index for the shell environment.

For a Gaussian with support bounding sphere radius s_i, a query origin within
distance B of the shell centre and shell radius R, a ray can reach the support
only if its direction is within

    theta_i = arcsin((B + s_i) / R)

of the Gaussian's centre direction (conservative).  A direction grid
(n_az x n_el) precomputes, for every bin centre, the Gaussians within
``theta_max + r_bin`` (theta_max uses the largest s_i; r_bin is the bin's
maximum angular radius).  A ray in that bin therefore cannot miss a Gaussian
within its own theta_i.  The exact per-ray margin is then evaluated on the
bin's candidate list only.

The selection is a discrete prefilter; the differentiable support/density/
compositing still runs on the original (o, w).  Rays whose origin exceeds B,
or whose candidate count exceeds k_max, are reported as fallback rays.
"""
from __future__ import annotations

import math

import torch

from .gaussians import GaussianEnv
from .support import SupportSurface


class AngularIndex:
    def __init__(self, env: GaussianEnv, center, radius: float,
                 origin_bound: float, support: str = "sigma3",
                 dev: float = 0.0, n_az: int = 64, n_el: int = 32):
        self.center = torch.as_tensor(center, dtype=env.centers.dtype)
        self.radius = float(radius)
        self.origin_bound = float(origin_bound)
        self.dev = float(dev)
        self.n_az, self.n_el = int(n_az), int(n_el)
        c = env.centers - self.center.to(env.centers.device)
        r = c.norm(dim=1)
        self.r = r                                            # per-Gaussian radius
        self.dirs = c / r.clamp_min(1e-12)[:, None]          # (N,3)
        s = SupportSurface(support).cull_radius * env.scales.max(dim=1).values
        self.s = s
        self.theta = torch.asin(torch.clamp((self.origin_bound + s) / self.radius,
                                            max=1.0))
        theta_max = float(self.theta.max())
        # bin centres and maximum angular radius
        az_c = (torch.arange(self.n_az) + 0.5) * 2 * math.pi / self.n_az
        el_c = (torch.arange(self.n_el) + 0.5) * math.pi / self.n_el - math.pi / 2
        daz = 2 * math.pi / self.n_az
        dele = math.pi / self.n_el
        centres = []
        r_bins = []
        for e in range(self.n_el):
            for a in range(self.n_az):
                ce, ca = float(el_c[e]), float(az_c[a])
                centres.append([math.cos(ce) * math.cos(ca),
                                math.cos(ce) * math.sin(ca), math.sin(ce)])
                # farthest corner of the bin
                ce2 = ce + dele / 2
                ca2 = ca + daz / 2
                cosang = (math.sin(ce) * math.sin(ce2)
                          + math.cos(ce) * math.cos(ce2) * math.cos(daz / 2))
                r_bins.append(math.acos(max(-1.0, min(1.0, cosang))))
        centres = torch.tensor(centres, dtype=self.dirs.dtype,
                               device=self.dirs.device)
        r_bins = torch.tensor(r_bins, dtype=self.dirs.dtype,
                              device=self.dirs.device)
        # candidates per bin (exact angular test at the bin centre)
        cos_all = centres @ self.dirs.T                       # (n_bins, N)
        lim = torch.cos(torch.clamp(r_bins + theta_max + self.dev, max=math.pi))
        keep = cos_all >= lim[:, None]                        # (n_bins, N)
        counts = keep.sum(dim=1)
        k_bin = int(counts.max())
        bin_lists = torch.full((len(centres), k_bin), -1, dtype=torch.long,
                               device=self.dirs.device)
        for b in range(len(centres)):
            ii = keep[b].nonzero(as_tuple=True)[0]
            bin_lists[b, :len(ii)] = ii
        self.bin_lists = bin_lists
        self.bin_valid = bin_lists >= 0
        self.theta_max = theta_max
        self.k_bin = k_bin
        # candidate count needed for zero fallback at the origin bound, over
        # bin centres (the worst-case ray direction within a bin is covered by
        # r_bin in the bin construction)
        cos_b = centres @ self.dirs.T                       # (n_bins, N)
        thr_b = torch.cos(torch.clamp(
            torch.asin(torch.clamp((self.origin_bound + self.s) / self.radius,
                                   max=1.0)) + self.dev, max=math.pi))
        self.k_req = int((cos_b >= thr_b[None, :]).sum(dim=1).max().item())

    def _ray_bins(self, d: torch.Tensor) -> torch.Tensor:
        az = torch.atan2(d[:, 1], d[:, 0]) % (2 * math.pi)
        el = torch.asin(torch.clamp(d[:, 2], -1.0, 1.0))
        ia = torch.clamp((az / (2 * math.pi) * self.n_az).long(), 0, self.n_az - 1)
        ie = torch.clamp(((el + math.pi / 2) / math.pi * self.n_el).long(),
                         0, self.n_el - 1)
        return ia + ie * self.n_az

    def select(self, o: torch.Tensor, d: torch.Tensor, k_max: int,
               chunk: int = 8192):
        """Return (idx, mask, count, fallback) for a batch of rays."""
        center = self.center.to(o.device, o.dtype)
        dirs = self.dirs.to(o.device, o.dtype)
        s = self.s.to(o.device, o.dtype)
        lists = self.bin_lists.to(o.device)
        valid_l = self.bin_valid.to(o.device)
        m = o.shape[0]
        k = min(int(k_max), self.k_bin)
        idx_all = torch.empty((m, k), dtype=torch.long, device=o.device)
        mask_all = torch.empty((m, k), dtype=torch.bool, device=o.device)
        count_all = torch.empty(m, dtype=torch.long, device=o.device)
        fall_all = torch.empty(m, dtype=torch.bool, device=o.device)
        for st in range(0, m, chunk):
            en = min(st + chunk, m)
            oo, dd = o[st:en], d[st:en]
            b = (oo - center).norm(dim=1)
            rb = self._ray_bins(dd)
            cand = lists[rb]                              # (mc, k_bin)
            cvalid = valid_l[rb]
            cidx = cand.clamp_min(0)
            s_c = s[cidx]                                  # (mc, k_bin)
            r_c = self.r[cidx].to(o.device, o.dtype)
            th = torch.asin(torch.clamp((b[:, None] + s_c) / r_c, max=1.0))
            dot = (dirs[cidx] * dd[:, None, :]).sum(-1)
            margin = dot - torch.cos(th + self.dev)
            margin = torch.where(cvalid, margin, torch.full_like(margin, -2.0))
            cnt = (margin >= 0).sum(dim=1)
            ii = torch.topk(margin, k, dim=1, largest=True, sorted=True).indices
            idx_all[st:en] = cand.gather(1, ii)
            mask_all[st:en] = margin.gather(1, ii) >= 0
            count_all[st:en] = cnt
            fall_all[st:en] = (b > self.origin_bound) | (cnt > k)
        return idx_all, mask_all, count_all, fall_all
