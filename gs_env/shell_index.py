"""§5.3 conservative shell-exit index for the fixed-radius Gaussian shell.

Geometry.  The far-field Gaussians sit on a sphere of radius R around the
scene centre C (nominally on it: |c_i - C| = R up to 1e-7).  A query ray
starts inside the shell (|o - C| <= B) and leaves it at

    v = o - C,  a = d.d,  b = v.d,  c = v.v - R^2
    t_exit = (-b + sqrt(b^2 - a c)) / a,   p = v + t_exit d,   u = p / R

Instead of the original direction (which is only within B/R of the shell), the
index searches around the *exit direction* u, whose angular spread caused by
the origin offset is asin((B + S)/R) - asin(B/R), with S the radial+tangential
slack of a Gaussian (see the derivation below).  For Head (B = 0.6, R = 1.5,
s = 3 sigma = 0.129) this is 5.512 deg instead of 29.09 deg.

Derivation (checked and used).  Write o = z + (o.d) d with |z| <= B.  The exit
point is F(z) = z + sqrt(R^2 - |z|^2) d.  A ray hits the support sphere of a
Gaussian (centre g) only if the perpendicular offsets satisfy |z - w| <= s,
where w is the part of g perpendicular to d (the parallel part can be matched
by the ray parameter).  Project the centre radially onto the shell,
ghat = R g/|g|: its perpendicular part w' obeys |w - w'| <= |r_i - R|, so
|z - w'| <= S_i = s_i + |r_i - R|.  The map F is 1-Lipschitz in geodesic
angle after dividing by R: |dF/dz| <= R/sqrt(R^2 - |z|^2), hence for the
straight path z(t) = z + t(w' - z), |z(t)| <= B + t S_i,

    angle(F(z), F(w')) <= int_0^1 S_i / sqrt(R^2 - (B + t S_i)^2) dt
                        = asin((B + S_i)/R) - asin(B/R).

F(w') and ghat differ only in the radial component, |h' - g_d| <=
kappa |r_i - R| with kappa = 2 for B <= R/2 (used here as S_i = s_i +
KAPPA |r_i - R| + 1e-6).  All conditions used: |z| <= B (origin bound),
|o - C| < R (the ray must exit the shell), and the ray parameter t >= 0 /
origin-outside-support conditions are *ignored* when building the candidate
set (ignoring them only adds candidates, so the index stays conservative).

Rays failing any condition (origin outside B, no forward exit, non-unit
direction, NaN) are reported as fallback and must be answered exactly.
"""
from __future__ import annotations

import math

import torch

C0 = 0.28209479177387814
KAPPA = 2.0
EPS = 1e-6


def _bin_centres(n_az, n_el, dtype, device):
    az = (torch.arange(n_az, dtype=dtype, device=device) + 0.5) * (2 * math.pi / n_az)
    el = (torch.arange(n_el, dtype=dtype, device=device) + 0.5) * (math.pi / n_el) - math.pi / 2
    e = el[:, None].expand(n_el, n_az)
    a = az[None, :].expand(n_el, n_az)
    c = torch.stack([torch.cos(e) * torch.cos(a), torch.cos(e) * torch.sin(a),
                     torch.sin(e)], -1)
    return c.reshape(-1, 3)


def _bin_radii(n_az, n_el, dtype, device):
    """Max geodesic radius of each bin (distance to its farthest corner)."""
    da = 2 * math.pi / n_az
    de = math.pi / n_el
    radii = torch.zeros(n_el * n_az, dtype=dtype, device=device)
    out = []
    for ie in range(n_el):
        el0 = ie * de - math.pi / 2
        el1 = el0 + de
        for ia in range(n_az):
            az0 = ia * da
            az1 = az0 + da
            ec = 0.5 * (el0 + el1)
            ac = 0.5 * (az0 + az1)
            c = torch.tensor([math.cos(ec) * math.cos(ac),
                              math.cos(ec) * math.sin(ac), math.sin(ec)],
                             dtype=dtype, device=device)
            best = 0.0
            for el in (el0, el1):
                for az in (az0, az1):
                    p = torch.tensor([math.cos(el) * math.cos(az),
                                      math.cos(el) * math.sin(az), math.sin(el)],
                                     dtype=dtype, device=device)
                    best = max(best, float(torch.acos(torch.clamp(c @ p, -1, 1))))
            if ie == 0:                       # touches the south pole
                best = max(best, abs(ec + math.pi / 2))
            if ie == n_el - 1:                # touches the north pole
                best = max(best, abs(math.pi / 2 - ec))
            out.append(best)
    return torch.tensor(out, dtype=dtype, device=device)


class ShellExitIndex:
    """Conservative exit-point index over a fixed-radius Gaussian shell."""

    def __init__(self, env, radius, origin_bound, n_az=64, n_el=32,
                 margin_rad=2e-4, centre=None, shell_mask=None,
                 mode="exit"):
        dev = env.centers.device
        dt = torch.float64
        cen = env.centers.detach().double()
        sig = env.scales.detach().double().max(dim=1).values * 3.0     # s_i
        if centre is None:
            centre = torch.zeros(3, dtype=dt, device=dev)
        self.centre = centre.double().to(dev)
        self.radius = float(radius)
        self.origin_bound = float(origin_bound)
        self.device = dev
        r = (cen - self.centre).norm(dim=1)
        if shell_mask is None:
            shell_mask = r >= 1.0
        self.shell_global = torch.nonzero(shell_mask).flatten()
        self.shell_local = torch.arange(len(self.shell_global), device=dev)
        c = (cen - self.centre)[self.shell_global]
        r_s = r[self.shell_global]
        s_s = sig[self.shell_global]
        d = torch.linalg.norm(c, dim=1).clamp_min(1e-12)
        self.ghat = c / d[:, None]
        # Conservative angular radius per Gaussian (radians).
        S = s_s + KAPPA * (r_s - self.radius).abs() + EPS
        B = self.origin_bound
        ok = (B + float(S.max())) < self.radius
        if not ok:
            raise ValueError("shell bound not applicable: B + S >= R")
        if mode == "exit":
            th = torch.asin(torch.clamp((B + S) / self.radius, max=1.0)) - math.asin(B / self.radius)
        elif mode == "direction":
            # the original AngularIndex geometry (search around the raw ray
            # direction); kept as the C2 control, ~5x larger cones
            th = torch.asin(torch.clamp((B + S) / self.radius, max=1.0))
        else:
            raise ValueError(mode)
        self.mode = mode
        self.theta = th
        self.theta_max = float(th.max())
        # bins
        self.n_az, self.n_el = int(n_az), int(n_el)
        cb = _bin_centres(n_az, n_el, dt, dev)
        rb = _bin_radii(n_az, n_el, dt, dev)
        self._cb, self._rb = cb, rb
        cos_lim = torch.cos(torch.clamp(rb[:, None] + th[None, :] + margin_rad, max=math.pi))
        # chunk over bins: the full (n_bins x n_shell) cosine matrix is too
        # large for a 16 GB card when the index is 256x128
        nb = len(cb)
        counts = torch.zeros(nb, dtype=torch.long, device=dev)
        first_pass = []
        step = max(1, min(nb, 2048))
        for st in range(0, nb, step):
            en = min(st + step, nb)
            kk = (cb[st:en] @ self.ghat.T) >= cos_lim[st:en]
            counts[st:en] = kk.sum(dim=1)
            first_pass.append(kk.nonzero()[:, 1].to(torch.int32))
        self.k_bin = int(counts.max())
        lists = torch.full((nb, self.k_bin), -1, dtype=torch.int32, device=dev)
        pos = 0
        for st in range(0, nb, step):
            en = min(st + nb - st, nb)
            en = min(st + step, nb)
            ii = first_pass[pos]
            pos += 1
            # scatter into the padded table row by row within the chunk
            cnt = counts[st:en].tolist()
            if len(ii):
                rows = torch.repeat_interleave(
                    torch.arange(st, en, device=dev), torch.tensor(cnt, device=dev))
                cols = torch.arange(len(ii), device=dev) - torch.repeat_interleave(
                    torch.cumsum(torch.tensor([0] + cnt[:-1], device=dev), 0),
                    torch.tensor(cnt, device=dev))
                lists[rows, cols] = ii
        self.lists = lists
        self.counts = counts.to(torch.int32)
        self.margin = float(margin_rad)

    # ------------------------------------------------------------------ usage
    @property
    def n_shell(self):
        return int(len(self.shell_global))

    def bins_of(self, u):
        """Bin index for unit directions u (m,3)."""
        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
        az = torch.atan2(uy, ux) % (2 * math.pi)
        el = torch.asin(torch.clamp(uz, -1, 1))
        ia = (az / (2 * math.pi) * self.n_az).long().clamp(0, self.n_az - 1)
        ie = ((el + math.pi / 2) / math.pi * self.n_el).long().clamp(0, self.n_el - 1)
        return ia + ie * self.n_az

    def exit_dirs(self, o, d):
        if self.mode == "direction":
            d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-30)
            inside = (o.norm(dim=1) <= self.origin_bound) & d.isfinite().all(dim=1)
            return d, inside
        """Forward shell exit direction and validity, plus the origin bound."""
        o = o.double(); d = d.double()
        v = o - self.centre
        a = (d * d).sum(-1)
        b = (v * d).sum(-1)
        c = (v * v).sum(-1) - self.radius ** 2
        disc = b * b - a * c
        valid = (disc > 0) & (a > 0) & (c < 0)          # inside the shell
        sq = torch.sqrt(torch.clamp(disc, min=0))
        t = (-b + sq) / torch.clamp(a, min=1e-30)
        p = v + t[:, None] * d
        u = p / torch.clamp(p.norm(dim=1, keepdim=True), min=1e-30)
        inside = v.norm(dim=1) <= self.origin_bound
        ok = valid & inside & torch.isfinite(u).all(dim=1)
        return u, ok

    def select(self, o, d, return_fallback=False):
        """Candidate shell-local ids (m, k_bin int32); -1 marks padding."""
        u, ok = self.exit_dirs(o, d)
        b = self.bins_of(torch.where(ok[:, None], u, torch.zeros_like(u)))
        ids = self.lists[b]
        fb = ~ok
        if return_fallback:
            return ids, self.counts[b], fb
        return ids
