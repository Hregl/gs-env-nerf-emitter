"""§5.2 fast differentiable Gaussian radiance queries (isotropic Gaussians).

FastQuery-V1: analytic ray-sphere support on the precomputed isotropic sigma,
no per-candidate rotation-matrix construction, no quaternion rotation; the
candidate set (the full-env angular index + the appended near Gaussians), the
boundary rule, ordering, depth and composition stay identical to Q2
(`tools/head_gs_bounded_q2_eval.py`).  Density is still evaluated for every
candidate.

FastQuery-V2: V1 + lazy density -- only the support-hit distance is computed
for all candidates; the density/alpha of just the two selected hits are
evaluated after the selection.

FastQuery-V3: V2 + split candidate handling -- the far candidates come from an
angular index built over the shell Gaussians only, the 13 near Gaussians are
kept as a separate set, and the global nearest two are merged from the two
*top-two* lists (exact, because the global top two are a subset of the union
of the per-set top twos).  No duplicate-detection tensor is built.

FastQuery-V4 (sparse backward): the forward saves the two hit ids / validity
per ray; the backward recomputes only the two-hit radiance with autograd.  For
use inside the Dr.Jit custom op the hit cache is carried by the op instance.

The module validates the fast-path preconditions (isotropic scales, identity
rotations, degree-0 SH) and raises ``FastUnavailable`` otherwise; callers must
fall back to the generic query in that case.
"""
from __future__ import annotations

import torch

C0 = 0.28209479177387814


class FastUnavailable(RuntimeError):
    pass


def _check_env(env):
    sc = env.scales.detach()
    q = env.quats.detach()
    if not torch.allclose(sc[:, 0], sc[:, 1], rtol=1e-6, atol=0.0) or \
       not torch.allclose(sc[:, 0], sc[:, 2], rtol=1e-6, atol=0.0):
        raise FastUnavailable("anisotropic scales")
    if not torch.allclose(q, torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=q.dtype,
                                          device=q.device), atol=1e-6):
        raise FastUnavailable("non-identity rotations")
    if env.sh.shape[1] != 1:
        raise FastUnavailable("SH degree > 0")


class FastEnv:
    """Precomputed isotropic query state for one Gaussian environment."""

    def __init__(self, env, boundary, index_full=None, index_shell=None,
                 near_append=True):
        _check_env(env)
        self.env = env
        self.device = env.centers.device
        self.centers = env.centers.detach().double()
        sig = env.scales.detach().double()[:, 0]
        self.sigma2 = sig * sig
        self.support2 = 9.0 * self.sigma2
        self.opac = env.opacities.detach().double()
        self.e = torch.clamp(0.5 + C0 * env.sh.detach().double(), min=0)[:, 0, :]
        rad = self.centers.norm(dim=1)
        sm = getattr(env, "_shell_mask", None)
        if sm is None:
            self.local = rad < 1.0
        else:
            sm = torch.as_tensor(sm, dtype=torch.bool, device=self.device)
            if sm.shape != (len(env),):
                raise ValueError(("shell mask shape", tuple(sm.shape), len(env)))
            self.local = ~sm
        self.near_ids = torch.nonzero(self.local).flatten()
        self.shell_ids = torch.nonzero(~self.local).flatten()
        self._centers_ptr = env.centers.data_ptr()
        self.keep_all = bool(boundary.get("keep_all", False)) if isinstance(boundary, dict) else False
        self.boundary = {k: v.double().to(self.device) for k, v in boundary.items()
                         if torch.is_tensor(v)}
        self.radius = float(boundary.get("radius", 1.5)) if isinstance(boundary, dict) else 1.5
        self.origin_bound = float(boundary.get("origin_bound", 0.6)) if isinstance(boundary, dict) else 0.6
        self.index_full = index_full
        self.index_shell = index_shell
        self.near_append = near_append
        self.candidate_fn = None      # optional (o, d, cand_k) -> (ids, mask, fb)
        self.last_aux = None

    # ------------------------------------------------------------------ utils
    def _boundary(self, o, d):
        if self.keep_all:
            B = self.boundary
            pos = torch.zeros(o.shape[0], dtype=torch.bool, device=o.device)
            r = torch.zeros(o.shape[0], dtype=o.dtype, device=o.device)
            return torch.ones(o.shape[0], dtype=torch.bool, device=o.device), pos, r
        B = self.boundary
        du = d @ B["u"]
        denom = torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
        t = ((B["cen"][None] - o) @ B["u"]) / denom
        x = o + t[:, None] * d
        dx = x - B["cen"][None]
        X = dx @ B["f1"]
        Y = dx @ B["f2"]
        r2 = (X / B["a"]) ** 2 + (Y / B["b"]) ** 2
        pos = (du > 1e-6) & (t > 0)
        outside = pos & (r2 > 1.0)
        return ~outside, pos, torch.sqrt(r2.clamp_min(0.0))

    def _hit(self, o, d, centers, sigma2, support2):
        """Analytic support hit; centers/sigma2/support2 are (m,k[,3]) gathers."""
        v = o[:, None, :] - centers
        a = (d * d).sum(-1)[:, None]
        b = (v * d[:, None, :]).sum(-1)
        c = (v * v).sum(-1) - support2
        disc = b * b - a * c
        valid = (disc > 0.0) & (a > 0.0) & (c > 0.0)
        sq = torch.sqrt(torch.clamp(disc, min=0.0))
        t = (-b - sq) / torch.clamp(a, min=1e-30)
        valid = valid & (t > 0.0)
        return t, valid

    def _density_alpha(self, o, d, centers, sigma2, opac, alpha_clamp):
        v = o[:, None, :] - centers
        a = (d * d).sum(-1)[:, None]
        b = (v * d[:, None, :]).sum(-1)
        tp = -b / torch.clamp(a, min=1e-30)
        p = v + tp[..., None] * d[:, None, :]
        dens = torch.exp(-0.5 * (p * p).sum(-1) / sigma2)
        alpha = torch.clamp(opac * dens, max=alpha_clamp)
        return alpha

    # ---------------------------------------------------------------- select
    def _candidates_full(self, o, d, cand_k):
        """Q2 candidate set on the full-env index, near Gaussians appended."""
        if self.index_full is None:
            raise FastUnavailable("no full index")
        idx, mask, count, fb = self.index_full.select(o, d, cand_k)
        if self.near_append:
            extra = self.near_ids[None].expand(o.shape[0], -1)
            dup = (idx[:, :, None] == extra[:, None, :]).any(1)
            idx = torch.cat([idx, extra], 1)
            mask = torch.cat([mask, ~dup], 1)
        return idx, mask, fb

    def _candidates_split(self, o, d, cand_k):
        """Shell-only index mapped to global ids (V3)."""
        if self.index_shell is None:
            raise FastUnavailable("no shell index")
        idx, mask, count, fb = self.index_shell.select(o, d, cand_k)
        return self.shell_ids[idx.clamp_min(0)], mask, fb

    def _top2_merge(self, t_f, id_f, v_f, t_n, v_n, near_ids):
        tf, of = torch.topk(torch.where(v_f, t_f, torch.full_like(t_f, float("inf"))),
                            2, dim=1, largest=False, sorted=True)
        tn, on = torch.topk(torch.where(v_n, t_n, torch.full_like(t_n, float("inf"))),
                            2, dim=1, largest=False, sorted=True)
        ids = torch.cat([id_f.gather(1, of), near_ids.gather(1, on)], 1)
        tt = torch.cat([tf, tn], 1)
        vv = torch.cat([v_f.gather(1, of), v_n.gather(1, on)], 1)
        tt = torch.where(vv, tt, torch.full_like(tt, float("inf")))
        order = torch.topk(tt, 2, dim=1, largest=False, sorted=True).indices
        ids = ids.gather(1, order)
        vv = vv.gather(1, order)
        ids = torch.where(vv, ids, torch.zeros_like(ids))
        return ids, vv

    def _brute_top2(self, o, d, chunk=512):
        """Exact nearest-two over all Gaussians (fallback rays only)."""
        m = o.shape[0]
        ids = torch.zeros((m, 2), dtype=torch.long, device=o.device)
        val = torch.zeros((m, 2), dtype=torch.bool, device=o.device)
        for st in range(0, m, chunk):
            en = min(st + chunk, m)
            oo, dd = o[st:en], d[st:en]
            c = self.centers[None].expand(en - st, -1, -1)
            s2 = self.sigma2[None].expand(en - st, -1)
            sp2 = self.support2[None].expand(en - st, -1)
            t, v = self._hit(oo, dd, c, s2, sp2)
            t = torch.where(v, t, torch.full_like(t, float("inf")))
            top = torch.topk(t, 2, dim=1, largest=False, sorted=True).indices
            ids[st:en] = top
            val[st:en] = v.gather(1, top)
        return ids, val

    # ---------------------------------------------------------------- compose
    def _compose_alpha(self, alpha, ids, valid, keep, is_local, cutoff):
        e = self.e[ids]
        w = torch.where(valid, alpha, torch.zeros_like(alpha))
        w = torch.where(is_local & ~keep[:, None], torch.zeros_like(w), w)
        a0 = alpha[:, 0]
        v0 = valid[:, 0]
        beta1 = 1.0 - torch.where(v0, a0, torch.zeros_like(a0))
        alive = v0 & (beta1 > cutoff)
        w1 = torch.where(alive & valid[:, 1], beta1 * alpha[:, 1],
                         torch.zeros_like(beta1))
        w1 = torch.where(is_local[:, 1] & ~keep, torch.zeros_like(w1), w1)
        return w[:, 0, None] * e[:, 0] + w1[:, None] * e[:, 1]

    def _compose(self, o, d, ids, valid, keep, is_local, cfg):
        c = self.centers[ids]
        s2 = self.sigma2[ids]
        op = self.opac[ids]
        alpha = self._density_alpha(o, d, c, s2, op, cfg.alpha_clamp)
        return self._compose_alpha(alpha, ids, valid, keep, is_local,
                                   cfg.transmittance_cutoff)

    # ---------------------------------------------------------------- forward
    def forward(self, o, d, cfg, mode="v3", chunk=32768):
        """Radiance (m,3) float64 + aux cache for the sparse backward."""
        o = o.to(device=self.device, dtype=torch.float64)
        d = d.to(device=self.device, dtype=torch.float64)
        m = o.shape[0]
        if chunk is None or chunk <= 0:
            chunk = m if m > 0 else 1
        if m <= chunk:
            return self._forward_one(o, d, cfg, mode)
        Ls, auxs = [], []
        for st in range(0, m, chunk):
            en = min(st + chunk, m)
            L, aux = self._forward_one(o[st:en], d[st:en], cfg, mode)
            Ls.append(L)
            auxs.append({k: aux[k] for k in ("ids", "valid", "keep", "local", "fb")})
        L = torch.cat(Ls, 0)
        aux = {k: torch.cat([a[k] for a in auxs], 0) for k in
               ("ids", "valid", "keep", "local", "fb")}
        aux["mode"] = mode
        aux["L"] = L.detach()
        self.last_aux = aux
        return L, aux

    def _forward_one(self, o, d, cfg, mode):
        m = o.shape[0]
        keep, pos, r = self._boundary(o, d)
        cand_k = int(cfg.candidate_k)
        steps = max(1, min(int(cfg.max_depth), 2))
        if mode in ("v1", "v2"):
            gidx, mask, fb = self._candidates_full(o, d, cand_k)
            c = self.centers[gidx]
            s2 = self.sigma2[gidx]
            t, valid = self._hit(o, d, c, s2, self.support2[gidx])
            valid = valid & mask
            t = torch.where(valid, t, torch.full_like(t, float("inf")))
            ids = torch.topk(t, steps, dim=1, largest=False, sorted=True).indices
            gsel = gidx.gather(1, ids)
            vsel = valid.gather(1, ids)
            is_local = self.local[gsel]
            if mode == "v1":
                alpha_all = self._density_alpha(o, d, c, s2,
                                                self.opac[gidx], cfg.alpha_clamp)
                alpha_sel = alpha_all.gather(1, ids)
                L = self._compose_alpha(alpha_sel, gsel, vsel, keep, is_local,
                                       cfg.transmittance_cutoff)
            else:
                L = self._compose(o, d, gsel, vsel, keep, is_local, cfg)
            if fb is not None and bool(fb.any()):
                sel = fb.nonzero(as_tuple=True)[0]
                b_ids, b_val = self._brute_top2(o[sel], d[sel])
                gsel = gsel.clone(); vsel = vsel.clone()
                gsel[sel] = b_ids; vsel[sel] = b_val
                is_local = self.local[gsel]
                if mode == "v1":
                    alpha_sel = self._density_alpha(o[sel], d[sel],
                                                    self.centers[b_ids],
                                                    self.sigma2[b_ids],
                                                    self.opac[b_ids], cfg.alpha_clamp)
                    # recompute the v1 composition for the corrected rows
                    L_bf = self._compose_alpha(alpha_sel, b_ids, b_val,
                                               keep[sel], is_local[sel],
                                               cfg.transmittance_cutoff)
                else:
                    L_bf = self._compose(o[sel], d[sel], b_ids, b_val,
                                         keep[sel], is_local[sel], cfg)
                L = L.clone()
                L[sel] = L_bf
            aux = {"ids": gsel, "valid": vsel, "keep": keep, "local": is_local,
                   "mode": mode, "fb": fb}
        else:
            if self.candidate_fn is not None:
                gidx, mask, fb = self.candidate_fn(o, d, cand_k)
            else:
                gidx, mask, fb = self._candidates_split(o, d, cand_k)
            c = self.centers[gidx]
            t_f, v_f = self._hit(o, d, c, self.sigma2[gidx], self.support2[gidx])
            v_f = v_f & mask
            near = self.near_ids[None].expand(m, -1)
            cN = self.centers[near]
            t_n, v_n = self._hit(o, d, cN, self.sigma2[near], self.support2[near])
            gsel, vsel = self._top2_merge(t_f, gidx, v_f, t_n, v_n, near)
            is_local = self.local[gsel]
            L = self._compose(o, d, gsel, vsel, keep, is_local, cfg)
            if fb is not None and bool(fb.any()):
                sel = fb.nonzero(as_tuple=True)[0]
                b_ids, b_val = self._brute_top2(o[sel], d[sel])
                gsel = gsel.clone(); vsel = vsel.clone()
                gsel[sel] = b_ids; vsel[sel] = b_val
                is_local = self.local[gsel]
                L = L.clone()
                L[sel] = self._compose(o[sel], d[sel], b_ids, b_val,
                                       keep[sel], is_local[sel], cfg)
            aux = {"ids": gsel, "valid": vsel, "keep": keep, "local": is_local,
                   "mode": mode, "fb": fb}
        aux["L"] = L.detach()
        self.last_aux = aux
        return L, aux

    # ---------------------------------------------------------------- backward
    def backward_hits(self, o, d, grad_out, aux_slice, cfg):
        """dL/do, dL/dd using the cached hit ids (no candidate re-query).

        The native Dr.Jit wavefront delivers float32 rays; the composition is
        re-run in float64 (the same precision as the forward) and the
        gradients are cast back to the input dtype, so d.d and every other
        intermediate keeps the forward's dtype semantics.
        """
        dt = o.dtype
        oo = o.detach().to(torch.float64).clone().requires_grad_(True)
        dd = d.detach().to(torch.float64).clone().requires_grad_(True)
        g_out = grad_out.to(torch.float64)
        L = self._compose(oo, dd, aux_slice["ids"], aux_slice["valid"],
                          aux_slice["keep"], aux_slice["local"], cfg)
        go, gd = torch.autograd.grad(L, (oo, dd), g_out, allow_unused=True)
        if go is None:
            go = torch.zeros_like(oo)
        if gd is None:
            gd = torch.zeros_like(dd)
        return go.to(dt), gd.to(dt)


# ---------------------------------------------------------------- op hook
BOUNDARY = None


def set_boundary(B):
    """The entry registers the light-specific boundary before the first call."""
    global BOUNDARY
    BOUNDARY = B


def get_fast(gs, index_full):
    """Build (or reuse) the FastEnv attached to a GaussianEnv."""
    fe = getattr(gs, "_fast", None)
    if fe is not None and fe._centers_ptr == gs.centers.data_ptr():
        return fe
    if BOUNDARY is None:
        raise FastUnavailable("boundary not registered")
    from .angular import AngularIndex
    sm = getattr(gs, "_shell_mask", None)
    if sm is None:
        rad = gs.centers.detach().norm(dim=1)
        shell = torch.nonzero(rad >= 1.0).flatten()
    else:
        shell = torch.nonzero(torch.as_tensor(sm, dtype=torch.bool,
                                              device=gs.centers.device)).flatten()
    ix_shell = AngularIndex(gs.index(shell), (0.0, 0.0, 0.0),
                            float(BOUNDARY.get("radius", 1.5)),
                            float(BOUNDARY.get("origin_bound", 0.6)),
                            support="sigma3")
    fe = FastEnv(gs, BOUNDARY, index_full=index_full, index_shell=ix_shell)
    gs._fast = fe
    return fe
