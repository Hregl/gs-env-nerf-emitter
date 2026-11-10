"""Vectorised PyTorch implementation of PTIR's Gaussian radiance-field query.

Forward model (identical to ``integrators/volprim_rf.py``):

For every Gaussian a ray can reach, in order of *support-surface hit distance*:

    o_l = R^T (o - c) / s
    d_l = R^T d / s
    t_peak = -(o_l . d_l) / (d_l . d_l)
    density = exp(-0.5 * sum(((o_l + t_peak d_l))^2))
    alpha = min(opacity * density, 0.9999)
    emission = max(0.5 + sum_k c_k * Y_k(d), 0)
    L += beta * alpha * emission
    beta *= (1 - alpha)
    stop when beta <= transmittance_cutoff or max(1, max_depth) steps taken

Notes on fidelity (all verified against Mitsuba 3.7.0 + the PTIR integrator):

* ``max_depth=0`` still processes one Gaussian; the loop checks the depth
  *after* accumulating.  Effective steps are ``max(1, max_depth)``.
* ``srgb_primitives=True`` applies ``srgb_to_linear`` to the *accumulated*
  radiance.  It does not clip HDR, but Mitsuba's curve is only valid on
  [0, 1] and diverges (even negative) above 1 -- use linear for HDR work.
* PTIR calls ``dr.detach(ray)`` at the top of ``sample``, which kills
  dL/do and dL/dd.  ``detach_ray=True`` reproduces that; our default keeps
  the ray differentiable, which is the whole point of the near-field query.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .gaussians import GaussianEnv, quat_to_matrix
from .sh import sh_basis, sh_color_from_basis, srgb_to_linear
from .support import SupportSurface


@dataclass
class QueryConfig:
    max_depth: int = 64
    transmittance_cutoff: float = 0.01
    support: str = "icosphere"
    srgb_primitives: bool = False
    sh_offset: float = 0.5
    alpha_clamp: float = 0.9999
    detach_ray: bool = False
    chunk_size: int = 1024
    normalize_dirs: bool = True
    fast_topk: bool = False
    candidate_k: int = 0
    """Use torch.topk(max_depth) instead of a full argsort (same nearest-first
    semantics; much cheaper for large N).  Off by default to preserve the
    validated reference path."""


@dataclass
class QueryAux:
    depth: torch.Tensor            # (M,) number of Gaussians accumulated
    transmittance: torch.Tensor    # (M,) final beta
    hit_order: torch.Tensor        # (M, K) Gaussian indices, -1 padded
    hit_t: torch.Tensor            # (M, K) support hit distances


def _as_config(cfg: Optional[QueryConfig]) -> QueryConfig:
    return cfg if cfg is not None else QueryConfig()


def query(env: GaussianEnv, origins: torch.Tensor, dirs: torch.Tensor,
          t_near: Optional[torch.Tensor] = None,
          cfg: Optional[QueryConfig] = None,
          return_aux: bool = False):
    """Evaluate incident radiance ``L_i(o, d)`` for a batch of rays.

    Args:
        env: Gaussian environment.
        origins: ``(M, 3)`` ray origins.
        dirs: ``(M, 3)`` ray directions (normalised unless
            ``cfg.normalize_dirs=False``).
        t_near: optional ``(M,)`` lower bound on the accepted hit distance.
        cfg: query configuration.
        return_aux: also return :class:`QueryAux`.

    Returns:
        ``(M, 3)`` radiance, or ``(radiance, aux)``.
    """
    cfg = _as_config(cfg)
    if origins.ndim != 2 or origins.shape[1] != 3:
        raise ValueError(f"origins must be (M, 3), got {tuple(origins.shape)}")
    if dirs.shape != origins.shape:
        raise ValueError("dirs must have the same shape as origins")
    if len(env) == 0:
        z = origins.new_zeros(origins.shape[0], 3)
        return (z, _empty_aux(origins.shape[0], origins)) if return_aux else z

    if cfg.detach_ray:
        origins = origins.detach()
        dirs = dirs.detach()
    if cfg.normalize_dirs:
        dirs = dirs / torch.clamp(dirs.norm(dim=-1, keepdim=True), min=1e-12)

    m = origins.shape[0]
    out = origins.new_zeros(m, 3)
    aux_depth = origins.new_zeros(m)
    aux_beta = origins.new_ones(m)
    aux_order = torch.full((m, 0), -1, dtype=torch.long, device=origins.device)
    aux_t = origins.new_zeros(m, 0)

    chunk = max(1, cfg.chunk_size)
    orders, ts = [], []
    for start in range(0, m, chunk):
        stop = min(start + chunk, m)
        o = origins[start:stop]
        d = dirs[start:stop]
        tn = None if t_near is None else t_near[start:stop]

        L, beta, depth, order, t_hit = _query_chunk(env, o, d, tn, cfg)
        out[start:stop] = L
        aux_beta[start:stop] = beta
        aux_depth[start:stop] = depth
        orders.append(order)
        ts.append(t_hit)

    if not return_aux:
        return out

    maxk = max(int(x.shape[1]) for x in orders) if orders else 0
    if maxk:
        aux_order = torch.cat([_pad_last(x, maxk, -1) for x in orders], dim=0)
        aux_t = torch.cat([_pad_last(x, maxk, float("inf")) for x in ts], dim=0)
    return out, QueryAux(depth=aux_depth, transmittance=aux_beta,
                         hit_order=aux_order, hit_t=aux_t)


def _pad_last(x: torch.Tensor, k: int, value) -> torch.Tensor:
    if x.shape[1] == k:
        return x
    pad = x.new_full((x.shape[0], k - x.shape[1]), value)
    return torch.cat([x, pad], dim=1)


def _empty_aux(m: int, like: torch.Tensor) -> QueryAux:
    return QueryAux(depth=like.new_zeros(m), transmittance=like.new_ones(m),
                    hit_order=torch.full((m, 0), -1, dtype=torch.long,
                                         device=like.device),
                    hit_t=like.new_zeros(m, 0))


def _query_chunk(env: GaussianEnv, o: torch.Tensor, d: torch.Tensor,
                 t_near: Optional[torch.Tensor], cfg: QueryConfig):
    device, dtype = o.device, o.dtype
    n = len(env)

    centers = env.centers.to(device=device, dtype=dtype)
    scales = env.scales.to(device=device, dtype=dtype)
    quats = env.quats.to(device=device, dtype=dtype)
    opacities = env.opacities.to(device=device, dtype=dtype)
    sh = env.sh.to(device=device, dtype=dtype)
    rot = quat_to_matrix(quats)                       # (N, 3, 3)

    # Local coordinates: v_l = R^T v / s  ==  (v @ R) / s
    o_l = torch.einsum("mnj,nji->mni", o[:, None, :] - centers[None], rot) / scales
    d_l = torch.einsum("mj,nji->mni", d, rot) / scales

    support = SupportSurface(cfg.support, dtype=dtype)
    t_hit, valid = support.hit(o_l, d_l)
    if t_near is not None:
        valid = valid & (t_hit > t_near[:, None])
        t_hit = torch.where(valid, t_hit, torch.full_like(t_hit, float("inf")))

    # Gaussian density at the ray's closest approach to each centre.
    a = (d_l * d_l).sum(-1)
    b = (o_l * d_l).sum(-1)
    t_peak = -b / torch.clamp(a, min=1e-30)
    p_l = o_l + t_peak[..., None] * d_l
    density = torch.exp(-0.5 * (p_l * p_l).sum(-1))    # (m, N)
    alpha = torch.clamp(opacities[None, :] * density, max=cfg.alpha_clamp)
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))

    if cfg.fast_topk and 0 < cfg.max_depth < n:
        order = torch.topk(t_hit, cfg.max_depth, dim=1, largest=False,
                           sorted=True).indices          # (m, max_depth)
    else:
        order = torch.argsort(t_hit, dim=1, stable=True)   # (m, N) nearest first
    n_valid = valid.sum(dim=1)

    basis = sh_basis(d, env.degree)                    # (m, K)
    L = o.new_zeros(o.shape[0], 3)
    beta = o.new_ones(o.shape[0])
    depth = torch.zeros(o.shape[0], dtype=torch.long, device=device)
    alive = n_valid > 0

    steps = n if cfg.max_depth < 0 else max(1, cfg.max_depth)
    for k in range(min(steps, n)):
        idx = order[:, k]                              # (m,)
        step_alive = alive & (k < n_valid)
        if not bool(step_alive.any()):
            break

        alpha_k = alpha.gather(1, idx[:, None]).squeeze(1)
        coeff_k = sh.index_select(0, idx)              # (m, K, 3)
        emission = sh_color_from_basis(coeff_k, basis, offset=cfg.sh_offset)

        contrib = beta[:, None] * alpha_k[:, None] * emission
        contrib = torch.where(torch.isfinite(contrib), contrib,
                              torch.zeros_like(contrib))
        L = L + torch.where(step_alive[:, None], contrib, torch.zeros_like(contrib))

        beta = torch.where(step_alive, beta * (1.0 - alpha_k), beta)
        depth = depth + step_alive.long()
        alive = step_alive & (beta > cfg.transmittance_cutoff)

    if cfg.srgb_primitives:
        L = srgb_to_linear(L)

    # Auxiliary hit list (only the first `steps` candidates are meaningful).
    k_aux = min(steps, n)
    order_aux = order[:, :k_aux]
    t_aux = t_hit.gather(1, order_aux)
    return L, beta, depth.to(dtype), order_aux, t_aux


def _query_chunk_gathered(env: GaussianEnv, o: torch.Tensor, d: torch.Tensor,
                          idx: torch.Tensor, mask: torch.Tensor,
                          t_near: Optional[torch.Tensor], cfg: QueryConfig):
    """Same model as ``_query_chunk`` on a per-ray candidate set (m, k)."""
    device, dtype = o.device, o.dtype
    m, k = idx.shape
    centers = env.centers.to(device=device, dtype=dtype)
    scales = env.scales.to(device=device, dtype=dtype)
    quats = env.quats.to(device=device, dtype=dtype)
    opacities = env.opacities.to(device=device, dtype=dtype)
    sh = env.sh.to(device=device, dtype=dtype)
    rot = quat_to_matrix(quats)                        # (N, 3, 3)
    cg = centers[idx]                                  # (m, k, 3)
    sg = scales[idx]
    rg = rot[idx]                                      # (m, k, 3, 3)
    og = opacities[idx]                                # (m, k)
    shg = sh[idx]                                      # (m, k, C, 3)

    o_l = torch.einsum("mkj,mkji->mki", o[:, None, :] - cg, rg) / sg
    d_l = torch.einsum("mj,mkji->mki", d, rg) / sg
    support = SupportSurface(cfg.support, dtype=dtype)
    t_hit, valid = support.hit(o_l, d_l)
    valid = valid & mask
    if t_near is not None:
        valid = valid & (t_hit > t_near[:, None])
        t_hit = torch.where(valid, t_hit, torch.full_like(t_hit, float("inf")))

    a = (d_l * d_l).sum(-1)
    b = (o_l * d_l).sum(-1)
    t_peak = -b / torch.clamp(a, min=1e-30)
    p_l = o_l + t_peak[..., None] * d_l
    density = torch.exp(-0.5 * (p_l * p_l).sum(-1))
    alpha = torch.clamp(og * density, max=cfg.alpha_clamp)
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))

    steps = k if cfg.max_depth < 0 else max(1, min(cfg.max_depth, k))
    if cfg.fast_topk and steps < k:
        order = torch.topk(t_hit, steps, dim=1, largest=False, sorted=True).indices
    else:
        order = torch.argsort(t_hit, dim=1, stable=True)[:, :steps]
    n_valid = valid.sum(dim=1)
    basis = sh_basis(d, env.degree)                    # (m, C)
    C = shg.shape[2]
    L = o.new_zeros(m, 3)
    beta = o.new_ones(m)
    depth = torch.zeros(m, dtype=torch.long, device=device)
    alive = n_valid > 0
    for kk in range(steps):
        idx_k = order[:, kk]
        step_alive = alive & (kk < n_valid)
        if not bool(step_alive.any()):
            break
        alpha_k = alpha.gather(1, idx_k[:, None]).squeeze(1)
        gi = idx_k[:, None, None, None].expand(-1, 1, C, 3)
        coeff_k = shg.gather(1, gi).squeeze(1)         # (m, C, 3)
        emission = sh_color_from_basis(coeff_k, basis, offset=cfg.sh_offset)
        contrib = beta[:, None] * alpha_k[:, None] * emission
        contrib = torch.where(torch.isfinite(contrib), contrib, torch.zeros_like(contrib))
        L = L + torch.where(step_alive[:, None], contrib, torch.zeros_like(contrib))
        beta = torch.where(step_alive, beta * (1.0 - alpha_k), beta)
        depth = depth + step_alive.long()
        alive = step_alive & (beta > cfg.transmittance_cutoff)
    if cfg.srgb_primitives:
        L = srgb_to_linear(L)
    return L


IX_STATS = {"calls": 0, "rays": 0, "fallback": 0, "count_sum": 0}


def query_indexed(env: GaussianEnv, origins: torch.Tensor, dirs: torch.Tensor,
                  index, cfg: Optional[QueryConfig] = None) -> torch.Tensor:
    """Query with the conservative angular prefilter; fallback rays brute-force."""
    cfg = cfg or QueryConfig()
    o = origins.reshape(-1, 3)
    d = dirs.reshape(-1, 3)
    k_max = int(cfg.candidate_k)
    if k_max <= 0:
        return query(env, o, d, cfg=cfg)
    idx, mask, count, fallback = index.select(o, d, k_max)
    IX_STATS["calls"] += 1
    IX_STATS["rays"] += int(o.shape[0])
    IX_STATS["fallback"] += int(fallback.sum())
    IX_STATS["count_sum"] += int(count.sum())
    if IX_STATS["calls"] <= 5 or IX_STATS["calls"] % 100 == 0:
        print(f"[gsix] call {IX_STATS['calls']} N={o.shape[0]} "
              f"fallback={int(fallback.sum())} count_mean={float(count.float().mean()):.1f} "
              f"total={IX_STATS['rays']} fallback_total={IX_STATS['fallback']}", flush=True)
    L = o.new_zeros(o.shape[0], 3)
    ok = ~fallback
    if bool(ok.any()):
        pos = ok.nonzero(as_tuple=True)[0]
        oo, dd, ii, mm = o[ok], d[ok], idx[ok], mask[ok]
        for st in range(0, oo.shape[0], cfg.chunk_size):
            en = min(st + cfg.chunk_size, oo.shape[0])
            L[pos[st:en]] = _query_chunk_gathered(env, oo[st:en], dd[st:en],
                                                  ii[st:en], mm[st:en], None, cfg)
    if bool(fallback.any()):
        L[fallback] = query(env, o[fallback], d[fallback], cfg=cfg)
    return L
