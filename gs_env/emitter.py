"""NeRF-Emitter-style interface on top of the Gaussian query.

``diff-sdf``'s ``NeRFEmitter`` exposes

    L_i(x, w) = NeRF(x + t_near * w, w)

where ``t_near`` skips the target's bounding volume, and the environment is
queried along a ray from the shading point.  This module provides the same
boundary for a 3DGS environment, plus the target-region exclusion that the
original gets from ``bounding_box`` / ``outside_only`` / ``skip_distance``.

Three exclusion modes are provided because "drop Gaussians whose centre is
inside the target" is not enough -- a Gaussian centred just outside can still
deposit radiance inside:

``"none"``
    keep everything (baseline).
``"center"``
    drop Gaussians whose centre lies inside the region.
``"support"``
    drop Gaussians whose support volume intersects the region (conservative,
    rotation-invariant bound ``dist(c, region) < R_support * max(scale)``).
    This is the default.

``clip`` (``start_outside_region=True``) additionally sets ``t_near`` to the
distance at which the ray leaves the region, mirroring the NeRF emitter's
``outside_only`` behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from .gaussians import GaussianEnv
from .query import QueryConfig, QueryAux, query
from .support import SUPPORT_RADIUS


@dataclass
class TargetRegion:
    """Axis-aligned box or sphere in world space."""

    kind: str = "aabb"
    lo: Optional[torch.Tensor] = None
    hi: Optional[torch.Tensor] = None
    center: Optional[torch.Tensor] = None
    radius: Optional[float] = None

    @classmethod
    def aabb(cls, lo, hi, dtype=torch.float64) -> "TargetRegion":
        return cls(kind="aabb", lo=torch.as_tensor(lo, dtype=dtype),
                   hi=torch.as_tensor(hi, dtype=dtype))

    @classmethod
    def sphere(cls, center, radius: float, dtype=torch.float64) -> "TargetRegion":
        return cls(kind="sphere", center=torch.as_tensor(center, dtype=dtype),
                   radius=float(radius))

    # ------------------------------------------------------------------ tests
    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Euclidean distance from each point to the region (0 inside)."""
        if self.kind == "aabb":
            lo = self.lo.to(points)
            hi = self.hi.to(points)
            outside = torch.clamp(torch.maximum(lo - points, points - hi), min=0.0)
            return outside.norm(dim=-1)
        d = (points - self.center.to(points)).norm(dim=-1) - self.radius
        return torch.clamp(d, min=0.0)

    def contains(self, points: torch.Tensor) -> torch.Tensor:
        if self.kind == "aabb":
            lo = self.lo.to(points)
            hi = self.hi.to(points)
            return ((points >= lo) & (points <= hi)).all(dim=-1)
        return (points - self.center.to(points)).norm(dim=-1) <= self.radius

    def exit_distance(self, origin: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """``t`` at which a ray leaves the region; 0 if it starts outside.

        ``origin``/``direction`` are ``(M, 3)``.  Directions need not be unit.
        """
        if self.kind == "aabb":
            lo = self.lo.to(origin)
            hi = self.hi.to(origin)
            inside = ((origin >= lo) & (origin <= hi)).all(dim=-1)
            d = direction
            safe_d = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
            t1 = (lo - origin) / safe_d
            t2 = (hi - origin) / safe_d
            t_hi = torch.maximum(t1, t2)
            t_exit = t_hi.min(dim=-1).values
            return torch.where(inside, torch.clamp(t_exit, min=0.0),
                               torch.zeros_like(t_exit))

        oc = origin - self.center.to(origin)
        a = (direction * direction).sum(-1)
        b = 2.0 * (oc * direction).sum(-1)
        c = (oc * oc).sum(-1) - self.radius ** 2
        inside = c < 0.0
        disc = b * b - 4.0 * a * c
        sq = torch.sqrt(torch.clamp(disc, min=0.0))
        t_exit = (-b + sq) / (2.0 * torch.clamp(a, min=1e-30))
        return torch.where(inside & (disc > 0) & (a > 0),
                           torch.clamp(t_exit, min=0.0), torch.zeros_like(t_exit))


class GSEmitter:
    """Queryable Gaussian environment with target-region exclusion."""

    def __init__(self, env: GaussianEnv, region: Optional[TargetRegion] = None,
                 exclusion: str = "support", cfg: Optional[QueryConfig] = None,
                 start_outside_region: bool = True):
        if exclusion not in ("none", "center", "support"):
            raise ValueError(f"unknown exclusion mode {exclusion!r}")
        self.env = env
        self.region = region
        self.exclusion = exclusion
        self.cfg = cfg or QueryConfig()
        self.start_outside_region = start_outside_region
        self.keep_mask = self._compute_keep_mask()
        self.visible_env = env.index(self.keep_mask) if exclusion != "none" else env

    # ------------------------------------------------------------- exclusion
    def _compute_keep_mask(self) -> torch.Tensor:
        n = len(self.env)
        if self.region is None or self.exclusion == "none":
            return torch.ones(n, dtype=torch.bool, device=self.env.centers.device)

        dist = self.region.distance(self.env.centers)
        if self.exclusion == "center":
            return dist > 0.0

        # Conservative support test: the support volume of Gaussian g reaches
        # at most R_support * max(scale_g) from its centre.
        reach = SUPPORT_RADIUS * self.env.scales.max(dim=-1).values
        return dist >= reach

    # ----------------------------------------------------------------- query
    def eval_ray(self, origins: torch.Tensor, dirs: torch.Tensor,
                 t_near: Optional[torch.Tensor] = None,
                 return_aux: bool = False):
        """Incident radiance ``L_i(o + t_near d, d)``.

        Mirrors ``NeRFEmitter.eval_nerf_ray(o, v, near)``: ``t_near`` is an
        **origin shift**, not a mask, so ``dL/dt_near = dL/do . d`` flows
        through autograd.  When ``t_near`` is derived from the region it also
        carries its own dependence on ``o`` and ``d``.
        """
        if t_near is None and self.region is not None and self.start_outside_region:
            t_near = self.region.exit_distance(origins, dirs)
        if t_near is not None:
            origins = origins + t_near[:, None] * dirs
        return query(self.visible_env, origins, dirs,
                     cfg=self.cfg, return_aux=return_aux)

    # diff-sdf naming
    eval_nerf_ray = eval_ray

    def eval_surface(self, points: torch.Tensor, wi: torch.Tensor,
                     offset: float = 1e-4,
                     return_aux: bool = False):
        """Incident radiance at surface points from directions ``wi``.

        ``wi`` points *away* from the surface, toward the environment (the
        convention used by ``si.wi`` in Mitsuba and by the BSDF integrator).
        """
        wi = wi / torch.clamp(wi.norm(dim=-1, keepdim=True), min=1e-12)
        t_near = torch.zeros(points.shape[0], dtype=points.dtype,
                             device=points.device)
        if self.region is not None and self.start_outside_region:
            t_near = t_near + self.region.exit_distance(points, wi)
        origins = points + (t_near + offset)[:, None] * wi
        return query(self.visible_env, origins, wi,
                     cfg=self.cfg, return_aux=return_aux)

    # ---------------------------------------------------------------- stats
    def culled_count(self) -> int:
        return int((~self.keep_mask).sum())

    def culled_fraction(self) -> float:
        return float((~self.keep_mask).float().mean()) if len(self.env) else 0.0

    def summary(self) -> dict:
        return {
            "n_total": len(self.env),
            "n_kept": len(self.visible_env),
            "exclusion": self.exclusion,
            "region": None if self.region is None else self.region.kind,
        }
