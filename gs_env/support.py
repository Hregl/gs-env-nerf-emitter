"""Support-surface tests used to decide which Gaussians a ray can see.

PTIR's ``ellipsoidsmesh`` is *not* an analytic ellipsoid: Mitsuba builds a
12-vertex regular icosahedron around each Gaussian.  Measured from the real
backend (Mitsuba 3.7.0, ``cuda_ad_rgb``):

* circumradius ``R = 3.775277 * scale``
* inradius  ``r = 3.000000 * scale``  (faces tangent to the 3-sigma ellipsoid)
* a ray whose origin is inside the icosahedron reports **no hit**
  (backface culling), so each Gaussian contributes at most once per ray.

Two support modes are provided:

``"icosphere"``
    Exact circumscribed icosahedron (20 half-spaces).  Matches the backend's
    candidate set bit-for-bit up to float precision.

``"sigma3"``
    Analytic 3-sigma ellipsoid.  This is the natural radiance-field choice and
    is contained in the icosahedron; it admits slightly fewer candidates near
    grazing corners (max density there is ``exp(-4.5) ~= 0.011``).
"""
from __future__ import annotations

import math

import torch

PHI = (1.0 + math.sqrt(5.0)) / 2.0
# Inradius / circumradius of a regular icosahedron.
INRADIUS_RATIO = math.sqrt(3.0) * (3.0 + math.sqrt(5.0)) / 12.0 / (0.25 * math.sqrt(10.0 + 2.0 * math.sqrt(5.0)))
# Measured from the backend's generated mesh (float32, ~1e-4 absolute).
# 3 / INRADIUS_RATIO = 3.775228 differs by 1.3e-5 relative; the backend value
# is used so that candidate sets match.
SUPPORT_RADIUS = 3.775277
SIGMA3_RADIUS = 3.0


def icosahedron_vertices(radius: float = SUPPORT_RADIUS, dtype=torch.float64) -> torch.Tensor:
    """12 vertices of the circumscribed icosahedron, in scale units.

    Orientation matches the backend: poles on +-y, one pentagonal ring at
    ``y = -R/sqrt(5)`` (angles 36 + 72k deg) and one at ``y = +R/sqrt(5)``
    (angles 0 + 72k deg).
    """
    ring_r = radius * math.sqrt(4.0 / 5.0)
    y_ring = radius / math.sqrt(5.0)
    verts = [(0.0, -radius, 0.0), (0.0, radius, 0.0)]
    for k in range(5):
        a = math.radians(36.0 + 72.0 * k)
        verts.append((ring_r * math.cos(a), -y_ring, ring_r * math.sin(a)))
    for k in range(5):
        a = math.radians(72.0 * k)
        verts.append((ring_r * math.cos(a), y_ring, ring_r * math.sin(a)))
    return torch.tensor(verts, dtype=dtype)


def icosahedron_planes(radius: float = SUPPORT_RADIUS, dtype=torch.float64):
    """Return ``(normals (20, 3), h)`` of the 20 face planes ``n . x <= h``."""
    v = icosahedron_vertices(radius, dtype)
    # Edge length of the icosahedron.
    edge = (v[2] - v[0]).norm()
    faces = []
    n = v.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if (torch.dist(v[i], v[j]) - edge).abs() < 1e-6 * edge and \
                   (torch.dist(v[i], v[k]) - edge).abs() < 1e-6 * edge and \
                   (torch.dist(v[j], v[k]) - edge).abs() < 1e-6 * edge:
                    faces.append((i, j, k))
    if len(faces) != 20:
        raise RuntimeError(f"expected 20 faces, found {len(faces)}")
    normals = torch.stack([
        torch.nn.functional.normalize(torch.cross(v[j] - v[i], v[k] - v[i], dim=0), dim=0)
        for i, j, k in faces
    ])
    # All three vertices of a face lie on the plane; average for stability.
    h = torch.stack([
        (v[list(f)] @ normals[fi]).mean()
        for fi, f in enumerate(faces)
    ])
    # Outward orientation: the polytope contains the origin, so n . x = +h.
    sign = torch.sign(h)
    normals = normals * sign[:, None]
    h = h * sign
    if not torch.allclose(h, h[0].expand_as(h), atol=1e-6):
        raise RuntimeError("icosahedron face planes are inconsistent")
    return normals, h[0]


class SupportSurface:
    """Precomputed support geometry (shared by all Gaussians)."""

    _cache: dict = {}

    def __new__(cls, mode: str = "icosphere", dtype=torch.float64):
        key = (mode, str(dtype))
        if key not in cls._cache:
            obj = super().__new__(cls)
            obj._init(mode, dtype)
            cls._cache[key] = obj
        return cls._cache[key]

    def __init__(self, mode: str = "icosphere", dtype=torch.float64):
        # Construction happens in __new__ so that identical surfaces are shared.
        pass

    def _init(self, mode: str, dtype) -> None:
        if mode not in ("icosphere", "sigma3"):
            raise ValueError(f"unknown support mode {mode!r}")
        self.mode = mode
        self.dtype = dtype
        if mode == "icosphere":
            self.normals, self.h = icosahedron_planes(dtype=dtype)
        else:
            self.normals = None
            self.h = None

    @property
    def cull_radius(self) -> float:
        return SUPPORT_RADIUS if self.mode == "icosphere" else SIGMA3_RADIUS

    def hit(self, o_l: torch.Tensor, d_l: torch.Tensor):
        """Ray/support intersection in local (scale-normalised) coordinates.

        Args:
            o_l: ``(M, N, 3)`` local ray origins ``R^T (o - c) / s``.
            d_l: ``(M, N, 3)`` local ray directions ``R^T d / s``.

        Returns:
            ``(t_hit (M, N), valid (M, N))``; ``t_hit`` is +inf where invalid.
        """
        if self.mode == "sigma3":
            return self._hit_sigma3(o_l, d_l)
        return self._hit_icosphere(o_l, d_l)

    # ------------------------------------------------------------- internals
    def _hit_sigma3(self, o_l, d_l):
        a = (d_l * d_l).sum(-1)
        b = (o_l * d_l).sum(-1)
        c = (o_l * o_l).sum(-1) - SIGMA3_RADIUS ** 2
        disc = b * b - a * c
        valid = (disc > 0.0) & (a > 0.0)
        sq = torch.sqrt(torch.clamp(disc, min=0.0))
        t = (-b - sq) / torch.clamp(a, min=1e-30)
        # Origin inside (c < 0) => entry root is behind the ray; the backend
        # reports no hit in that case, so mirror it.
        valid = valid & (c > 0.0) & (t > 0.0)
        t = torch.where(valid, t, torch.full_like(t, float("inf")))
        return t, valid

    def _hit_icosphere(self, o_l, d_l):
        n = self.normals.to(dtype=o_l.dtype, device=o_l.device)   # (F, 3)
        h = self.h.to(dtype=o_l.dtype, device=o_l.device)

        no = torch.einsum("fi,mni->mnf", n, o_l)
        nd = torch.einsum("fi,mni->mnf", n, d_l)

        # Origin must be strictly outside the polytope.
        origin_outside = (no > h).any(dim=-1)

        denom_in = torch.where(nd < 0.0, nd, torch.full_like(nd, -1e-30))
        t_in = (h - no) / denom_in
        t_enter = torch.where(nd < 0.0, t_in, torch.full_like(t_in, -float("inf"))).max(dim=-1).values

        denom_out = torch.where(nd > 0.0, nd, torch.full_like(nd, 1e-30))
        t_out = (h - no) / denom_out
        t_exit = torch.where(nd > 0.0, t_out, torch.full_like(t_out, float("inf"))).min(dim=-1).values

        valid = origin_outside & (t_enter <= t_exit) & (t_enter > 0.0)
        t = torch.where(valid, t_enter, torch.full_like(t_enter, float("inf")))
        return t, valid
