"""Independent, deliberately slow reference implementation.

Written as a separate code path from :mod:`gs_env.query` so that agreement is
evidence and not a shared-bug artefact:

* explicit per-ray / per-Gaussian Python loops (float64 NumPy),
* support surfaces tested with Moeller-Trumbore **triangle** intersection
  (the production path uses the equivalent 20 half-space formulation),
* its own quaternion and SH code.

The compositing model is the same by construction -- that is what P1 checks.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import numpy as np
import torch

from .gaussians import GaussianEnv
from .support import SUPPORT_RADIUS, SIGMA3_RADIUS, icosahedron_vertices


# --------------------------------------------------------------------- basics
def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _sh_basis(d: np.ndarray, degree: int) -> np.ndarray:
    x, y, z = d
    out = [0.28209479177387814]
    if degree >= 1:
        c1 = 0.4886025119029199
        out += [-c1 * y, c1 * z, -c1 * x]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        out += [
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2 * zz - xx - yy),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (xx - yy),
        ]
    if degree >= 3:
        xx, yy, zz = x * x, y * y, z * z
        out += [
            -0.5900435899266435 * y * (3 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * zz - xx - yy),
            0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
            -0.4570457994644658 * x * (4 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3 * yy),
        ]
    return np.asarray(out[: (degree + 1) ** 2])


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------- support
def _ico_faces() -> list:
    v = icosahedron_vertices(SUPPORT_RADIUS, dtype=torch.float64).numpy()
    edge = float(np.linalg.norm(v[2] - v[0]))
    faces = []
    for i in range(12):
        for j in range(i + 1, 12):
            for k in range(j + 1, 12):
                if (abs(np.linalg.norm(v[i] - v[j]) - edge) < 1e-9 * edge
                        and abs(np.linalg.norm(v[i] - v[k]) - edge) < 1e-9 * edge
                        and abs(np.linalg.norm(v[j] - v[k]) - edge) < 1e-9 * edge):
                    # Orient outward so signed solid angles are consistent.
                    n = np.cross(v[j] - v[i], v[k] - v[i])
                    if np.dot(n, (v[i] + v[j] + v[k]) / 3.0) < 0.0:
                        j, k = k, j
                    faces.append((i, j, k))
    return faces


_ICO_V = icosahedron_vertices(SUPPORT_RADIUS, dtype=torch.float64).numpy()
_ICO_F = _ico_faces()


def _ray_triangle(o, d, a, b, c) -> float:
    """Moeller-Trumbore without back-face culling; smallest t > 0 else inf."""
    e1, e2 = b - a, c - a
    pvec = np.cross(d, e2)
    det = np.dot(e1, pvec)
    if abs(det) <= 1e-14:         # parallel
        return math.inf
    inv = 1.0 / det
    tvec = o - a
    u = np.dot(tvec, pvec) * inv
    if u < 0.0 or u > 1.0:
        return math.inf
    qvec = np.cross(tvec, e1)
    v = np.dot(d, qvec) * inv
    if v < 0.0 or u + v > 1.0:
        return math.inf
    t = np.dot(e2, qvec) * inv
    return t if t > 0.0 else math.inf


def _inside_icosahedron(o) -> bool:
    """Van Oosterom-Strackee solid angle: 4*pi inside, 0 outside."""
    total = 0.0
    for i, j, k in _ICO_F:
        a, b, c = _ICO_V[i] - o, _ICO_V[j] - o, _ICO_V[k] - o
        la, lb, lc = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
        num = float(np.dot(a, np.cross(b, c)))
        den = (la * lb * lc + float(np.dot(a, b)) * lc
               + float(np.dot(b, c)) * la + float(np.dot(c, a)) * lb)
        total += 2.0 * math.atan2(num, den)
    return abs(total) > 2.0 * math.pi


def _support_hit(o_l, d_l, mode: str) -> float:
    if mode == "sigma3":
        a = float(np.dot(d_l, d_l))
        b = float(np.dot(o_l, d_l))
        c = float(np.dot(o_l, o_l)) - SIGMA3_RADIUS ** 2
        disc = b * b - a * c
        if disc <= 0.0 or c <= 0.0:
            return math.inf
        t = (-b - math.sqrt(disc)) / a
        return t if t > 0.0 else math.inf

    # The backend reports no hit when the origin is inside the support volume.
    if _inside_icosahedron(o_l):
        return math.inf

    best = math.inf
    for i, j, k in _ICO_F:
        t = _ray_triangle(o_l, d_l, _ICO_V[i], _ICO_V[j], _ICO_V[k])
        if t < best:
            best = t
    return best


# --------------------------------------------------------------------- query
def reference_query(env: GaussianEnv, origins, dirs, t_near=None,
                    max_depth: int = 64, transmittance_cutoff: float = 0.01,
                    support: str = "icosphere", srgb_primitives: bool = False,
                    sh_offset: float = 0.5, alpha_clamp: float = 0.9999,
                    normalize_dirs: bool = True) -> np.ndarray:
    """Return ``(M, 3)`` radiance computed one ray at a time."""
    centers = env.centers.detach().cpu().numpy().astype(np.float64)
    scales = env.scales.detach().cpu().numpy().astype(np.float64)
    quats = env.quats.detach().cpu().numpy().astype(np.float64)
    opacities = env.opacities.detach().cpu().numpy().astype(np.float64)
    sh = env.sh.detach().cpu().numpy().astype(np.float64)

    o_all = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    d_all = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    if normalize_dirs:
        d_all = d_all / np.maximum(np.linalg.norm(d_all, axis=1, keepdims=True), 1e-12)
    tn = None if t_near is None else np.asarray(t_near, dtype=np.float64).reshape(-1)

    rots = [_quat_to_matrix(q) for q in quats]
    degree = env.degree
    steps = centers.shape[0] if max_depth < 0 else max(1, max_depth)
    out = np.zeros((o_all.shape[0], 3), dtype=np.float64)

    for r in range(o_all.shape[0]):
        o, d = o_all[r], d_all[r]
        near = -math.inf if tn is None else tn[r]

        hits: list[Tuple[float, int]] = []
        for g in range(centers.shape[0]):
            R = rots[g]
            o_l = (R.T @ (o - centers[g])) / scales[g]
            d_l = (R.T @ d) / scales[g]
            t = _support_hit(o_l, d_l, support)
            if math.isfinite(t) and t > near:
                hits.append((t, g))
        hits.sort(key=lambda x: (x[0], x[1]))

        basis = _sh_basis(d, degree)
        L = np.zeros(3)
        beta = 1.0
        for k, (_t, g) in enumerate(hits[:steps]):
            R = rots[g]
            o_l = (R.T @ (o - centers[g])) / scales[g]
            d_l = (R.T @ d) / scales[g]
            t_peak = -float(np.dot(o_l, d_l)) / float(np.dot(d_l, d_l))
            p_l = o_l + t_peak * d_l
            density = math.exp(-0.5 * float(np.dot(p_l, p_l)))
            alpha = min(opacities[g] * density, alpha_clamp)
            emission = np.maximum(sh_offset + sh[g].T @ basis, 0.0)
            L += beta * alpha * emission
            beta *= (1.0 - alpha)
            if beta <= transmittance_cutoff:
                break

        if srgb_primitives:
            L = _srgb_to_linear(L)
        out[r] = L

    return out
