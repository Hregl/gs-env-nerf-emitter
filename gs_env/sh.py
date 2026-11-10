"""Spherical-harmonic color, matching PTIR-Mitsuba / 3DGS conventions.

Verified against ``drjit.sh_eval`` (the exact function called by
``integrators/volprim_rf.py``) and against the 3DGS ``computeColorFromSH``
ordering.  Basis order:

    [C0,
     -C1 y,  C1 z, -C1 x,
     C2[0] xy, C2[1] yz, C2[2] (2zz-xx-yy), C2[3] xz, C2[4] (xx-yy),
     C3[0] y(3xx-yy), C3[1] xyz, C3[2] y(4zz-xx-yy), C3[3] z(2zz-3xx-3yy),
     C3[4] x(4zz-xx-yy), C3[5] z(xx-yy), C3[6] x(xx-3yy)]

The emitted colour is ``0.5 + sum_i c_i * basis_i`` (PTIR's ``+0.5`` offset,
same as 3DGS), clamped to >= 0.
"""
from __future__ import annotations

import torch

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def sh_basis(dirs: torch.Tensor, degree: int = 3) -> torch.Tensor:
    """Evaluate real SH basis functions.

    Args:
        dirs: ``(..., 3)`` unit directions, pointing from the query point
            *toward* the Gaussian (same convention as PTIR's ``ray.d``).
        degree: 0..3.

    Returns:
        ``(..., (degree+1)**2)`` basis values.
    """
    if degree < 0 or degree > 3:
        raise ValueError(f"degree must be in [0, 3], got {degree}")

    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    out = [torch.full_like(x, SH_C0)]
    if degree >= 1:
        out += [-SH_C1 * y, SH_C1 * z, -SH_C1 * x]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        out += [
            SH_C2[0] * xy,
            SH_C2[1] * yz,
            SH_C2[2] * (2.0 * zz - xx - yy),
            SH_C2[3] * xz,
            SH_C2[4] * (xx - yy),
        ]
    if degree >= 3:
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        out += [
            SH_C3[0] * y * (3.0 * xx - yy),
            SH_C3[1] * xy * z,
            SH_C3[2] * y * (4.0 * zz - xx - yy),
            SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            SH_C3[4] * x * (4.0 * zz - xx - yy),
            SH_C3[5] * z * (xx - yy),
            SH_C3[6] * x * (xx - 3.0 * yy),
        ]
    return torch.stack(out, dim=-1)


def sh_color_from_basis(coeffs: torch.Tensor, basis: torch.Tensor,
                        offset: float = 0.5) -> torch.Tensor:
    """Combine SH coefficients with precomputed basis values.

    Args:
        coeffs: ``(..., K, 3)`` SH coefficients.
        basis: ``(..., K)`` basis values (broadcastable against ``coeffs``).
        offset: PTIR/3DGS ``+0.5`` DC offset.

    Returns:
        ``(..., 3)`` colour, clamped to >= 0 (PTIR uses ``maximum(x + 0.5, 0)``).
    """
    color = offset + torch.einsum("...k,...kc->...c", basis, coeffs)
    return torch.clamp(color, min=0.0)


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    """Exact sRGB EOTF (piecewise), the standard formulation.

    Note: Mitsuba 3.7's ``mi.math.srgb_to_linear`` matches this to ~1e-6 on
    [0, 1] but extrapolates differently (and non-monotonically, even negative)
    above 1.  PTIR applies it to the *accumulated* radiance, so
    ``srgb_primitives=True`` is only meaningful for LDR values.  Use linear
    radiance for any HDR validation.
    """
    return torch.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4,
    )
