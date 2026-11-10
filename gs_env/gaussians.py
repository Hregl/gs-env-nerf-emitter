"""Gaussian environment parameterisation.

Conventions (verified against PTIR-Mitsuba):

* quaternion layout is ``(x, y, z, w)``.  PTIR's ``GaussianModel`` stores the
  3DGS ``(w, x, y, z)`` layout and does ``torch.roll(..., shifts=-1, dims=1)``
  before handing it to Mitsuba, so the backend always sees ``(x, y, z, w)``.
  ``quat_to_matrix`` reproduces ``dr.quat_to_matrix(q, size=3)``.
* ``scales`` are the Gaussian standard deviations (already exp-activated in
  PTIR's model).  The density is ``exp(-0.5 * sum((q/s)**2))``.
* ``opacities`` are in ``(0, 1)`` (already sigmoid-activated in PTIR's model).
* ``sh`` is ``(N, K, 3)`` with ``K = (degree+1)**2``; PTIR stores it flattened
  as ``(N, 3K)`` with channel-major layout ``[coeff0_rgb, coeff1_rgb, ...]``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """``(N, 4)`` unit quaternions in ``(x, y, z, w)`` -> ``(N, 3, 3)`` rotations.

    Matches ``dr.quat_to_matrix(q, size=3)`` from Dr.Jit 1.1.0.
    """
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w

    one = torch.ones_like(xx)
    two = torch.full_like(xx, 2.0)
    m = torch.stack([
        one - two * (yy + zz), two * (xy - zw),       two * (xz + yw),
        two * (xy + zw),       one - two * (xx + zz), two * (yz - xw),
        two * (xz - yw),       two * (yz + xw),       one - two * (xx + yy),
    ], dim=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def normalize_quat(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / (torch.linalg.norm(q, dim=-1, keepdim=True) + eps)


@dataclass
class GaussianEnv:
    """A set of anisotropic Gaussians with SH radiance."""

    centers: torch.Tensor      # (N, 3)
    scales: torch.Tensor       # (N, 3) > 0
    quats: torch.Tensor        # (N, 4) (x, y, z, w), unit
    opacities: torch.Tensor    # (N,) in (0, 1)
    sh: torch.Tensor           # (N, K, 3)

    def __post_init__(self) -> None:
        n = self.centers.shape[0]
        if self.centers.ndim != 2 or self.centers.shape[1] != 3:
            raise ValueError(f"centers must be (N, 3), got {tuple(self.centers.shape)}")
        if self.scales.shape != (n, 3):
            raise ValueError(f"scales must be {(n, 3)}, got {tuple(self.scales.shape)}")
        if self.quats.shape != (n, 4):
            raise ValueError(f"quats must be {(n, 4)}, got {tuple(self.quats.shape)}")
        if self.opacities.shape != (n,):
            raise ValueError(f"opacities must be {(n,)}, got {tuple(self.opacities.shape)}")
        if self.sh.ndim != 3 or self.sh.shape[0] != n or self.sh.shape[2] != 3:
            raise ValueError(f"sh must be (N, K, 3), got {tuple(self.sh.shape)}")
        k = self.sh.shape[1]
        deg = int(round(k ** 0.5)) - 1
        if (deg + 1) ** 2 != k:
            raise ValueError(f"sh K={k} is not a valid SH band count")

    # ------------------------------------------------------------------ utils
    @property
    def degree(self) -> int:
        return int(round(self.sh.shape[1] ** 0.5)) - 1

    def __len__(self) -> int:
        return self.centers.shape[0]

    def to(self, device=None, dtype=None) -> "GaussianEnv":
        return GaussianEnv(
            centers=self.centers.to(device=device, dtype=dtype),
            scales=self.scales.to(device=device, dtype=dtype),
            quats=self.quats.to(device=device, dtype=dtype),
            opacities=self.opacities.to(device=device, dtype=dtype),
            sh=self.sh.to(device=device, dtype=dtype),
        )

    def detach(self) -> "GaussianEnv":
        return replace(
            self,
            centers=self.centers.detach(),
            scales=self.scales.detach(),
            quats=self.quats.detach(),
            opacities=self.opacities.detach(),
            sh=self.sh.detach(),
        )

    def requires_grad_(self, flag: bool = True,
                       fields=("centers", "scales", "quats", "opacities", "sh")
                       ) -> "GaussianEnv":
        for name in fields:
            getattr(self, name).requires_grad_(flag)
        return self

    def index(self, idx) -> "GaussianEnv":
        return GaussianEnv(
            centers=self.centers[idx],
            scales=self.scales[idx],
            quats=self.quats[idx],
            opacities=self.opacities[idx],
            sh=self.sh[idx],
        )

    def subset(self, mask: torch.Tensor) -> "GaussianEnv":
        return self.index(mask)

    # ----------------------------------------------------------- constructors
    @classmethod
    def single(cls, center=(0.0, 0.0, 0.0), scale=(0.1, 0.1, 0.1),
               quat=(0.0, 0.0, 0.0, 1.0), opacity=0.5, sh_dc=(0.0, 0.0, 0.0),
               degree: int = 0, dtype=torch.float64) -> "GaussianEnv":
        n = 1
        k = (degree + 1) ** 2
        sh = torch.zeros(n, k, 3, dtype=dtype)
        sh[0, 0] = torch.tensor(sh_dc, dtype=dtype)
        return cls(
            centers=torch.tensor([center], dtype=dtype),
            scales=torch.tensor([scale], dtype=dtype),
            quats=torch.tensor([quat], dtype=dtype),
            opacities=torch.tensor([opacity], dtype=dtype),
            sh=sh,
        )

    def sh_flat(self) -> torch.Tensor:
        """``(N, K, 3)`` -> ``(N, 3K)``, the layout ``ellipsoidsmesh`` expects."""
        return self.sh.reshape(self.sh.shape[0], -1)

    @staticmethod
    def from_flat(centers, scales, quats, opacities, sh_flat, degree: int = 3
                  ) -> "GaussianEnv":
        n = centers.shape[0]
        k = (degree + 1) ** 2
        return GaussianEnv(
            centers=centers, scales=scales, quats=quats, opacities=opacities,
            sh=sh_flat.reshape(n, k, 3),
        )


def transform_env(env: GaussianEnv, transform: Optional[torch.Tensor] = None,
                  translation: Optional[torch.Tensor] = None) -> GaussianEnv:
    """Rigid-transform a Gaussian set.

    ``transform`` is ``(3, 3)`` (world = R @ local + t).  Scales and SH are
    rotated: SH degree > 0 is only approximately rotation-equivariant this way,
    so this helper is meant for *placing* an environment, not for rotating an
    already-fit radiance field.
    """
    if transform is None:
        transform = torch.eye(3, dtype=env.centers.dtype, device=env.centers.device)
    if translation is None:
        translation = torch.zeros(3, dtype=env.centers.dtype, device=env.centers.device)

    centers = env.centers @ transform.T + translation
    rot = quat_to_matrix(env.quats)                 # (N, 3, 3)
    new_rot = transform @ rot                       # (N, 3, 3)
    quats = matrix_to_quat(new_rot)
    return replace(env, centers=centers, quats=quats)


def matrix_to_quat(m: torch.Tensor) -> torch.Tensor:
    """``(N, 3, 3)`` rotation matrices -> ``(N, 4)`` quaternions ``(x, y, z, w)``."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]

    trace = m00 + m11 + m22
    q = torch.zeros(m.shape[:-2] + (4,), dtype=m.dtype, device=m.device)

    # Shepperd's method, branch-free via where().
    s = torch.sqrt(torch.clamp(trace + 1.0, min=0.0)) * 2.0
    q_w = 0.25 * s
    q_x = (m21 - m12) / s
    q_y = (m02 - m20) / s
    q_z = (m10 - m01) / s

    s1 = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=0.0)) * 2.0
    w1, x1 = (m21 - m12) / s1, 0.25 * s1
    y1, z1 = (m01 + m10) / s1, (m02 + m20) / s1

    s2 = torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22, min=0.0)) * 2.0
    w2, x2 = (m02 - m20) / s2, (m01 + m10) / s2
    y2, z2 = 0.25 * s2, (m12 + m21) / s2

    s3 = torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11, min=0.0)) * 2.0
    w3, x3 = (m10 - m01) / s3, (m02 + m20) / s3
    y3, z3 = (m12 + m21) / s3, 0.25 * s3

    c0 = trace > 0.0
    c1 = (~c0) & (m00 > m11) & (m00 > m22)
    c2 = (~c0) & (~c1) & (m11 > m22)

    q[..., 3] = torch.where(c0, q_w, torch.where(c1, w1, torch.where(c2, w2, w3)))
    q[..., 0] = torch.where(c0, q_x, torch.where(c1, x1, torch.where(c2, x2, x3)))
    q[..., 1] = torch.where(c0, q_y, torch.where(c1, y1, torch.where(c2, y2, y3)))
    q[..., 2] = torch.where(c0, q_z, torch.where(c1, z1, torch.where(c2, z2, z3)))
    return normalize_quat(q)
