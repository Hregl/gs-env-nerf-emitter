"""Shared helpers for tests and experiments (not part of the query path)."""
from __future__ import annotations

import math

import torch

from .gaussians import GaussianEnv


def random_env(n: int = 8, seed: int = 0, degree: int = 3,
               extent: float = 1.0, scale_range=(0.05, 0.3),
               opacity_range=(0.05, 0.95), sh_scale: float = 0.5,
               dtype=torch.float64) -> GaussianEnv:
    g = torch.Generator().manual_seed(seed)
    centers = (torch.rand(n, 3, generator=g, dtype=dtype) * 2 - 1) * extent
    scales = torch.rand(n, 3, generator=g, dtype=dtype)
    scales = scales * (scale_range[1] - scale_range[0]) + scale_range[0]
    quats = torch.randn(n, 4, generator=g, dtype=dtype)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    opacities = torch.rand(n, generator=g, dtype=dtype)
    opacities = opacities * (opacity_range[1] - opacity_range[0]) + opacity_range[0]
    k = (degree + 1) ** 2
    sh = torch.randn(n, k, 3, generator=g, dtype=dtype) * sh_scale
    return GaussianEnv(centers, scales, quats, opacities, sh)


def random_rays(m: int, seed: int = 0, extent: float = 2.0,
                dtype=torch.float64):
    g = torch.Generator().manual_seed(seed + 1000)
    origins = (torch.rand(m, 3, generator=g, dtype=dtype) * 2 - 1) * extent
    dirs = torch.randn(m, 3, generator=g, dtype=dtype)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    return origins, dirs


def axial_rays(offsets, z: float = -1.0, dtype=torch.float64):
    b = torch.as_tensor(offsets, dtype=dtype)
    o = torch.stack([b, torch.zeros_like(b), torch.full_like(b, z)], dim=-1)
    d = torch.tensor([0.0, 0.0, 1.0], dtype=dtype).expand_as(o)
    return o, d


def rel_error(a, b, floor: float = 1e-3):
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    return (a - b).abs() / torch.clamp(b.abs(), min=floor)
