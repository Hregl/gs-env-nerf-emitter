"""Minimal differentiable shading on top of the Gaussian environment query.

Geometry is analytic (plane / sphere) so that the only thing under test is the
environment query and the BSDF.  The estimator is deliberately simple: a fixed
set of importance samples shared across iterations, so gradients are
deterministic and finite differences are meaningful.

Conventions follow Mitsuba: ``n`` is the surface normal, ``wo`` points away from
the surface toward the viewer, ``wi`` points away from the surface toward the
environment.
"""
from __future__ import annotations

import math
from typing import Optional

import torch


# ------------------------------------------------------------------ sampling
def build_frame(n: torch.Tensor):
    """Orthonormal frame around ``n`` (``(M, 3)``): returns (t, b, n)."""
    up = torch.where(n[..., 2:3].abs() < 0.999,
                     torch.tensor([0.0, 0.0, 1.0], dtype=n.dtype, device=n.device),
                     torch.tensor([1.0, 0.0, 0.0], dtype=n.dtype, device=n.device))
    t = torch.cross(up.expand_as(n), n, dim=-1)
    t = t / torch.clamp(t.norm(dim=-1, keepdim=True), min=1e-12)
    b = torch.cross(n, t, dim=-1)
    return t, b, n


def cosine_hemisphere(n: torch.Tensor, n_samples: int, seed: int = 0):
    """``(M, N, 3)`` cosine-weighted directions around ``n``."""
    m = n.shape[0]
    g = torch.Generator(device=n.device).manual_seed(seed)
    u1 = torch.rand(m, n_samples, generator=g, dtype=n.dtype, device=n.device)
    u2 = torch.rand(m, n_samples, generator=g, dtype=n.dtype, device=n.device)
    r = torch.sqrt(u1)
    phi = 2.0 * math.pi * u2
    local = torch.stack([r * torch.cos(phi), r * torch.sin(phi),
                         torch.sqrt(torch.clamp(1.0 - u1, min=0.0))], dim=-1)
    t, b, nn = build_frame(n)
    return (local[..., 0:1] * t[:, None, :] + local[..., 1:2] * b[:, None, :]
            + local[..., 2:3] * nn[:, None, :])


# ---------------------------------------------------------------------- BSDF
def fresnel_schlick(cos_theta: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
    return f0 + (1.0 - f0) * (1.0 - cos_theta).clamp(min=0.0) ** 5


def sample_ggx(n, wo, roughness, u1, u2):
    """Sample the GGX half-vector and return ``(h, wi, pdf_h, pdf_wi)``."""
    roughness = torch.as_tensor(roughness, dtype=n.dtype, device=n.device)
    a = torch.clamp(roughness, min=1e-3) ** 2
    phi = 2.0 * math.pi * u2
    cos_theta = torch.sqrt((1.0 - u1) / (1.0 + (a * a - 1.0) * u1))
    sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta ** 2, min=0.0))
    h_local = torch.stack([sin_theta * torch.cos(phi),
                           sin_theta * torch.sin(phi), cos_theta], dim=-1)
    t, b, nn = build_frame(n)
    h = (h_local[..., 0:1] * t[:, None, :] + h_local[..., 1:2] * b[:, None, :]
         + h_local[..., 2:3] * nn[:, None, :])
    wi = 2.0 * (wo[:, None, :] * h).sum(-1, keepdim=True) * h - wo[:, None, :]

    cos_h = torch.clamp((h * nn[:, None, :]).sum(-1), min=1e-6)
    denom = cos_h ** 2 * (a * a - 1.0) + 1.0
    d = a * a / (math.pi * denom ** 2)
    pdf_h = d * cos_h
    pdf_wi = pdf_h / torch.clamp(4.0 * (wo[:, None, :] * h).sum(-1).abs(), min=1e-8)
    return h, wi, pdf_h, pdf_wi


def eval_ggx(n, wo, wi, albedo, roughness, metallic):
    """Cook-Torrance GGX, single-scattering, isotropic.

    ``albedo`` is ``(3,)`` or ``(M, 3)``; ``metallic`` and ``roughness`` are
    scalars.  Returns ``(M, N, 3)``.
    """
    dtype, device = n.dtype, n.device
    albedo = torch.as_tensor(albedo, dtype=dtype, device=device)
    albedo = albedo[None, None, :] if albedo.ndim == 1 else albedo[:, None, :]
    metallic = torch.as_tensor(metallic, dtype=dtype, device=device)
    roughness = torch.as_tensor(roughness, dtype=dtype, device=device)

    h = wo[:, None, :] + wi
    h = h / torch.clamp(h.norm(dim=-1, keepdim=True), min=1e-8)
    cos_o = torch.clamp((wo[:, None, :] * n[:, None, :]).sum(-1), min=1e-6)
    cos_i = torch.clamp((wi * n[:, None, :]).sum(-1), min=0.0)
    cos_h = torch.clamp((h * n[:, None, :]).sum(-1), min=1e-6)

    a = torch.clamp(roughness, min=1e-3) ** 2
    denom = cos_h ** 2 * (a * a - 1.0) + 1.0
    D = a * a / (math.pi * denom ** 2)

    def smith_g1(cos_x):
        return 2.0 * cos_x / (cos_x + torch.sqrt(a * a + (1.0 - a * a) * cos_x ** 2))

    G = smith_g1(cos_o) * smith_g1(cos_i)

    f0 = 0.04 * (1.0 - metallic) + albedo * metallic
    F = fresnel_schlick((wo[:, None, :] * h).sum(-1).clamp(min=0.0)[..., None], f0)
    spec = (D * G)[..., None] * F / torch.clamp(4.0 * cos_o * cos_i, min=1e-8)[..., None]
    diffuse = albedo * (1.0 - metallic) / math.pi
    return (diffuse + spec) * cos_i[..., None]


# ------------------------------------------------------------------- shading
def shade_diffuse(emitter, p, n, albedo, n_samples=32, seed=0):
    """``L_o = albedo * mean(L_i)`` under cosine-weighted sampling."""
    wi = cosine_hemisphere(n, n_samples, seed)              # (M, N, 3)
    m, s, _ = wi.shape
    L_i = emitter.eval_surface(p.repeat_interleave(s, dim=0),
                               wi.reshape(-1, 3))
    L_i = L_i.reshape(m, s, 3)
    return albedo * L_i.mean(dim=1)


def shade_ggx(emitter, p, n, wo, albedo, roughness, metallic,
              n_samples=32, seed=0):
    m = p.shape[0]
    g = torch.Generator(device=p.device).manual_seed(seed)
    u1 = torch.rand(m, n_samples, generator=g, dtype=p.dtype, device=p.device)
    u2 = torch.rand(m, n_samples, generator=g, dtype=p.dtype, device=p.device)
    h, wi, _pdf_h, pdf_wi = sample_ggx(n, wo, roughness, u1, u2)

    valid = (wi * n[:, None, :]).sum(-1) > 0.0
    L_i = emitter.eval_surface(p.repeat_interleave(n_samples, dim=0),
                               wi.reshape(-1, 3)).reshape(m, n_samples, 3)
    f = eval_ggx(n, wo, wi, albedo, roughness, metallic)
    contrib = torch.where(valid[..., None], f / torch.clamp(pdf_wi, min=1e-8)[..., None] * L_i,
                          torch.zeros_like(L_i))
    return contrib.mean(dim=1)


# ------------------------------------------------------------------ geometry
def camera_rays(origin, look_at, up, width, height, fov_deg, dtype=torch.float64):
    """Pinhole rays through a ``width x height`` grid.  Returns (o, d, uv)."""
    origin = torch.as_tensor(origin, dtype=dtype)
    look_at = torch.as_tensor(look_at, dtype=dtype)
    up = torch.as_tensor(up, dtype=dtype)

    forward = (look_at - origin)
    forward = forward / forward.norm()
    right = torch.cross(forward, up, dim=0)
    right = right / right.norm()
    up2 = torch.cross(right, forward, dim=0)

    half = math.tan(math.radians(fov_deg) * 0.5)
    xs = torch.linspace(-half, half, width, dtype=dtype)
    ys = torch.linspace(-half, half, height, dtype=dtype)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    aspect = width / height
    dirs = (gx.reshape(-1, 1) * aspect * right
            + gy.reshape(-1, 1) * up2
            + forward)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    o = origin.expand_as(dirs)
    uv = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    return o, dirs, uv


def intersect_plane(origins, dirs, height):
    """Plane ``z = height`` with normal ``+z``.  Returns (t, p, n, valid)."""
    dz = dirs[:, 2]
    valid = dz.abs() > 1e-9
    t = (height - origins[:, 2]) / torch.where(valid, dz, torch.ones_like(dz))
    valid = valid & (t > 0)
    p = origins + t[:, None] * dirs
    n = torch.zeros_like(p)
    n[:, 2] = 1.0
    return t, p, n, valid


def intersect_sphere(origins, dirs, center, radius):
    """Sphere intersection; returns (t, p, n, valid)."""
    oc = origins - center
    a = (dirs * dirs).sum(-1)
    b = 2.0 * (oc * dirs).sum(-1)
    c = (oc * oc).sum(-1) - radius ** 2
    disc = b * b - 4.0 * a * c
    valid = disc > 0
    sq = torch.sqrt(torch.clamp(disc, min=0.0))
    t = (-b - sq) / (2.0 * torch.clamp(a, min=1e-30))
    valid = valid & (t > 0)
    p = origins + t[:, None] * dirs
    radius = torch.as_tensor(radius, dtype=p.dtype, device=p.device)
    n = (p - center) / torch.clamp(radius, min=1e-12)
    return t, p, n, valid
