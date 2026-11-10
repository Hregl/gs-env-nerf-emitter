"""Shading-layer sanity: BSDF estimators against constant environments."""
import math

import pytest
import torch

from gs_env.shading import (camera_rays, cosine_hemisphere, intersect_plane,
                            intersect_sphere, shade_diffuse, shade_ggx)

DTYPE = torch.float64


class ConstantEmitter:
    def __init__(self, value, dtype=DTYPE):
        self.value = torch.tensor(value, dtype=dtype)

    def eval_surface(self, points, wi, offset=0.0, return_aux=False):
        return self.value.expand(points.shape[0], 3).clone()


def test_cosine_hemisphere_is_upward_and_normalised():
    n = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE).expand(4, 3).clone()
    wi = cosine_hemisphere(n, 64, seed=0)
    assert wi.shape == (4, 64, 3)
    assert ((wi * n[:, None, :]).sum(-1) >= -1e-12).all()
    assert torch.allclose(wi.norm(dim=-1), torch.ones(4, 64, dtype=DTYPE), atol=1e-12)


def test_diffuse_constant_environment():
    """Cosine sampling makes the estimator exactly albedo * L_e."""
    em = ConstantEmitter([0.5, 0.4, 0.3])
    p = torch.zeros(10, 3, dtype=DTYPE)
    n = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE).expand(10, 3).clone()
    albedo = torch.tensor([0.8, 0.6, 0.4], dtype=DTYPE)
    L = shade_diffuse(em, p, n, albedo, n_samples=16)
    torch.testing.assert_close(L, (albedo * em.value).expand_as(L), rtol=1e-12, atol=1e-12)


def test_ggx_white_furnace_bounds():
    """Single-scattering GGX must lose energy but stay positive."""
    em = ConstantEmitter([1.0, 1.0, 1.0])
    p = torch.zeros(8, 3, dtype=DTYPE)
    n = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE).expand(8, 3).clone()
    wo = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE).expand(8, 3).clone()
    albedo = torch.ones(3, dtype=DTYPE)
    for rough in (0.2, 0.5, 0.9):
        L = shade_ggx(em, p, n, wo, albedo, rough, 1.0,
                      n_samples=256, seed=1)
        assert (L >= 0).all()
        assert (L <= 1.0 + 1e-6).all(), (rough, L)
        # Not degenerate: a mirror-ish surface should reflect most of it.
        assert L.mean() > 0.3, (rough, L)


def test_plane_intersection():
    o = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 2.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=DTYPE)
    t, p, n, valid = intersect_plane(o, d, 0.0)
    assert valid.tolist() == [True, False]
    assert t[0].item() == pytest.approx(1.0)
    assert p[0].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert n[0].tolist() == pytest.approx([0.0, 0.0, 1.0])


def test_sphere_intersection():
    o = torch.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, -2.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=DTYPE)
    t, p, n, valid = intersect_sphere(o, d, torch.zeros(3, dtype=DTYPE), 0.5)
    assert valid.tolist() == [True, False]
    assert p[0, 2].item() == pytest.approx(-0.5)
    assert n[0, 2].item() == pytest.approx(-1.0)


def test_camera_rays_geometry():
    o, d, uv = camera_rays([0, 0, -1], [0, 0, 0], [0, 1, 0], 8, 8, 45.0)
    assert o.shape == (64, 3) and d.shape == (64, 3)
    assert torch.allclose(d.norm(dim=-1), torch.ones(64, dtype=DTYPE), atol=1e-12)
    # The central ray points along +z.
    centre = (uv.abs().sum(-1)).argmin()
    assert d[centre, 2].item() > 0.9
