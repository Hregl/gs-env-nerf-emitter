"""P2: gradient correctness.

The central question is not "do the Gaussian parameters get non-zero grads"
but "does AD predict how the incident radiance changes when the query point
moves", because that is the term that has to reach the SDF.

Everything here uses float64 and configurations away from support boundaries
unless the test is explicitly about boundaries.
"""
import math

import pytest
import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.testing import axial_rays

DTYPE = torch.float64


def _fd(fn, x, eps=1e-6):
    """Central finite difference of a scalar-output fn at x (same shape)."""
    g = torch.zeros_like(x)
    flat = x.reshape(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + eps
        fp = fn().item()
        flat[i] = old - eps
        fm = fn().item()
        flat[i] = old
        g.reshape(-1)[i] = (fp - fm) / (2 * eps)
    return g


def _loss(env, o, d, cfg=None):
    return query(env, o, d, cfg=cfg or QueryConfig(max_depth=8)).sum()


def test_ray_origin_gradient_matches_fd():
    """The near-field term: moving the shading point changes incident light."""
    env = GaussianEnv.single(scale=(0.15, 0.15, 0.15), opacity=0.7,
                             sh_dc=(0.4, -0.2, 0.1), degree=0, dtype=DTYPE)
    o = torch.tensor([[0.06, -0.03, -1.0]], dtype=DTYPE, requires_grad=True)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)

    loss = _loss(env, o, d)
    (g_ad,) = torch.autograd.grad(loss, o)

    def f():
        return _loss(env, o.detach(), d)

    g_fd = _fd(f, o.detach())
    assert g_ad.abs().max() > 1e-4, "gradient vanished"
    torch.testing.assert_close(g_ad, g_fd, rtol=1e-4, atol=1e-7)


def test_ray_direction_gradient_matches_fd():
    env = GaussianEnv.single(scale=(0.15, 0.15, 0.15), opacity=0.7,
                             sh_dc=(0.4, -0.2, 0.1), degree=0, dtype=DTYPE)
    o = torch.tensor([[0.0, 0.0, -1.0]], dtype=DTYPE)
    d = torch.tensor([[0.08, -0.05, 1.0]], dtype=DTYPE, requires_grad=True)

    loss = _loss(env, o, d)
    (g_ad,) = torch.autograd.grad(loss, d)

    def f():
        return _loss(env, o, d.detach())

    g_fd = _fd(f, d.detach())
    assert g_ad.abs().max() > 1e-4
    torch.testing.assert_close(g_ad, g_fd, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("field", ["centers", "scales", "quats", "opacities", "sh"])
def test_gaussian_parameter_gradients_match_fd(field):
    env = GaussianEnv(
        centers=torch.tensor([[0.05, -0.02, 0.0]], dtype=DTYPE),
        scales=torch.tensor([[0.2, 0.12, 0.18]], dtype=DTYPE),
        quats=torch.nn.functional.normalize(
            torch.tensor([[0.1, 0.2, 0.05, 0.97]], dtype=DTYPE), dim=-1),
        opacities=torch.tensor([0.6], dtype=DTYPE),
        sh=torch.tensor([[[0.3, -0.1, 0.2]] + [[0.0, 0.0, 0.0]] * 15], dtype=DTYPE),
    )
    o = torch.tensor([[0.02, 0.01, -1.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)

    param = getattr(env, field).clone().requires_grad_(True)
    env_g = GaussianEnv(
        centers=param if field == "centers" else env.centers,
        scales=param if field == "scales" else env.scales,
        quats=param if field == "quats" else env.quats,
        opacities=param if field == "opacities" else env.opacities,
        sh=param if field == "sh" else env.sh,
    )
    loss = _loss(env_g, o, d)
    (g_ad,) = torch.autograd.grad(loss, param)

    def f():
        env_f = GaussianEnv(
            centers=param.detach() if field == "centers" else env.centers,
            scales=param.detach() if field == "scales" else env.scales,
            quats=param.detach() if field == "quats" else env.quats,
            opacities=param.detach() if field == "opacities" else env.opacities,
            sh=param.detach() if field == "sh" else env.sh,
        )
        return _loss(env_f, o, d)

    g_fd = _fd(f, param.detach())
    assert g_ad.abs().max() > 1e-5, f"{field} gradient vanished"
    torch.testing.assert_close(g_ad, g_fd, rtol=2e-4, atol=1e-7)


def test_multi_gaussian_parameter_gradients():
    """Overlapping Gaussians: the chain through beta must be right too."""
    env = GaussianEnv(
        centers=torch.tensor([[0, 0, -0.4], [0, 0, 0.4]], dtype=DTYPE),
        scales=torch.full((2, 3), 0.35, dtype=DTYPE),
        quats=torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=DTYPE),
        opacities=torch.tensor([0.5, 0.4], dtype=DTYPE),
        sh=torch.tensor([[[0.2, 0, 0]] + [[0, 0, 0]] * 15,
                         [[0, 0.3, 0]] + [[0, 0, 0]] * 15], dtype=DTYPE),
    )
    o = torch.tensor([[0.05, 0.0, -2.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    p = env.opacities.clone().requires_grad_(True)
    env_g = GaussianEnv(env.centers, env.scales, env.quats, p, env.sh)
    (g_ad,) = torch.autograd.grad(_loss(env_g, o, d), p)

    def f():
        return _loss(GaussianEnv(env.centers, env.scales, env.quats,
                                 p.detach(), env.sh), o, d)

    torch.testing.assert_close(g_ad, _fd(f, p.detach()), rtol=2e-4, atol=1e-7)


def test_forward_mode_matches_reverse_mode():
    env = GaussianEnv.single(scale=(0.15, 0.15, 0.15), opacity=0.7,
                             sh_dc=(0.4, -0.2, 0.1), degree=0, dtype=DTYPE)
    o = torch.tensor([[0.06, -0.03, -1.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    tangent = torch.tensor([[1.0, 0.5, 0.0]], dtype=DTYPE)

    def f(o_):
        return query(env, o_, d, cfg=QueryConfig(max_depth=8)).sum()

    _, jvp = torch.func.jvp(f, (o,), (tangent,))
    o_req = o.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(f(o_req), o_req)
    assert float(jvp) == pytest.approx(float((g * tangent).sum()), rel=1e-8)


def test_detach_ray_reproduces_ptir_behaviour():
    env = GaussianEnv.single(scale=(0.15, 0.15, 0.15), opacity=0.7, dtype=DTYPE)
    o = torch.tensor([[0.06, 0.0, -1.0]], dtype=DTYPE, requires_grad=True)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    loss = query(env, o, d, cfg=QueryConfig(detach_ray=True)).sum()
    # PTIR's `dr.detach(ray)` removes the ray from the graph entirely.
    assert not loss.requires_grad


def test_gradient_reaches_env_parameters():
    env = GaussianEnv.single(scale=(0.15, 0.15, 0.15), opacity=0.7, dtype=DTYPE)
    env.requires_grad_(True)
    o = torch.tensor([[0.06, 0.0, -1.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    query(env, o, d).sum().backward()
    assert env.centers.grad is not None and env.centers.grad.abs().max() > 0
    assert env.opacities.grad is not None and env.opacities.grad.abs().max() > 0
    assert env.sh.grad is not None and env.sh.grad.abs().max() > 0


def test_support_boundary_is_not_differentiable():
    """Document the discontinuity instead of pretending it is smooth.

    Locate the support boundary by bisection, then show that a 1e-6 move flips
    the candidate set.  Per-ray AD cannot represent that; image-level
    integration is the right place to handle it.
    """
    env = GaussianEnv.single(scale=(0.1, 0.1, 0.1), opacity=0.5, degree=0, dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)

    def hits(x):
        o = torch.tensor([[x, 0.0, -1.0]], dtype=DTYPE)
        return query(env, o, d).sum().item() > 0.0

    lo, hi = 0.0, 0.6
    assert hits(lo) and not hits(hi)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if hits(mid):
            lo = mid
        else:
            hi = mid
    assert hits(lo - 1e-6) and not hits(hi + 1e-6)


def test_image_level_gradient_through_many_rays():
    """Average over a ray fan: AD and FD agree away from a measure-zero set."""
    env = GaussianEnv.single(scale=(0.2, 0.2, 0.2), opacity=0.8,
                             sh_dc=(0.3, 0.1, -0.1), degree=0, dtype=DTYPE)
    xs = torch.linspace(-0.3, 0.3, 41, dtype=DTYPE)
    ys = torch.linspace(-0.3, 0.3, 41, dtype=DTYPE)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    o = torch.stack([gx.reshape(-1), gy.reshape(-1),
                     torch.full((gx.numel(),), -1.0, dtype=DTYPE)], dim=-1)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE).expand_as(o)

    shift = torch.tensor([[1e-3, 0.0, 0.0]], dtype=DTYPE)
    o_req = o.clone().requires_grad_(True)
    loss = query(env, o_req, d).mean()
    (g_ad,) = torch.autograd.grad(loss, o_req)

    def mean_L(o_):
        return query(env, o_, d).mean()

    fd = (mean_L(o + shift) - mean_L(o - shift)) / 2e-3
    assert float(g_ad.mean()) == pytest.approx(float(fd.mean()), rel=2e-2)
