"""Target-region exclusion (the NeRF-emitter ``outside_only`` equivalent)."""
import pytest
import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.emitter import GSEmitter, TargetRegion

DTYPE = torch.float64


def _env():
    # 0: inside the region, 1: centred outside but its support crosses the
    # boundary, 2: clearly outside.
    return GaussianEnv(
        centers=torch.tensor([[0.0, 0.0, 0.0], [0.55, 0.0, 0.0], [2.0, 0.0, 0.0]],
                             dtype=DTYPE),
        scales=torch.tensor([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]],
                            dtype=DTYPE),
        quats=torch.tensor([[0, 0, 0, 1]] * 3, dtype=DTYPE),
        opacities=torch.tensor([0.9, 0.9, 0.9], dtype=DTYPE),
        sh=torch.zeros(3, 1, 3, dtype=DTYPE),
    )


def test_center_vs_support_exclusion():
    region = TargetRegion.aabb([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], dtype=DTYPE)
    center = GSEmitter(_env(), region, exclusion="center")
    support = GSEmitter(_env(), region, exclusion="support")
    none = GSEmitter(_env(), region, exclusion="none")

    assert none.culled_count() == 0
    assert center.culled_count() == 1          # only the centred-inside one
    assert support.culled_count() == 2         # also the crossing one
    assert center.keep_mask.tolist() == [False, True, True]
    assert support.keep_mask.tolist() == [False, False, True]


def test_crossing_gaussian_leaks_with_center_only():
    """The failure mode the plan warns about: light from inside the target."""
    region = TargetRegion.aabb([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], dtype=DTYPE)
    env = GaussianEnv(
        centers=torch.tensor([[0.0, 0.0, 0.0], [0.55, 0.0, 0.0]], dtype=DTYPE),
        scales=torch.full((2, 3), 0.1, dtype=DTYPE),
        quats=torch.tensor([[0, 0, 0, 1]] * 2, dtype=DTYPE),
        opacities=torch.tensor([0.9, 0.9], dtype=DTYPE),
        sh=torch.zeros(2, 1, 3, dtype=DTYPE),
    )
    o = torch.tensor([[0.0, 0.0, 0.0]], dtype=DTYPE)
    d = torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE)

    center = GSEmitter(env, region, exclusion="center",
                       start_outside_region=False)
    support = GSEmitter(env, region, exclusion="support",
                        start_outside_region=False)
    L_center = center.eval_ray(o, d)[0, 0].item()
    L_support = support.eval_ray(o, d)[0, 0].item()
    assert L_center > 0.0
    assert L_support == pytest.approx(0.0)


def test_aabb_exit_distance():
    region = TargetRegion.aabb([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], dtype=DTYPE)
    o = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=DTYPE)
    d = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=DTYPE)
    t = region.exit_distance(o, d)
    assert t[0].item() == pytest.approx(0.5)
    assert t[1].item() == pytest.approx(0.0)      # starts outside


def test_sphere_exit_distance():
    region = TargetRegion.sphere([0.0, 0.0, 0.0], 0.5, dtype=DTYPE)
    o = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=DTYPE)
    d = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=DTYPE)
    t = region.exit_distance(o, d)
    assert t[0].item() == pytest.approx(0.5)
    assert t[1].item() == pytest.approx(0.0)


def test_eval_surface_matches_eval_ray():
    region = TargetRegion.aabb([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], dtype=DTYPE)
    em = GSEmitter(_env(), region, exclusion="support",
                   cfg=QueryConfig(max_depth=4))
    p = torch.tensor([[0.0, 0.0, 0.0]], dtype=DTYPE)
    wi = torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE)
    L_surface = em.eval_surface(p, wi, offset=0.0)

    t_near = region.exit_distance(p, wi)
    # eval_surface shifts the origin, matching NeRFEmitter's __o = o + near*v.
    L_ray = query(em.visible_env, p + t_near[:, None] * wi, wi,
                  cfg=QueryConfig(max_depth=4))
    torch.testing.assert_close(L_surface, L_ray, rtol=1e-12, atol=1e-12)


def test_t_near_shift_conserves_radiance_along_the_ray():
    """Radiance is conserved along a ray in a non-absorbing medium.

    The peak-response model evaluates the density at the closest-approach
    point, which does not depend on where along the ray the origin sits, so
    ``dL/dt = 0`` away from candidate-set changes.  The near-field signal is
    therefore carried by the *lateral* origin gradient, not the along-ray one.
    """
    env = GaussianEnv.single(center=(0.0, 0.5, 0.0), scale=(0.2, 0.2, 0.2),
                             opacity=0.7, sh_dc=(0.3, 0.0, 0.0), degree=0,
                             dtype=DTYPE)
    em = GSEmitter(env, None, exclusion="none", cfg=QueryConfig(max_depth=4))
    o = torch.tensor([[0.0, 0.0, -1.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)

    L0 = em.eval_ray(o, d, t_near=torch.tensor([0.0], dtype=DTYPE))
    L1 = em.eval_ray(o, d, t_near=torch.tensor([0.2], dtype=DTYPE))
    torch.testing.assert_close(L0, L1, rtol=1e-12, atol=1e-12)

    t = torch.tensor([0.1], dtype=DTYPE, requires_grad=True)
    L = em.eval_ray(o, d, t_near=t).sum()
    (g_t,) = torch.autograd.grad(L, t)
    assert abs(float(g_t[0])) < 1e-12

    # The lateral gradient is the one that matters.
    o_req = o.clone().requires_grad_(True)
    (g_o,) = torch.autograd.grad(em.eval_ray(o_req, d).sum(), o_req)
    assert abs(float(g_o[0, 1])) > 1e-3


def test_surface_gradient_flows_to_point():
    """dL/dp is the term that has to reach the SDF."""
    region = TargetRegion.aabb([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], dtype=DTYPE)
    em = GSEmitter(_env(), region, exclusion="support",
                   cfg=QueryConfig(max_depth=4), start_outside_region=False)
    p = torch.tensor([[0.0, 0.02, 0.0]], dtype=DTYPE, requires_grad=True)
    wi = torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE)
    L = em.eval_surface(p, wi).sum()
    (g,) = torch.autograd.grad(L, p)
    assert g.abs().max() > 1e-6

    eps = 1e-6
    def f(p_):
        return em.eval_surface(p_, wi).sum()
    fd = (f(p.detach() + torch.tensor([[0, eps, 0]], dtype=DTYPE))
          - f(p.detach() - torch.tensor([[0, eps, 0]], dtype=DTYPE))) / (2 * eps)
    torch.testing.assert_close(g[0, 1], fd, rtol=1e-3, atol=1e-9)
