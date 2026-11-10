"""P1: forward-query correctness.

Two independent checks:

* against :mod:`gs_env.reference` (a separate slow implementation),
* against the real PTIR/Mitsuba backend (``tests/test_p1_backend.py``).

Everything here uses the same compositing model by construction; the point is
to prove the implementation of that model is right, not that the model is
physically correct.
"""
import math

import pytest
import torch

from gs_env import GaussianEnv, QueryConfig, query, reference_query
from gs_env.testing import axial_rays, random_env, random_rays

DTYPE = torch.float64


def _both(env, o, d, **kw):
    ours = query(env, o, d, cfg=QueryConfig(**kw))
    ref = reference_query(env, o.numpy(), d.numpy(), **kw)
    return ours.numpy(), ref


@pytest.mark.parametrize("support", ["icosphere", "sigma3"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_scenes_match_reference(support, seed):
    env = random_env(n=10, seed=seed)
    o, d = random_rays(m=80, seed=seed)
    ours, ref = _both(env, o, d, max_depth=16, support=support)
    err = abs(ours - ref) / max(abs(ref).max(), 1e-6)
    assert err.max() < 1e-10, err.max()


def test_quaternion_and_anisotropy():
    env = GaussianEnv(
        centers=torch.tensor([[0.0, 0.0, 0.0]], dtype=DTYPE),
        scales=torch.tensor([[0.3, 0.1, 0.05]], dtype=DTYPE),
        quats=torch.tensor([[0.3, 0.5, 0.2, 0.78]], dtype=DTYPE),
        opacities=torch.tensor([0.8], dtype=DTYPE),
        sh=torch.zeros(1, 16, 3, dtype=DTYPE),
    )
    env = GaussianEnv(env.centers, env.scales,
                      env.quats / env.quats.norm(dim=-1, keepdim=True),
                      env.opacities, env.sh)
    o, d = random_rays(m=50, seed=7)
    for support in ("icosphere", "sigma3"):
        ours, ref = _both(env, o, d, support=support, max_depth=4)
        err = abs(ours - ref) / max(abs(ref).max(), 1e-6)
        assert err.max() < 1e-10


@pytest.mark.parametrize("offset", [0.0, 0.3, 0.2999, 0.3001, 1.0, 10.0])
def test_edge_offsets(offset):
    """Through the centre, just inside/outside the support, a clean miss."""
    env = GaussianEnv.single(scale=(0.1, 0.1, 0.1), opacity=0.5, dtype=DTYPE)
    o, d = axial_rays([offset])
    ours, ref = _both(env, o, d, max_depth=4)
    assert abs(ours - ref).max() < 1e-12


def test_origin_inside_support_is_a_miss():
    """The backend culls rays that start inside the support volume."""
    env = GaussianEnv.single(scale=(0.1, 0.1, 0.1), opacity=0.5, dtype=DTYPE)
    o = torch.tensor([[0.0, 0.0, 0.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    for support in ("icosphere", "sigma3"):
        L = query(env, o, d, cfg=QueryConfig(support=support))
        assert torch.equal(L, torch.zeros(1, 3, dtype=DTYPE))


def test_input_order_invariance():
    env = random_env(n=12, seed=3)
    o, d = random_rays(m=40, seed=3)
    base = query(env, o, d, cfg=QueryConfig(max_depth=16))

    perm = torch.tensor([7, 0, 11, 3, 1, 9, 2, 10, 4, 8, 6, 5])
    shuffled = env.index(perm)
    permuted = query(shuffled, o, d, cfg=QueryConfig(max_depth=16))
    torch.testing.assert_close(base, permuted, rtol=1e-12, atol=1e-12)


def test_hdr_is_not_clipped():
    for value in (0.1, 1.0, 10.0, 100.0):
        env = GaussianEnv.single(opacity=0.5, sh_dc=(value, value, value),
                                 degree=0, dtype=DTYPE)
        o, d = axial_rays([0.0])
        L = query(env, o, d, cfg=QueryConfig(srgb_primitives=False))
        expected = 0.25 + 0.5 * 0.28209479177387814 * value
        assert L[0, 0].item() == pytest.approx(expected, rel=1e-12)
        if value >= 10.0:
            assert L[0, 0].item() > 1.0


def test_max_depth_semantics():
    """PTIR's loop checks depth *after* accumulating: max_depth=0 still does 1."""
    env = GaussianEnv(
        centers=torch.tensor([[0, 0, -0.5], [0, 0, 0.5]], dtype=DTYPE),
        scales=torch.full((2, 3), 0.3, dtype=DTYPE),
        quats=torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=DTYPE),
        opacities=torch.tensor([0.5, 0.5], dtype=DTYPE),
        sh=torch.zeros(2, 1, 3, dtype=DTYPE),
    )
    o, d = axial_rays([0.0], z=-2.0)
    one = query(env, o, d, cfg=QueryConfig(max_depth=1))[0, 0].item()
    zero = query(env, o, d, cfg=QueryConfig(max_depth=0))[0, 0].item()
    two = query(env, o, d, cfg=QueryConfig(max_depth=2))[0, 0].item()
    assert zero == pytest.approx(one, rel=1e-14)
    assert two > one
    assert two == pytest.approx(0.5 * 0.5 + 0.5 * 0.5 * 0.5, rel=1e-12)


def test_transmittance_cutoff():
    n = 40
    centers = torch.stack([
        torch.zeros(n, dtype=DTYPE),
        torch.zeros(n, dtype=DTYPE),
        torch.linspace(-1.0, -1.0 + 0.05 * (n - 1), n, dtype=DTYPE),
    ], dim=-1)
    env = GaussianEnv(
        centers=centers,
        scales=torch.full((n, 3), 0.1, dtype=DTYPE),
        quats=torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=DTYPE).expand(n, 4).contiguous(),
        opacities=torch.full((n,), 0.3, dtype=DTYPE),
        sh=torch.zeros(n, 1, 3, dtype=DTYPE),
    )
    o, d = axial_rays([0.0], z=-3.0)
    L = query(env, o, d, cfg=QueryConfig(max_depth=64))[0, 0].item()
    # beta = 0.7^k, stop once beta <= 0.01 -> 13 contributions
    k = next(i for i in range(1, n + 1) if 0.7 ** i <= 0.01)
    assert L == pytest.approx(0.5 * (1 - 0.7 ** k), rel=1e-12)


def test_t_near_skips_front_gaussian():
    env = GaussianEnv(
        centers=torch.tensor([[0, 0, -0.5], [0, 0, 0.5]], dtype=DTYPE),
        scales=torch.full((2, 3), 0.3, dtype=DTYPE),
        quats=torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=DTYPE),
        opacities=torch.tensor([0.5, 0.5], dtype=DTYPE),
        sh=torch.zeros(2, 1, 3, dtype=DTYPE),
    )
    o, d = axial_rays([0.0], z=-2.0)
    full = query(env, o, d, cfg=QueryConfig(max_depth=4))[0, 0].item()
    clipped = query(env, o, d, t_near=torch.tensor([1.0], dtype=DTYPE),
                    cfg=QueryConfig(max_depth=4))[0, 0].item()
    assert clipped == pytest.approx(0.25, rel=1e-12)
    assert full > clipped


def test_srgb_flag_applies_after_compositing():
    env = GaussianEnv.single(opacity=0.5, sh_dc=(0, 0, 0), degree=0, dtype=DTYPE)
    o, d = axial_rays([0.0])
    lin = query(env, o, d, cfg=QueryConfig(srgb_primitives=False))[0, 0].item()
    srgb = query(env, o, d, cfg=QueryConfig(srgb_primitives=True))[0, 0].item()
    expected = ((lin + 0.055) / 1.055) ** 2.4
    assert srgb == pytest.approx(expected, rel=1e-12)


def test_sh_degree_zero_matches_constant_emission():
    for degree in (0, 1, 2, 3):
        env = GaussianEnv.single(opacity=0.5, degree=degree, dtype=DTYPE)
        o, d = axial_rays([0.0])
        L = query(env, o, d, cfg=QueryConfig(max_depth=2))
        assert L[0, 0].item() == pytest.approx(0.25, rel=1e-12)
