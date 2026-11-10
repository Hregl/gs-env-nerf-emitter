"""P1: parity with the real PTIR/Mitsuba ``volprim_rf`` backend.

Requires Mitsuba 3.7.0 + the PTIR-Mitsuba checkout (see ``gs_env.mitsuba_oracle``).
The backend runs in float32, so tolerances are ~1e-4 relative rather than 1e-12.
"""
import numpy as np
import pytest
import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.testing import axial_rays, random_env, random_rays

DTYPE = torch.float64


@pytest.fixture(scope="module")
def oracle_mod():
    return pytest.importorskip("gs_env.mitsuba_oracle")


def _compare(env, o, d, support="icosphere", max_depth=16, srgb=False,
             rtol=1e-3, atol=1e-6):
    from gs_env.mitsuba_oracle import MitsubaOracle
    ours = query(env, o, d, cfg=QueryConfig(support=support, max_depth=max_depth,
                                            srgb_primitives=srgb)).numpy()
    mi = MitsubaOracle(env, max_depth=max_depth, srgb_primitives=srgb).trace(
        o.numpy(), d.numpy())
    denom = np.maximum(np.abs(mi), atol)
    rel = np.abs(ours - mi) / denom
    return rel, ours, mi


def test_single_gaussian_axial(oracle_mod):
    env = GaussianEnv.single(opacity=0.5, degree=0, dtype=DTYPE)
    o, d = axial_rays([0.0, 0.05, 0.1, 0.2, 0.3, 0.35])
    rel, ours, mi = _compare(env, o, d, max_depth=4)
    assert rel.max() < 1e-5, rel.max()
    np.testing.assert_allclose(ours, mi, rtol=1e-5, atol=1e-7)


def test_random_scene_parity(oracle_mod):
    env = random_env(n=10, seed=4, degree=3)
    o, d = random_rays(m=120, seed=4)
    rel, ours, mi = _compare(env, o, d, max_depth=16)
    assert rel.max() < 1e-3, rel.max()
    # Most rays should be non-trivial.
    assert (np.abs(mi).max(axis=1) > 1e-4).mean() > 0.15


def test_anisotropic_rotated_parity(oracle_mod):
    env = GaussianEnv(
        centers=torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.1, -0.2]], dtype=DTYPE),
        scales=torch.tensor([[0.3, 0.1, 0.05], [0.15, 0.15, 0.3]], dtype=DTYPE),
        quats=torch.nn.functional.normalize(
            torch.tensor([[0.3, 0.5, 0.2, 0.78], [-0.2, 0.1, 0.6, 0.77]], dtype=DTYPE), dim=-1),
        opacities=torch.tensor([0.8, 0.4], dtype=DTYPE),
        sh=torch.randn(2, 16, 3, dtype=DTYPE) * 0.4,
    )
    o, d = random_rays(m=80, seed=11)
    rel, ours, mi = _compare(env, o, d, max_depth=8)
    assert rel.max() < 1e-3, rel.max()


def test_sh_direction_dependence(oracle_mod):
    """A strongly directional SH must be queried at the same direction."""
    env = GaussianEnv(
        centers=torch.zeros(1, 3, dtype=DTYPE),
        scales=torch.full((1, 3), 0.2, dtype=DTYPE),
        quats=torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=DTYPE),
        opacities=torch.tensor([0.9], dtype=DTYPE),
        sh=torch.zeros(1, 16, 3, dtype=DTYPE),
    )
    env.sh[0, 1] = torch.tensor([1.0, -0.5, 0.25], dtype=DTYPE)   # -C1*y term
    env.sh[0, 2] = torch.tensor([0.3, 0.6, -0.2], dtype=DTYPE)    #  C1*z term
    o = torch.tensor([[0.0, 0.0, -1.0]], dtype=DTYPE).expand(9, 3).clone()
    d = torch.tensor([
        [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.6, 0.8, 0.0],
        [0.0, 0.6, 0.8], [0.6, 0.0, 0.8], [0.577, 0.577, 0.577],
    ], dtype=DTYPE)
    d = torch.nn.functional.normalize(d, dim=-1)
    rel, ours, mi = _compare(env, o, d, max_depth=4)
    assert rel.max() < 1e-3, rel.max()


def test_max_depth_matches_backend(oracle_mod):
    env = GaussianEnv(
        centers=torch.tensor([[0, 0, -0.5], [0, 0, 0.5]], dtype=DTYPE),
        scales=torch.full((2, 3), 0.3, dtype=DTYPE),
        quats=torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=DTYPE),
        opacities=torch.tensor([0.5, 0.5], dtype=DTYPE),
        sh=torch.zeros(2, 1, 3, dtype=DTYPE),
    )
    o, d = axial_rays([0.0], z=-2.0)
    for md in (0, 1, 2, 8):
        rel, ours, mi = _compare(env, o, d, max_depth=md)
        assert rel.max() < 1e-5, (md, rel.max())
        assert ours[0, 0] == pytest.approx(mi[0, 0], rel=1e-5)


def test_hdr_matches_backend(oracle_mod):
    for value in (0.1, 1.0, 10.0, 100.0):
        env = GaussianEnv.single(opacity=0.5, sh_dc=(value, value, value),
                                 degree=0, dtype=DTYPE)
        o, d = axial_rays([0.0])
        rel, ours, mi = _compare(env, o, d, max_depth=4)
        assert rel.max() < 1e-5, (value, rel.max())
        if value >= 10.0:
            assert mi[0, 0] > 1.0


def test_srgb_flag_matches_backend_on_ldr(oracle_mod):
    env = GaussianEnv.single(opacity=0.5, sh_dc=(0, 0, 0), degree=0, dtype=DTYPE)
    o, d = axial_rays([0.0])
    rel, ours, mi = _compare(env, o, d, max_depth=4, srgb=True, rtol=1e-3)
    # Mitsuba's curve is a polynomial approximation; allow a small offset.
    assert rel.max() < 1e-2, rel.max()


def test_backend_detaches_ray_gradients(oracle_mod):
    """``volprim_rf`` calls ``dr.detach(ray)``: dL/do and dL/dd are zero."""
    from gs_env.mitsuba_oracle import MitsubaOracle
    env = GaussianEnv.single(opacity=0.5, degree=0, dtype=DTYPE)
    grad_o, grad_d = MitsubaOracle(env, max_depth=4).ray_grad_probe(
        [0.05, 0.0, -1.0], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(grad_o, 0.0, atol=1e-7)
    np.testing.assert_allclose(grad_d, 0.0, atol=1e-7)
