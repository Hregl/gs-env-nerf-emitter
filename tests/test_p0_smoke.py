"""P0: minimal, data-free smoke tests.

The goal is only to establish that the parameterisation and the query behave
in the obvious ways: one Gaussian, two overlapping Gaussians, and correct
monotone responses to colour / position / opacity / scale changes.
"""
import math

import torch

from gs_env import GaussianEnv, QueryConfig, query

DTYPE = torch.float64


def _axial_query(env, b=0.0, z=-1.0, cfg=None):
    o = torch.tensor([[b, 0.0, z]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    return query(env, o, d, cfg=cfg or QueryConfig(max_depth=8))


def test_single_gaussian_axial():
    env = GaussianEnv.single(opacity=0.5, sh_dc=(0, 0, 0), degree=0, dtype=DTYPE)
    L = _axial_query(env)
    # alpha = 0.5 * density(=1), emission = 0.5 + 0
    assert L[0, 0].item() == 0.25
    assert torch.allclose(L, torch.full((1, 3), 0.25, dtype=DTYPE))


def test_impact_parameter_density():
    env = GaussianEnv.single(opacity=0.5, degree=0, dtype=DTYPE)
    for b in (0.05, 0.1, 0.2):
        expected = 0.5 * 0.5 * math.exp(-0.5 * (b / 0.1) ** 2)
        got = _axial_query(env, b)[0, 0].item()
        assert got == pytest_approx(expected, rel=1e-12), (b, got, expected)


def pytest_approx(x, rel=1e-12):
    import pytest
    return pytest.approx(x, rel=rel)


def test_two_overlapping_gaussians_front_to_back():
    env = GaussianEnv(
        centers=torch.tensor([[0, 0, -0.5], [0, 0, 0.5]], dtype=DTYPE),
        scales=torch.full((2, 3), 0.3, dtype=DTYPE),
        quats=torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=DTYPE),
        opacities=torch.tensor([0.5, 0.5], dtype=DTYPE),
        # DC 1.0 -> emission 0.5 + 0.28209479
        sh=torch.tensor([[[1.0, 1.0, 1.0]], [[0.0, 0.0, 0.0]]], dtype=DTYPE),
    )
    e1 = 0.5 + 0.28209479177387814
    e2 = 0.5
    expected = 0.5 * e1 + 0.5 * 0.5 * e2
    got = _axial_query(env, z=-2.0)[0, 0].item()
    assert got == pytest_approx(expected, rel=1e-12)


def test_parameter_changes_have_expected_effect():
    base = GaussianEnv.single(opacity=0.5, sh_dc=(0, 0, 0), degree=0, dtype=DTYPE)
    L0 = _axial_query(base)[0, 0].item()

    # colour: linear in the DC coefficient
    brighter = GaussianEnv.single(opacity=0.5, sh_dc=(1.0, 1.0, 1.0), degree=0, dtype=DTYPE)
    assert _axial_query(brighter)[0, 0].item() == pytest_approx(
        0.25 * (1.0 + 2.0 * 0.28209479177387814) / 1.0, rel=1e-12)

    # opacity: linear while unclamped
    opaque = GaussianEnv.single(opacity=0.9, sh_dc=(0, 0, 0), degree=0, dtype=DTYPE)
    assert _axial_query(opaque)[0, 0].item() == pytest_approx(0.45, rel=1e-12)

    # lateral position: exponential in squared offset
    moved = GaussianEnv.single(center=(0.1, 0, 0), opacity=0.5, degree=0, dtype=DTYPE)
    assert _axial_query(moved)[0, 0].item() == pytest_approx(
        L0 * math.exp(-0.5), rel=1e-12)

    # scale: a wider Gaussian with the same lateral offset is brighter
    wide = GaussianEnv.single(center=(0.1, 0, 0), scale=(0.2, 0.2, 0.2),
                              opacity=0.5, degree=0, dtype=DTYPE)
    assert _axial_query(wide)[0, 0].item() == pytest_approx(
        L0 * math.exp(-0.5 * (0.1 / 0.2) ** 2), rel=1e-12)

    # axial position along the ray: density unchanged
    along = GaussianEnv.single(center=(0, 0, 0.4), opacity=0.5, degree=0, dtype=DTYPE)
    assert _axial_query(along)[0, 0].item() == pytest_approx(L0, rel=1e-12)


def test_minimal_scene_roundtrip(tmp_path):
    env = GaussianEnv.single(opacity=0.7, sh_dc=(0.2, -0.1, 0.3), degree=1, dtype=DTYPE)
    path = tmp_path / "minimal_scene.pt"
    torch.save({
        "centers": env.centers, "scales": env.scales, "quats": env.quats,
        "opacities": env.opacities, "sh": env.sh, "degree": env.degree,
    }, path)

    blob = torch.load(path, weights_only=True)
    restored = GaussianEnv(blob["centers"], blob["scales"], blob["quats"],
                           blob["opacities"], blob["sh"])
    o = torch.tensor([[0.0, 0.0, -1.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    assert torch.equal(query(env, o, d), query(restored, o, d))


def test_empty_environment():
    env = GaussianEnv(
        centers=torch.zeros(0, 3, dtype=DTYPE), scales=torch.zeros(0, 3, dtype=DTYPE),
        quats=torch.zeros(0, 4, dtype=DTYPE), opacities=torch.zeros(0, dtype=DTYPE),
        sh=torch.zeros(0, 1, 3, dtype=DTYPE),
    )
    o = torch.tensor([[0.0, 0.0, -1.0]], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    assert torch.equal(query(env, o, d), torch.zeros(1, 3, dtype=DTYPE))
