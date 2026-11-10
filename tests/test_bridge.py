"""Cross-framework gradients (Dr.Jit <-> PyTorch).

Skipped when no Dr.Jit variant can exchange tensors with the installed
PyTorch (see ``gs_env.bridge.available``).
"""
import numpy as np
import pytest
import torch

from gs_env import GaussianEnv
from gs_env.bridge import available, check_ray_gradients

pytestmark = pytest.mark.skipif(
    not available(),
    reason="no Dr.Jit variant can exchange tensors with this PyTorch build",
)


def _env_impl():
    return GaussianEnv.single(center=(0.05, 0.0, 0.0), scale=(0.2, 0.2, 0.2),
                              opacity=0.7, sh_dc=(0.3, 0.0, 0.0), degree=0,
                              dtype=torch.float32)


def test_bridge_matches_finite_differences():
    o = np.array([[0.0, 0.02, -1.0]], dtype=np.float32)
    d = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    g_o, g_d, fd_o, fd_d = check_ray_gradients(_env_impl(), o, d)

    np.testing.assert_allclose(g_o, fd_o, rtol=2e-3, atol=1e-5)
    np.testing.assert_allclose(g_d, fd_d, rtol=2e-3, atol=1e-5)
    assert np.abs(fd_o).max() > 1e-4
