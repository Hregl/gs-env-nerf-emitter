"""Convention checks against the libraries PTIR actually calls.

These are the cheapest and highest-value tests in P1: if the SH basis, the
quaternion layout or the sRGB curve is off, every downstream comparison is
meaningless.
"""
import numpy as np
import pytest
import torch

from gs_env.gaussians import quat_to_matrix
from gs_env.sh import sh_basis, srgb_to_linear


def _dr():
    import drjit as dr
    import drjit.scalar as ds
    return dr, ds


def test_sh_matches_drjit():
    """``dr.sh_eval`` is what ``volprim_rf.eval_sh_emission`` calls."""
    dr, ds = _dr()
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(40, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = np.vstack([dirs, [[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, -1]]])

    ours = {d: sh_basis(torch.tensor(dirs, dtype=torch.float64), d).numpy()
            for d in range(4)}

    for degree in range(4):
        ref = np.array([[float(x) for x in dr.sh_eval(ds.Array3f64(*map(float, d)), degree)]
                        for d in dirs])
        np.testing.assert_allclose(ours[degree], ref, rtol=1e-12, atol=1e-12,
                                   err_msg=f"SH degree {degree}")


def test_quaternion_matches_drjit():
    dr, ds = _dr()
    rng = np.random.default_rng(1)
    quats = rng.normal(size=(25, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    quats = np.vstack([quats, [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]])

    ours = quat_to_matrix(torch.tensor(quats, dtype=torch.float64)).numpy()
    for i, q in enumerate(quats):
        m = dr.quat_to_matrix(ds.Quaternion4f64(*map(float, q)), size=3)
        # np.asarray() on a Dr.Jit Matrix3f does not give a row-major 3x3;
        # index it element-wise instead.
        ref = np.array([[float(m[r, c]) for c in range(3)] for r in range(3)])
        np.testing.assert_allclose(ours[i], ref, atol=1e-12,
                                   err_msg=f"quaternion {q}")
        # Proper rotation.
        np.testing.assert_allclose(ours[i] @ ours[i].T, np.eye(3), atol=1e-12)
        assert np.linalg.det(ours[i]) == pytest.approx(1.0, abs=1e-12)


def test_srgb_matches_mitsuba_on_ldr():
    """Mitsuba 3.7 matches the standard curve on [0, 1] but diverges above."""
    mi = pytest.importorskip("mitsuba")
    mi.set_variant("scalar_rgb")
    xs = np.linspace(0.0, 1.0, 33)
    ref = np.array([float(mi.math.srgb_to_linear(mi.Color3f(float(x), 0.0, 0.0))[0])
                    for x in xs])
    ours = srgb_to_linear(torch.tensor(xs, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-7)


def test_srgb_is_not_identity_and_not_a_clamp_above_one():
    """Document the HDR hazard: no clipping, but a strongly non-linear map."""
    x = torch.tensor([0.1, 1.0, 2.0, 10.0, 100.0], dtype=torch.float64)
    y = srgb_to_linear(x)
    assert y[0] < x[0]
    assert y[1] == pytest.approx(1.0)
    assert y[2] > 2.0            # not clipped to [0, 1]
    assert y[3] > 10.0
    assert y[4] > 100.0
