"""Round 2 / item 4: the gradient ablation must be reproducible."""
import torch

from experiments.round2_recovery import (environment, make_emitter,
                                          recover_albedo, recover_height,
                                          render_plane)
from gs_env import QueryConfig
from experiments.round2_recovery import DTYPE

GT_H = 0.15
GT_ALBEDO = torch.tensor([0.8, 0.6, 0.5], dtype=DTYPE)


def test_albedo_recovers():
    env = environment()
    albedo, hist = recover_albedo(env, GT_H, GT_ALBEDO, iters=80)
    assert float((albedo - GT_ALBEDO).abs().max()) < 5e-3
    assert hist[-1] < hist[0] * 1e-3


def test_height_recovers_with_gradients():
    env = environment()
    with torch.no_grad():
        target, _ = render_plane(make_emitter(env), GT_H, GT_ALBEDO)
    h, hist, _heights, grad0 = recover_height(env, target, GT_ALBEDO, iters=80)
    assert grad0 is not None and abs(grad0) > 1e-4
    assert abs(float(h) - GT_H) < 5e-3


def test_height_is_unobservable_without_ray_gradients():
    """PTIR's ``dr.detach(ray)`` removes every image dependence on height."""
    env = environment()
    with torch.no_grad():
        target, _ = render_plane(make_emitter(env), GT_H, GT_ALBEDO)
    h, hist, _heights, grad0 = recover_height(env, target, GT_ALBEDO,
                                              detach_ray=True, iters=40)
    assert grad0 == 0.0
    assert float(h) == 0.0
    assert abs(hist[-1] - hist[0]) < 1e-12


def test_detach_preserves_forward_image():
    """detach_ray must change only the AD graph, never the forward values."""
    env = environment()
    em_g = make_emitter(env, detach_ray=False)
    em_d = make_emitter(env, detach_ray=True)

    images = {}
    for h in (0.05, 0.15, 0.25):
        with torch.no_grad():
            a, _ = render_plane(em_g, h, GT_ALBEDO)
            b, _ = render_plane(em_d, h, GT_ALBEDO)
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
        images[h] = a

    # The forward image still depends on h in *both* modes.
    assert not torch.allclose(images[0.05], images[0.15])
    assert not torch.allclose(images[0.15], images[0.25])

    # Finite differences are non-zero; AD matches with gradients on and is
    # exactly zero with detach_ray.
    eps = 1e-5
    with torch.no_grad():
        fd = (render_plane(em_g, 0.15 + eps, GT_ALBEDO)[0]
              - render_plane(em_g, 0.15 - eps, GT_ALBEDO)[0]) / (2 * eps)
    assert fd.abs().max() > 1e-3

    def ad(emitter):
        h = torch.tensor(0.15, dtype=DTYPE, requires_grad=True)
        img, _ = render_plane(emitter, h, GT_ALBEDO)
        if not img.requires_grad:
            return None
        (g,) = torch.autograd.grad(img.sum(), h)
        return g

    assert ad(em_g) is not None and ad(em_g).abs() > 0
    assert ad(em_d) is None
