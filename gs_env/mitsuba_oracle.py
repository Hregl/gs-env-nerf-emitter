"""Oracle: the *real* PTIR-Mitsuba backend.

Builds an ``ellipsoidsmesh`` + ``volprim_rf`` scene in Mitsuba 3.7.0 and
traces rays through the actual integrator, so P1/P2 can be checked against the
code we intend to borrow rather than against a re-derivation of it.

Requires the PTIR-Mitsuba checkout on ``sys.path`` (it registers the
``volprim_rf`` integrator as a Python plugin) and a CUDA-capable Dr.Jit
variant.
"""
from __future__ import annotations

import sys
from typing import Optional

import numpy as np
import torch

from .gaussians import GaussianEnv

_PTIR_ROOT = r"D:\projPaperNew\third_party\PTIR-Mitsuba"


def _ensure_mitsuba(variant: str = "cuda_ad_rgb"):
    if _PTIR_ROOT not in sys.path:
        sys.path.insert(0, _PTIR_ROOT)
    import mitsuba as mi
    import drjit as dr

    if mi.variant() != variant:
        mi.set_variant(variant)
    # Importing registers the `volprim_rf` integrator.  The PTIR package parses
    # sys.argv at import time (constants.py), which breaks under pytest, so the
    # import runs with a neutral argv.
    old_argv = sys.argv
    sys.argv = [old_argv[0] if old_argv else "python"]
    try:
        import integrators.volprim_rf  # noqa: F401
    finally:
        sys.argv = old_argv
    return mi, dr


class MitsubaOracle:
    """Batch ray query through PTIR's ``volprim_rf`` integrator."""

    def __init__(self, env: GaussianEnv, variant: str = "cuda_ad_rgb",
                 srgb_primitives: bool = False, max_depth: int = 64):
        self.mi, self.dr = _ensure_mitsuba(variant)
        self.variant = variant
        self.srgb_primitives = srgb_primitives
        self.max_depth = max_depth
        self.env = env.detach().to(device="cpu")
        self.scene = self._build()

    # ------------------------------------------------------------------ build
    def _build(self):
        mi = self.mi
        env = self.env
        n = len(env)

        attrs = {
            "centers": mi.TensorXf(env.centers.numpy().astype(np.float32).reshape(n, 3)),
            "scales": mi.TensorXf(env.scales.numpy().astype(np.float32).reshape(n, 3)),
            "quaternions": mi.TensorXf(env.quats.numpy().astype(np.float32).reshape(n, 4)),
            "opacities": mi.TensorXf(env.opacities.numpy().astype(np.float32).reshape(n, 1)),
            "sh_coeffs": mi.TensorXf(env.sh_flat().numpy().astype(np.float32).reshape(n, -1)),
        }
        return mi.load_dict({
            "type": "scene",
            "integrator": {
                "type": "volprim_rf",
                "max_depth": self.max_depth,
                "srgb_primitives": self.srgb_primitives,
            },
            "gaussians": {"type": "ellipsoidsmesh", **attrs},
        })

    # ------------------------------------------------------------------ query
    def trace(self, origins, dirs) -> np.ndarray:
        """``(M, 3)`` origins/dirs -> ``(M, 3)`` radiance (float64 NumPy)."""
        mi, dr = self.mi, self.dr
        o = np.asarray(origins, dtype=np.float32).reshape(-1, 3)
        d = np.asarray(dirs, dtype=np.float32).reshape(-1, 3)
        m = o.shape[0]

        # Build per-component Float arrays directly.  Passing a TensorXf here
        # silently reinterprets the (M, 3) buffer and scrambles the rays.
        origin = mi.Point3f(mi.Float(o[:, 0].copy()), mi.Float(o[:, 1].copy()),
                            mi.Float(o[:, 2].copy()))
        direction = mi.Vector3f(mi.Float(d[:, 0].copy()), mi.Float(d[:, 1].copy()),
                                mi.Float(d[:, 2].copy()))
        ray = mi.Ray3f(origin, direction)

        sampler = mi.load_dict({"type": "independent"})
        L, _valid, _state, _ = self.scene.integrator().sample(
            dr.ADMode.Primal, self.scene, sampler, ray, None, None, mi.Bool(True))
        # Dr.Jit stores a Color3f array channel-major: [R...][G...][B...].
        return np.asarray(L).reshape(3, m).T.astype(np.float64)

    def trace_torch(self, origins: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(self.trace(origins.detach().cpu(), dirs.detach().cpu()),
                               dtype=origins.dtype)

    # --------------------------------------------------------------- gradient
    def ray_grad_probe(self, o, d, seed: float = 1.0):
        """Return dL/do and dL/dd as seen by the backend for one ray.

        PTIR calls ``dr.detach(ray)`` at the top of ``sample``, so this is
        expected to be exactly zero -- the probe exists to demonstrate that
        and to keep the claim honest.
        """
        mi, dr = self.mi, self.dr
        o = np.asarray(o, dtype=np.float32).reshape(1, 3)
        d = np.asarray(d, dtype=np.float32).reshape(1, 3)
        ot2 = mi.Point3f(mi.Float(o[:, 0].copy()), mi.Float(o[:, 1].copy()),
                         mi.Float(o[:, 2].copy()))
        dt2 = mi.Vector3f(mi.Float(d[:, 0].copy()), mi.Float(d[:, 1].copy()),
                          mi.Float(d[:, 2].copy()))
        dr.enable_grad(ot2, dt2)
        ray = mi.Ray3f(ot2, dt2)
        sampler = mi.load_dict({"type": "independent"})
        L, _, _, _ = self.scene.integrator().sample(
            dr.ADMode.Primal, self.scene, sampler, ray, None, None, mi.Bool(True))
        w = mi.Color3f(seed, seed, seed)
        try:
            dr.backward(dr.sum(L * w))
        except RuntimeError:
            # Expected: `volprim_rf` detaches the ray, so L does not depend on
            # (o, d) at all and Dr.Jit refuses to backpropagate.
            return np.zeros(3), np.zeros(3)
        return (np.asarray(dr.grad(ot2)).reshape(3),
                np.asarray(dr.grad(dt2)).reshape(3))


def available_variants() -> list:
    import mitsuba as mi
    return list(mi.variants())
