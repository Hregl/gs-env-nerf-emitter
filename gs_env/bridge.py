"""Dr.Jit <-> PyTorch bridge for the Gaussian query.

Uses ``dr.wrap`` (Dr.Jit 1.1) rather than a hand-written ``dr.custom`` op:
the query is a pure function, so the generic bridge is enough and it supports
both forward- and reverse-mode differentiation.

The bridge is **flattened**: origins and directions are passed as six scalar
``Float`` arrays rather than ``Point3f``/``Vector3f``.  This is required on
this machine because Dr.Jit 1.1.0 + LLVM 18.1.8 fails to materialise the
``Array3f`` JIT constants ("Failed to materialize symbols"); the scalar path
works.  With LLVM 15-17 or CUDA the vector form would be fine, but the flat
form is portable and costs nothing.

Requirements:

* ``llvm_ad_rgb`` -> CPU tensors; set ``DRJIT_LIBLLVM_PATH`` to the **full path
  of LLVM-C.dll** (the directory is not enough),
* ``cuda_ad_rgb`` -> CUDA tensors (needs a CUDA-enabled PyTorch build).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .gaussians import GaussianEnv
from .query import QueryConfig, query


def _dr():
    import drjit as dr
    return dr


def available() -> bool:
    """True if a Dr.Jit variant can exchange tensors with this PyTorch."""
    try:
        import drjit  # noqa: F401
    except Exception:
        return False
    try:
        # Importing is not enough: the LLVM DLL is loaded lazily, so create an
        # array to force JIT initialisation.
        import drjit.llvm.ad as dla
        _ = dla.Float([1.0])
        return True                      # LLVM backend is CPU: torch CPU works
    except Exception:
        pass
    try:
        import drjit.cuda.ad as dca
        _ = dca.Float([1.0])
        return torch.cuda.is_available()
    except Exception:
        return False


def _ensure_variant() -> str:
    import mitsuba as mi
    if mi.variant() is not None:
        return mi.variant()
    if not available():
        raise RuntimeError("no usable Dr.Jit variant")
    try:
        import drjit.llvm.ad as dla
        _ = dla.Float([1.0])
        mi.set_variant("llvm_ad_rgb")
    except Exception:
        mi.set_variant("cuda_ad_rgb")
    return mi.variant()


def make_wrapped_query(env: GaussianEnv, cfg: Optional[QueryConfig] = None):
    """Return a ``dr.wrap``-ed ``(ox,oy,oz,dx,dy,dz) -> (Lr,Lg,Lb)`` callable."""
    dr = _dr()
    cfg = cfg or QueryConfig()

    @dr.wrap(source="drjit", target="torch")
    def wrapped(ox, oy, oz, dx, dy, dz):
        o = torch.stack([ox, oy, oz], dim=-1)
        d = torch.stack([dx, dy, dz], dim=-1)
        L = query(env, o, d, cfg=cfg)
        return L[:, 0], L[:, 1], L[:, 2]

    return wrapped


def _arrays(mi, o_np, d_np):
    return [mi.Float(o_np[:, i].copy()) for i in range(3)] + \
           [mi.Float(d_np[:, i].copy()) for i in range(3)]


def check_ray_gradients(env: GaussianEnv, o, d, cfg: Optional[QueryConfig] = None,
                        eps: float = 1e-4):
    """Compare Dr.Jit reverse-mode gradients with central differences.

    ``o``/``d`` are ``(M, 3)`` NumPy arrays.  Returns ``(grad_o, grad_d,
    fd_o, fd_d)`` as NumPy arrays.
    """
    dr = _dr()
    import mitsuba as mi

    _ensure_variant()
    wrapped = make_wrapped_query(env, cfg)
    M = o.shape[0]

    def call(o_np, d_np, grad=False):
        arrs = _arrays(mi, o_np, d_np)
        if grad:
            dr.enable_grad(*arrs)
        out = wrapped(*arrs)
        L = mi.Color3f(out[0], out[1], out[2])
        if not grad:
            return L
        dr.backward(dr.sum(L))
        grads = [np.asarray(dr.grad(a)).reshape(-1) for a in arrs]
        return L, grads

    _L, g = call(o, d, grad=True)
    grad_o = np.stack(g[0:3], axis=1)
    grad_d = np.stack(g[3:6], axis=1)

    def per_ray_scalar(o_np, d_np):
        arr = np.asarray(call(o_np, d_np, False)).reshape(3, M)
        return arr.sum(axis=0)

    fd_o = np.zeros_like(grad_o)
    for i in range(3):
        step = np.zeros_like(o)
        step[:, i] = eps
        fd_o[:, i] = (per_ray_scalar(o + step, d)
                      - per_ray_scalar(o - step, d)) / (2 * eps)
    fd_d = np.zeros_like(grad_d)
    for i in range(3):
        step = np.zeros_like(d)
        step[:, i] = eps
        fd_d[:, i] = (per_ray_scalar(o, d + step)
                      - per_ray_scalar(o, d - step)) / (2 * eps)
    return grad_o, grad_d, fd_o, fd_d
