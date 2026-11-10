"""Probe the real PTIR-Mitsuba Gaussian ray-tracing backend.

Goals:
  1. Confirm `ellipsoidsmesh` accepts the attribute set used by PTIR demos.
  2. Measure the intersection surface radius (1 sigma vs 3 sigma).
  3. Get the actual `volprim_rf` output for a single Gaussian and compare
     against the hand-computed peak-response + alpha compositing model.

Run:
  .venv/Scripts/python.exe probe/probe_ptir_backend.py
"""
import sys
import numpy as np

PTIR_ROOT = r"D:\projPaperNew\third_party\PTIR-Mitsuba"
sys.path.insert(0, PTIR_ROOT)

import mitsuba as mi
import drjit as dr
mi.set_variant("cuda_ad_rgb")

# Importing the module registers the `volprim_rf` integrator.
import integrators.volprim_rf  # noqa: F401


def make_gaussians(centers, scales, quats, opacities, sh_coeffs):
    return {
        "type": "ellipsoidsmesh",
        "centers": mi.TensorXf(np.asarray(centers, dtype=np.float32)),
        "scales": mi.TensorXf(np.asarray(scales, dtype=np.float32)),
        "quaternions": mi.TensorXf(np.asarray(quats, dtype=np.float32)),
        "opacities": mi.TensorXf(np.asarray(opacities, dtype=np.float32).reshape(-1, 1)),
        "sh_coeffs": mi.TensorXf(np.asarray(sh_coeffs, dtype=np.float32)),
    }


def build_scene(srgb=False, max_depth=8):
    n = 1
    centers = [[0.0, 0.0, 0.0]]
    scales = [[0.1, 0.1, 0.1]]
    quats = [[0.0, 0.0, 0.0, 1.0]]  # (x, y, z, w)
    opacities = [[0.5]]
    sh = np.zeros((n, 16 * 3), dtype=np.float32)  # DC = 0 -> emission = 0.5

    scene = mi.load_dict({
        "type": "scene",
        "integrator": {
            "type": "volprim_rf",
            "max_depth": max_depth,
            "srgb_primitives": srgb,
        },
        "gaussians": make_gaussians(centers, scales, quats, opacities, sh),
    })
    return scene


def trace(scene, o, d):
    sampler = mi.load_dict({"type": "independent"})
    ray = mi.Ray3f(mi.Point3f(*o), mi.Vector3f(*d))
    L, _valid, _state, _ = scene.integrator().sample(
        dr.ADMode.Primal, scene, sampler, ray, None, None, mi.Bool(True)
    )
    return L


def main():
    scene = build_scene()
    shape = scene.shapes()[0]
    print("shape class:", type(shape).__name__)
    print("has is_ellipsoids:", hasattr(shape, "is_ellipsoids"))
    if hasattr(shape, "is_ellipsoids"):
        print("is_ellipsoids():", shape.is_ellipsoids())
    print("shape bbox:", shape.bbox())
    print("shape surface area:", shape.surface_area())

    nv = shape.vertex_count()
    vp = np.array([np.asarray(shape.vertex_position(i)).reshape(3) for i in range(nv)])
    print("n vertices:", nv)
    print("max |vertex| per axis:", np.abs(vp).max(axis=0))
    radii = np.linalg.norm(vp, axis=1)
    print("vertex radius: max", radii.max(), "min", radii.min())

    # Intersection radius along z from below.
    ray = mi.Ray3f(mi.Point3f(0.0, 0.0, -1.0), mi.Vector3f(0.0, 0.0, 1.0))
    si = scene.ray_intersect(ray)
    print("ray_intersect valid:", bool(si.is_valid()))
    print("hit t (distance from z=-1):", float(si.t[0]))
    print("hit p:", si.p)

    # Single Gaussian, ray through center.
    L = trace(scene, (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    print("volprim_rf L (srgb=False):", L, " expected 0.25")

    # Ray that misses.
    L_miss = trace(scene, (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    print("miss L:", L_miss)

    # Grazing ray at various impact parameters.
    for b in [0.0, 0.05, 0.09, 0.1, 0.15, 0.25, 0.35]:
        L = trace(scene, (b, 0.0, -1.0), (0.0, 0.0, 1.0))
        print(f"  impact b={b:.2f} -> L={L}")

    # sRGB conversion check.
    scene_srgb = build_scene(srgb=True)
    Ls = trace(scene_srgb, (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    print("volprim_rf L (srgb=True):", Ls)


if __name__ == "__main__":
    main()
