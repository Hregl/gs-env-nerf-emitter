"""Probe 2: semantics that the PyTorch reference must reproduce.

  A. exact support-surface template (normalized icosahedron vertices)
  B. ray originating inside an ellipsoid -> hit or not (single vs double count)
  C. two overlapping Gaussians: ordering and alpha compositing
  D. max_depth truncation
  E. transmittance cutoff (beta > 0.01)
"""
import sys
import numpy as np

sys.path.insert(0, r"D:\projPaperNew\third_party\PTIR-Mitsuba")

import mitsuba as mi
import drjit as dr

mi.set_variant("cuda_ad_rgb")
import integrators.volprim_rf  # noqa: F401


def build(centers, scales, quats, opacities, sh_dc, srgb=False, max_depth=8):
    centers = np.asarray(centers, dtype=np.float32)
    n = centers.shape[0]
    sh = np.zeros((n, 48), dtype=np.float32)
    sh[:, 0:3] = np.asarray(sh_dc, dtype=np.float32).reshape(n, 3)
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "volprim_rf", "max_depth": max_depth,
                       "srgb_primitives": srgb},
        "gaussians": {
            "type": "ellipsoidsmesh",
            "centers": mi.TensorXf(centers),
            "scales": mi.TensorXf(np.asarray(scales, dtype=np.float32)),
            "quaternions": mi.TensorXf(np.asarray(quats, dtype=np.float32)),
            "opacities": mi.TensorXf(np.asarray(opacities, dtype=np.float32).reshape(n, 1)),
            "sh_coeffs": mi.TensorXf(sh),
        },
    })
    return scene


def trace(scene, o, d):
    sampler = mi.load_dict({"type": "independent"})
    ray = mi.Ray3f(mi.Point3f(*o), mi.Vector3f(*d))
    L, _, _, _ = scene.integrator().sample(
        dr.ADMode.Primal, scene, sampler, ray, None, None, mi.Bool(True))
    return np.asarray(L).reshape(3)


print("=" * 60)
print("A. support surface template")
sc = build([[0, 0, 0]], [[0.1, 0.1, 0.1]], [[0, 0, 0, 1]], [[0.5]], [[0, 0, 0]])
shp = sc.shapes()[0]
nv = shp.vertex_count()
vp = np.array([np.asarray(shp.vertex_position(i)).reshape(3) for i in range(nv)]) / 0.1
print("n vertices:", nv, " radii:", np.unique(np.round(np.linalg.norm(vp, axis=1), 6)))
print("normalized template vertices (scale units):")
np.set_printoptions(precision=6, suppress=True)
print(vp)

print("=" * 60)
print("B. ray originating inside")
sc = build([[0, 0, 0]], [[0.1, 0.1, 0.1]], [[0, 0, 0, 1]], [[0.5]], [[0, 0, 0]])
si = sc.ray_intersect(mi.Ray3f(mi.Point3f(0, 0, 0), mi.Vector3f(0, 0, 1)))
print("inside-origin ray_intersect valid:", bool(si.is_valid()),
      "t:", np.asarray(si.t).ravel())
print("L through single Gaussian:", trace(sc, (0, 0, -1), (0, 0, 1)),
      " (0.25 => single count)")

print("=" * 60)
print("C. two overlapping Gaussians")
# dc = 1.0 -> emission 0.5 + 0.282095*1.0 = 0.782095 ; dc = 0 -> 0.5
sc = build([[0, 0, -0.5], [0, 0, 0.5]], [[0.3, 0.3, 0.3]] * 2,
           [[0, 0, 0, 1]] * 2, [[0.5], [0.5]], [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
print("L (max_depth=8):", trace(sc, (0, 0, -2), (0, 0, 1)))
e1 = 0.5 + 0.28209479177387814 * 1.0
e2 = 0.5
print("expected front-to-back:", 0.5 * e1 + 0.5 * 0.5 * e2, " (e1,e2 =", e1, e2, ")")
print("expected reversed order:", 0.5 * e2 + 0.5 * 0.5 * e1)

print("=" * 60)
print("D. max_depth truncation")
for md in [0, 1, 2, 8]:
    sc = build([[0, 0, -0.5], [0, 0, 0.5]], [[0.3, 0.3, 0.3]] * 2,
               [[0, 0, 0, 1]] * 2, [[0.5], [0.5]], [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]],
               max_depth=md)
    print(f"  max_depth={md}: L={trace(sc, (0, 0, -2), (0, 0, 1))}")

print("=" * 60)
print("E. transmittance cutoff (beta > 0.01)")
# 40 Gaussians spaced along z, opacity 0.3 each, density=1 on axis.
n = 40
centers = [[0, 0, -1.0 + 0.05 * i] for i in range(n)]
sc = build(centers, [[0.1, 0.1, 0.1]] * n, [[0, 0, 0, 1]] * n,
           [[0.3]] * n, [[0.0, 0.0, 0.0]] * n, max_depth=64)
L = trace(sc, (0, 0, -3), (0, 0, 1))
# beta after k hits = 0.7^k ; stop when beta <= 0.01 -> k=13 (0.7^13=0.0097)
# L = 0.5 * (1 - 0.7^k) with k = number of accumulated contributions
for k in range(1, 41):
    if 0.7 ** k <= 0.01:
        break
print(f"L={L}  beta after {k} hits = {0.7**k:.5f}")
print(f"expected if cutoff at beta<=0.01: {0.5*(1-0.7**k):.6f}")
print(f"expected without cutoff (max_depth=40): {0.5*(1-0.7**40):.6f}")
