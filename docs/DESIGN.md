# Design contract

## 1. Scope

The replacement boundary is the environment emitter of NeRF Emitter
(`diff-sdf`). Everything below the boundary — SDF, BSDF, visibility, geometric
reparameterisation, exposure handling, supervision — stays as in the original.
Everything above it is the Gaussian environment.

```
L_i(x, w) = GSQuery_theta(x + t_near * w, w)
```

with three required derivatives:

| derivative | why it is needed |
|---|---|
| `dL_i/dx` | moves the shading point; the term that must reach the SDF |
| `dL_i/dw` | changes the query direction (BSDF sampling, MIS) |
| `dL_i/dtheta` | joint optimisation of the environment |

`gs_env/emitter.py` exposes `eval_ray(o, w, t_near)`, `eval_surface(p, wi)` and
the alias `eval_nerf_ray`, mirroring `NeRF Emitter.eval_nerf_ray(o, v, near)`.

`t_near` is applied as an **origin shift** (`o' = o + t_near w`), exactly as the
original does, not as a mask.  This matters for gradients: it makes
`dL/dt_near` flow through autograd and, when `t_near` comes from the bounding
region, routes its dependence on `o` and `w`.  In the peak-response model the
density is evaluated at the closest-approach point, so `dL/dt_near = 0` away
from candidate-set changes — radiance is conserved along a ray.  The near-field
signal is therefore the *lateral* origin gradient, not the along-ray one.

## 2. What the PTIR backend actually does

All of the following was measured, not inferred, by building
`ellipsoidsmesh` + `volprim_rf` in Mitsuba 3.7.0 (`cuda_ad_rgb`) and probing it
(`probe/probe_ptir_backend.py`, `probe/probe_semantics.py`).

### 2.1 `ellipsoidsmesh` is upstream Mitsuba

The repository has no C++ sources, no submodules and no prebuilt plugins, but
`ellipsoidsmesh` **is** a stock Mitsuba 3.7.0 shape plugin
(`ellipsoids.h`).  So the backend runs against a plain `pip install mitsuba==3.7.0`
— no fork build is required.  (This corrects the initial assumption that the
intersection kernel was missing.)

### 2.2 Support surface

Mitsuba builds its **default `ico_sphere` support mesh** around each Gaussian:
a 20-triangle, 12-vertex mesh (an icosahedron in the isotropic case, an affine
image of one after anisotropic scaling — it is *not* regular then).  Measured
for isotropic scale:

* circumradius `3.775277 * scale`
* inradius `3.000041 * scale` (faces tangent to the 3-sigma ellipsoid)
* poles on `+-y`, pentagonal rings at `y = +-R/sqrt(5)`

The plugin accepts other support meshes; we only implement the default one.

A ray whose origin is inside the polytope reports **no hit**.  Each Gaussian
therefore contributes at most once per ray; there is no entry/exit double count.

This is a *reproduced backend semantic*, not a statement about physical
correctness: for a near-field query whose origin can fall inside a large
Gaussian's support (e.g. a shading point close to the environment), the
contribution is silently dropped.  It is recorded here so that a later
disagreement with a physical reference is not mistaken for a query bug.

`gs_env.support` implements this exactly as 20 half-spaces
(`support="icosphere"`), and the analytic 3-sigma ellipsoid as
`support="sigma3"`.  The two differ only for rays grazing the corners between
the 3-sigma surface and the circumscribed faces.

### 2.3 Compositing

```
o_l = R^T (o - c) / s
d_l = R^T d / s
t_peak  = -(o_l . d_l) / (d_l . d_l)
density = exp(-0.5 * |o_l + t_peak d_l|^2)
alpha   = min(opacity * density, 0.9999)
emission = max(0.5 + sum_k c_k Y_k(d), 0)
L += beta * alpha * emission
beta *= (1 - alpha)
```

Order is **support hit distance**, nearest first.  Verified numerically:
a single Gaussian with opacity 0.5 and DC 0 gives 0.25; impact parameters
0.05/0.10/0.25 give 0.220624/0.151633/0.010984, matching the formula to 1e-8.

### 2.4 Truncation

* `max_depth=0` still processes **one** Gaussian; the depth test happens after
  accumulation, so the effective step count is `max(1, max_depth)`.
* Paths stop when `beta <= 0.01` (measured: 13 hits of opacity 0.3).

### 2.5 Colour space

`srgb_primitives` defaults to **True** in `volprim_rf.py`.  Mitsuba's
`mi.math.srgb_to_linear` matches the standard sRGB EOTF on `[0, 1]` but is a
polynomial approximation that diverges above 1 and is **negative at 100**
(measured: `srgb_to_linear(100) = -4498.8`).  It does not clip HDR, but it
destroys it.  Our default is therefore linear radiance
(`srgb_primitives=False`), and the flag exists only for backend parity.

### 2.6 Ray gradients

`volprim_rf.sample` begins with `ray = mi.Ray3f(dr.detach(ray))`.  A probe that
enables gradients on the ray origin and direction gets back exactly zero
(`tests/test_p1_backend.py::test_backend_detaches_ray_gradients`).

**This is the single most important thing to change.**  Without it the near-field
term `dL_i/dx` cannot reach the SDF, which is the whole motivation for a spatial
environment.  Our query keeps the ray differentiable by default and offers
`QueryConfig(detach_ray=True)` to reproduce PTIR's behaviour for comparison.

### 2.7 The `diff-sdf` backward path

`python/emitters/nerf_emitter_op.py` applies the change of variables
`__o = o + near * v`, `__v = v`.  Forward mode does it correctly
(`__grad_o += near * __grad_v`).  The backward path does

```python
__o_grad, __v_grad = __o.grad, __v.grad
__o_grad -= near * __v_grad
o.grad = __o_grad
v.grad = __v_grad
```

With `p = o + t w` and `q = w`, the correct reverse-mode relation is

```
o_bar = p_bar
w_bar = t * p_bar + q_bar
t_bar = p_bar . w
```

The code instead yields `o_bar = p_bar - t q_bar`, `w_bar = q_bar`, and never
propagates `t_bar`.  All three are wrong unless `t == 0`.  If `near` comes from
a bounding-box intersection it additionally depends on `o` and `w`, so `t_bar`
has to be routed through that intersection as well; a test with fixed `near`
does not cover it.  **Verify before relying on `outside_only` /
`skip_distance != 0` for position gradients.**  Our emitter uses the correct
chain rule (including `t_bar` when `t_near` is differentiable) and
`tests/test_p2_gradients.py` pins the fixed-`t` case.

Also note `ns_render_ray` is decorated `@torch.no_grad()`, so the environment
parameters are *not* in the emitter's autograd graph; the NeRF is trained by a
separate path.  Joint optimisation requires `dL/dtheta`, which our query
provides natively.

## 3. Target-region exclusion

The NeRF emitter excludes the target through `bounding_box`, `outside_only`
and `skip_distance`.  For a Gaussian environment, dropping Gaussians whose
*centre* is inside the region is not enough: a Gaussian centred just outside
can still deposit radiance inside.  `GSEmitter` offers

* `exclusion="none"` — baseline;
* `exclusion="center"` — centre inside region;
* `exclusion="support"` — `dist(centre, region) < R_support * max(scale)`
  (conservative, rotation invariant).  Default.

and `start_outside_region=True` sets `t_near` to the region exit distance,
mirroring `outside_only`.  `tests/test_emitter.py` shows a Gaussian at
`x = 0.55` with `scale = 0.1` contributing under `"center"` and not under
`"support"`.

## 4. Decisions

| decision | value | reason |
|---|---|---|
| default support | `icosphere` | exact candidate parity with the backend |
| default colour space | linear | HDR validation; `srgb_primitives` reproduces PTIR |
| default ray gradients | enabled | required for near-field illumination |
| `max_depth` semantics | `max(1, max_depth)` | matches backend |
| dtype | float64 for validation | float32 backend residual is ~1e-5 relative |

## 5. Open questions for the next round

1. **Does the learned environment mis-recover the target geometry?**  Answered
   for the controlled case, with a corrected mechanism.  The true (quadrature)
   optimum moves by at most 0.002, but the *finite-sample* cosine estimator
   used during optimisation moves its loss minimum by 0.004-0.006, and the
   optimiser reaches that shifted minimum (AD and central differences there
   are ~1e-5).  The bias is therefore dominated by the query estimator, not by
   a failure of gradient descent and only secondarily by the environment
   model.  On an SDF sphere, free environment geometry drifts by 0.006 and
   degrades the two target parameters by 37x, while freezing or a strong prior
   keeps the target at 1e-4.  Next: a lower-variance query estimator during
   optimisation, an image-derived environment initialisation (a perturbed
   initialisation breaks target recovery even when the environment is fixed),
   and a voxel SDF target.
2. **The image-derived environment is now the bottleneck.**  Round 5 fitted the
   environment only from the training views' background pixels: training
   background error 0.112, held-out 1.259, target illumination error 0.386.
   With that environment the target albedo comes out 35% too dark and the
   shape is off by 2-6e-3, while the oracle environment recovers both to
   ~1e-3.  A brightness diagnostic showed the error is direction-dependent,
   not a global scale (per-view `g` spans 0.14-1.10).  Jointly updating the
   environment radiance and the target with background supervision made the
   albedo *worse* (0.48 vs 0.60 of the truth), so the update rule is not the
   blocker.  A coverage experiment then separated the two: with 8 cameras,
   27% of the target-illumination weight comes from Gaussians no background
   pixel observes; with 32 cameras that falls to 7.2% and 92.7% is seen by
   >=2 cameras.  Yet the held-out target illumination error does not improve
   (0.528 vs 0.517), and higher resolution helps only slightly (0.491).  So
   coverage is necessary but not sufficient: **the fit of the observed light
   is now the bottleneck**, plus the unobserved top band (4.7% of the weight,
   100% unobserved) that needs elevation-diverse cameras.  Round 7 then
   separated spatial initialisation from radiance observability: with accurate
   positions/scales/opacities and only the observed radiance (66/120
   Gaussians), the target illumination error is **6.2%**; the image-derived
   initialisation reaches 32-36%.  So the background observations do constrain
   the observed light, and the image init's error is spatial initialisation
   and opacity.  A sphere recovery with the image init confirmed it: albedo
   ratio unchanged (0.60), Hausdorff 0.0725 vs the baseline's 0.0287, relight
   1.35 vs 0.086.  Re-solving the radiance on the *same* 288 Gaussians (ridge +
   dim prior) halves the illumination error (norm 0.596 -> 0.413) and moves the
   shape-loss minimum back to the true (0.150, 0.220), so the radiance
   assignment, not only the geometry, was part of the gap.  Next: a better
   spatial refinement of the bright patch, then the long recovery.
3. **Volumetric occluders are soft.**  A blocker built from Gaussians has an
   edge of width ~3 sigma; scene B's residual is representation error, but the
   current evidence does not isolate it from coverage, opacity, truncation and
   inside-origin culling.  The controlled diagnostic (fixed coverage/opacity,
   three scales, query vs backend vs mesh reference) has not been run.  A
   hybrid surface representation is not justified yet.
4. **Splatting ↔ ray-tracing initialisation.**  Not addressed; P4 requires
   quantifying the switch.
5. **Acceleration.**  The query is brute force `O(M N)` (chunked over rays).
   P4/P5 need a BVH or tile-based traversal; the current code is for
   correctness, not throughput.
6. **Cross-framework bridge.**  `gs_env/bridge.py` uses `dr.wrap` and is
   tested in **reverse mode** on `llvm_ad_rgb` with LLVM 18.1.8 (forward mode
   and `cuda_ad_rgb` remain open).  Two constraints: `DRJIT_LIBLLVM_PATH`
   must be the full path of `LLVM-C.dll`, and Dr.Jit 1.1.0 cannot JIT
   `Array3f` constants with LLVM 18, so the bridge passes six scalar `Float`
   arrays instead of `Point3f`/`Vector3f`.  Gradients agree with finite
   differences to 2e-3 (float32).  Still open: the same check under
   `cuda_ad_rgb` with a CUDA PyTorch, and forward-mode through the bridge.
7. **`mi.Emitter` contract.**  Wrapping the query in a Mitsuba emitter is not
   the same as integrating it: `eval`, `sample_direction`, `pdf_direction` and
   the integrator's staged query convention all have to be checked, and the
   query origin must be the real shading point.
8. **Emission point.**  The backend evaluates SH at the support hit point with
   the ray direction; our query uses the same direction for all Gaussians on
   the ray, which is equivalent because SH is directional only.
