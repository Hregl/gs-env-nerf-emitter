# Measured results — rounds 1–3

Environment: Windows 11, RTX 3060 12 GB, Python 3.12.10,
`torch 2.6.0+xpu` (query runs on CPU in float64), `mitsuba 3.7.0`,
`drjit 1.1.0`, backend variant `cuda_ad_rgb`.

`llvm_ad_rgb` needed an LLVM 18.1.8 install (see §2.6); `scalar_rgb` is used
for the sRGB oracle and `cuda_ad_rgb` for the backend parity tests.

Full suite: **73 passed** with the LLVM backend enabled; **72 passed, 1
skipped** without it (`PYTHONPATH=. .venv/Scripts/python.exe -m pytest -q`).
The optional test is the Dr.Jit ↔ PyTorch bridge (see §2.6).

## P0 — minimal, data-free

| check | result |
|---|---|
| single Gaussian, axial ray, opacity 0.5, DC 0 | `L = 0.25` exactly |
| two overlapping Gaussians | `0.516047`, matches front-to-back alpha compositing |
| colour / position / opacity / scale changes | analytic expectations to `1e-12` |
| save + reload minimal scene | bit-identical query |

## P1 — forward correctness

### Against the real PTIR backend

| case | max relative error |
|---|---|
| single Gaussian, impact parameters 0 … 0.35 | `1e-8` |
| 10 random Gaussians, degree-3 SH, 120 random rays | `6.8e-6` |
| anisotropic + rotated Gaussians | `< 1e-3` |
| directional SH (degree 1), 9 directions | `< 1e-3` |
| `max_depth ∈ {0,1,2,8}` | matches exactly |
| HDR radiance `0.1 / 1 / 10 / 100` | `< 1e-5`, no clipping |

The residual is float32 in the Mitsuba path; our path is float64.

### Against the independent reference

Max relative error `1.7e-15` for both support modes.  The reference uses
Möller–Trumbore triangle intersection and a solid-angle inside test, so the
production half-space formulation is independently validated.

### Edge cases covered

miss, through the centre, just inside/outside the support surface, origin
inside the support (returns zero, matching the backend), shuffled Gaussian
order, transmittance cutoff, `t_near`, `srgb_primitives`.

### Two findings that change the integration

1. `volprim_rf` **detaches the ray**.  Backend ray gradients are exactly zero
   (`test_backend_detaches_ray_gradients`).
2. `srgb_primitives=True` applies Mitsuba's polynomial sRGB curve to the
   accumulated radiance.  It does not clip, but it is invalid above 1 and
   returns **negative** values for large HDR inputs.

## P2 — gradients

| check | result |
|---|---|
| `dL/do` (lateral query-point move) vs central FD | `rtol 1e-4` |
| `dL/dd` vs FD | `rtol 1e-4` |
| `dL/d{centers, scales, quats, opacities, sh}` vs FD | `rtol 2e-4` |
| two overlapping Gaussians (chain through `beta`) | `rtol 2e-4` |
| forward-mode (`torch.func.jvp`) vs reverse-mode | `1e-8` |
| image-level (41×41 ray fan) AD vs FD | `2e-2` |
| `detach_ray=True` | output has no autograd graph (PTIR behaviour) |

The support boundary is a hard mask.  It is not differentiable: a `1e-6`
translation flips a grazing ray in or out of the candidate set
(`test_support_boundary_is_not_differentiable`).  Per-ray derivatives are only
meaningful away from that measure-zero set; the image-level test shows the
integral is well behaved.

## P3 — controlled near-field scenes

Estimator shared by both sides:
`E(p) = (A/N) sum_k L(p, w_k) cos_r cos_e / r^2`, with a deterministic
`12 x 12` grid on the emitter.  Support mode `sigma3`.

### A. Finite rectangular emitter (0.8 x 0.8 at z = 1, `L_e = 1`)

| probe x | E physical | E 3DGS | rel |
|---|---|---|---|
| -0.60 | 0.328147 | 0.325977 | 6.6e-3 |
| -0.30 | 0.456428 | 0.453421 | 6.6e-3 |
| 0.00 | 0.512014 | 0.508737 | 6.4e-3 |
| +0.30 | 0.456428 | 0.453421 | 6.6e-3 |
| +0.60 | 0.328147 | 0.325977 | 6.6e-3 |

Spatial variation is recovered (centre 0.512 vs edge 0.328) and the residual is
a constant 0.65% — the finite thickness/opacity of the emitter slab
(`L_gs ≈ 0.9935 L_e`).

### B. Opaque blocker at z = 0.5

| blocker scale | n Gaussians | worst rel | far-probe rel |
|---|---|---|---|
| 0.008 | 3 024 | 3.6e-1 | 5.0e-2 |
| 0.004 | 11 718 | 2.4e-1 | 2.0e-2 |

The error is **representation**, not query: it falls monotonically as the
Gaussians shrink.  A volumetric Gaussian occluder has a soft edge of width
~3 sigma, so rays that physically miss the blocker are still attenuated.  The
worst probe is the shadow centre, whose irradiance comes from the emitter
directions closest to the blocker edge.

This is a real constraint on the project: **sharp shadows require small
Gaussians or a hybrid surface representation**, not just a better query.

### C. HDR small source

| probe | L bright | L dark | ratio |
|---|---|---|---|
| x = 0.0 | 99.88 | 8.78e-3 | 1.14e4 |
| x = 0.3 | 8.5e-3 | 8.9e-3 | 1.0 |
| x = 0.6 | 8.7e-3 | 8.8e-3 | 1.0 |

`L_e = 100` survives (expected 99.9 after three opacity-0.9 layers); the dark
surround stays at `1e-2`.  Nothing is clipped, and the ratio is ~11 000, not 1.

## P4 (reduced) — recovering the environment only

`experiments/p4_recover_env.py`.  Ground truth: a 5x5x3 Gaussian area light
plus a dark fill; 96 probe rays (6 positions x 16 directions); initialisation
perturbed in centres, opacity and SH.  Adam, 400 iterations, no regularisation.

| variant | MSE init | MSE final | SH MAE | opacity MAE | centre MAE |
|---|---|---|---|---|---|
| SH only | 5.6e-2 | 1.3e-3 | 0.80 | 0.35 | 0.032 |
| SH + opacity | 5.6e-2 | 7.5e-4 | 0.45 | 0.23 | 0.032 |
| SH + opacity + centres | 5.6e-2 | 4.1e-6 | 0.58 | 0.27 | 0.156 |

The radiance fit improves by four orders of magnitude while the parameters
drift *away* from the truth (centre MAE grows from the 0.032 perturbation to
0.156).  This is the ambiguity the plan warns about: a small set of probe rays
does not identify a Gaussian environment.  The full P4 needs many views,
regularisation and the material/geometry priors, and must report parameter
errors, not only image error.

## Round 2

### 2.1 `t_near` is an origin shift, and radiance is conserved along a ray

`NeRFEmitter` applies `near` as `p = o + t w`, not as a mask.  Our emitter now
does the same, so `dL/dt` flows through autograd and, when `t` comes from the
bounding region, carries its dependence on `o` and `w`.

Measured property: in the peak-response model the density is evaluated at the
closest-approach point, which does not move when the origin slides along the
ray.  Hence `dL/dt = 0` away from candidate-set changes
(`test_t_near_shift_conserves_radiance_along_the_ray`).

This is a special case of a general fact, not a general property of
position-dependent fields: in vacuum, with no emission, absorption or
scattering and no surface crossing, `w^T grad_x L_i = 0`, while the transverse
derivative can be non-zero.  The near-field signal is therefore carried by the
lateral origin gradient.  The `t_bar` term that `diff-sdf` drops is zero for
this model, but it is not zero in general (e.g. across a surface or in an
emitting/absorbing medium), so the bridge must still implement it.

### 2.2 Generalisation and position gradients

`experiments/round2_generalization.py`.  Probes split by position (x < 0 train,
x > 0 test), 100 directions each; fit on train only; 3 initialisations.

| metric | mean | max |
|---|---|---|
| train radiance rel. error | 5.9e-3 | 7.0e-3 |
| test radiance rel. error | 2.2e-1 | 2.3e-1 |
| **train position-gradient rel. error** | **3.6e-1** | 3.7e-1 |
| **test position-gradient rel. error** | **9.3e-1** | 9.4e-1 |
| centre MAE (init 0.032) | 0.117 | 0.123 |

This is the central negative result of the round: **a 0.6% radiance fit does
not imply correct position gradients** — the gradient error is already 36% on
the *training* rays and 93% on held-out rays.

Interpretation (corrected): this is *not* a backpropagation bug.  P2 already
showed AD matches finite differences of the *fitted* function.  What the 93%
says is that the fitted function's spatial variation differs from the true
field's.  Whether that matters is a separate question — it must be judged on
the final shading derivative and on geometry recovery, not on the per-ray
gradient alone.  Parameter drift is a symptom, not the criterion.

Caveat: this is a deliberately small probe set with no regularisation.  It
shows that radiance-only fitting is insufficient, not that no regularised
scheme can work.

### 2.3 Minimal target recovery with a gradient ablation

`experiments/round2_recovery.py`.  Target: a plane at height `h` (silhouette
fixed, normal constant), lit by a fixed GS area light; 16x16 image, 32 cosine
samples per pixel.

| experiment | result |
|---|---|
| albedo, `h` fixed | recovered to `4.9e-4` max abs error (init 0.4/0.3/0.25) |
| height, albedo fixed, gradients on | `0.150112` vs GT `0.15` (`1.1e-4`) |
| height, albedo fixed, `detach_ray=True` | stuck at `0.0`, error `0.15`, `dMSE/dh = 0` |
| unseen-camera image error | `3.4e-5` |

The ablation is a pure gradient ablation, not a change of the forward model.
Verified in `test_detach_preserves_forward_image`:

* same height and samples -> images are bit-identical with and without
  `detach_ray`;
* changing the height changes the forward image identically in both modes;
* finite differences are non-zero, AD matches them when gradients are enabled,
  and is exactly zero when the ray is detached.

So `detach_ray` removes only the derivative information; the forward image
still depends on height numerically.

### 2.4 Final shading and error decomposition

`experiments/round2_shading.py`.  Plane receiver, one shared area-sampling
estimator; only one component is swapped at a time.

| scene | material | representation | sample-count difference (N=16 vs 144) | interface |
|---|---|---|---|---|
| A area light | diffuse | 6.3e-3 | 7.1e-2 | 9.2e-4 |
| A area light | GGX r=0.4 | 6.5e-3 | 2.2e-1 | 1.1e-3 |
| B blocker | diffuse | 7.2e-2 | 2.6e-1 | 9.4e-4 |
| B blocker | GGX r=0.4 | 4.4e-2 | 2.9e-1 | 1.2e-3 |
| C HDR | radiance | `L=99.88` (target 100), ratio 9988 | — | — |

The interface error is ~1e-3 everywhere, i.e. the query is not the bottleneck.
The third column is a *sample-count difference*, not a converged noise
estimate: a dedicated convergence check (round 3) gives 1.6% of the signal
energy at 512 cosine samples and 0.59% at 2048 against a deterministic
quadrature reference.  The representation error is
sub-1% for the clean area light and 4–7% once the volumetric blocker is
involved, consistent with §2.5 below.

### 2.5 P3-B attribution, tightened

The 36% → 24% improvement with smaller blocker Gaussians is consistent with
"representation resolution matters", but it does not isolate the cause: coverage
density, opacity, truncation and inside-origin culling all change together.

A proper diagnostic (not yet run) needs:

1. three or more scales with the Gaussian count adjusted so that coverage and
   total opacity stay fixed,
2. the same GS scene queried by both our implementation and the real backend,
3. both compared against a *mesh* blocker physical reference,
4. bright / dark / boundary errors reported separately, plus truncation and
   sample-count sweeps.

Only if (2) agrees and (3) improves monotonically with resolution can the
residual be attributed to representation.  A hybrid surface representation is
not justified by the current evidence.

### 2.6 Cross-framework bridge (executed)

`gs_env/bridge.py` wraps the query with `dr.wrap(source="drjit",
target="torch")`; `tests/test_bridge.py` compares Dr.Jit reverse-mode gradients
with central differences on the ray origin and direction.

Setup that made this possible: LLVM 18.1.8 for Windows, with
`DRJIT_LIBLLVM_PATH` pointing at the **full path of `LLVM-C.dll`** (a directory
is not accepted), then `mi.set_variant("llvm_ad_rgb")`.

Two findings:

1. Dr.Jit 1.1.0 + LLVM 18.1.8 cannot JIT `Array3f` constants
   (`Failed to materialize symbols: __ymm@...`).  Scalar `Float` arrays work.
   The bridge therefore flattens origins/directions into six `Float` arrays;
   gradients still flow through `dr.wrap`.
2. With that flattening, Dr.Jit reverse-mode gradients agree with central
   differences to `rtol 2e-3` (float32) for both `dL/do` and `dL/dd`.

Without the LLVM DLL the test skips cleanly; `cuda_ad_rgb` would additionally
need a CUDA-enabled PyTorch (the installed build is XPU-only).

### 2.7 Round 3: does a *learned* environment mis-recover the target geometry?

`experiments/round3_learned_env.py`.  Same plane-height task as §2.3, but the
environment is swapped.  Four groups, same observation budget (about 400 probe
rays) except where noted:

| group | environment |
|---|---|
| A | true GS environment (control) |
| B | learned from radiance only, 3 positions |
| C | as B, Gaussian geometry frozen (opacity + SH only) |
| D | as B, 5 positions, same total ray count |

Diagnostic loss curve uses a deterministic emitter quadrature (32x32 over
`[-0.45, 0.45]^2`, which covers the Gaussian support); reference image at
48x48.  Convergence: 24x24 vs 96x96 differs by `2.7e-3` of the signal energy (the
per-h curve itself uses 32x32),
while the 32-sample cosine estimator used by the optimiser differs from the
quadrature by `3.0e-1` — the earlier `h* = 0.14` was estimator noise.

| group | h* (coarse quad) | h* (MC) | `dI/dh` rel err | sign agree | `dL/dh` at 0.15 | recovery error (h0 = 0.00 / 0.05 / 0.25) |
|---|---|---|---|---|---|---|
| A | 0.1500 | 0.1500 | 0.000 | 1.000 | +0.000 | 0.0013 / 0.0008 / 0.0013 |
| B | 0.1500 | 0.1500 | 0.637 | 0.899 | +0.888 | 0.0052 / 0.0069 / 0.0058 |
| C | 0.1500 | 0.1500 | 0.331 | 1.000 | -0.013 | 0.0015 / 0.0009 / 0.0011 |
| D | 0.1500 | 0.1500 | 0.602 | 0.925 | +0.956 | 0.0048 / 0.0071 / 0.0061 |

`dL/dh` is `2 * sum((I - I_ref) * J)` with the cosine-MC N=32 estimator and
the per-pixel `J = dI/dh` of the same estimator (derivative of the *sum* of
squared errors, not the mean; the sign is what matters).

Reading (the coarse grid cannot resolve the minimum; see §2.8 for the fine
scan and the corrected interpretation):

* **The true optimum moves by at most 0.002.**  Fine quadrature minima are
  A 0.1500, B 0.1481, C 0.1503, D 0.1508.
* **The optimiser reaches its own loss minimum.**  The cosine-MC minima are
  A 0.1500, B 0.1440, C 0.1500, D 0.1445, and the endpoints coincide with
  them; AD and central differences there are ~1e-5.  "Gradient descent cannot
  reach the global solution" is withdrawn.
* **The estimator, not the environment model, dominates the recovery bias**
  (0.004-0.006 vs <=0.002).  B moves from the quadrature minimum 0.14810 to the
  32-sample minimum 0.14399, a shift of -0.00411 **under this sampling setting**;
  because the convergence experiment re-renders the observation at each sample
  count and seed, this is not a fixed-image measurement.  Fixing one
  independent high-precision reference image is the next check.
* **Freezing the environment geometry restores both the MC minimum (0.150) and
  the recovery (~1e-3).**  Wider observation coverage does not help.
* The task-level consequence — constrain environment geometry while recovering
  the target — is confirmed directly in §2.9 by the free/freeze/prior
  comparison on an SDF target.

Caveats: one scene, one geometry parameter, synthetic radiance supervision,
and a small ray budget.  The result says "free environment geometry biases the
target-geometry gradient", not "the learned environment is unusable".

### 2.8 Fine scan: the bias is the estimator, not gradient descent

`experiments/round3_fine_scan.py` and `round3_quad_check.py`.  Rescan
0.140-0.155 with step 0.00025 using the optimiser's own reference image,
sampling, seed and loss normalisation (cosine MC, N=32, MSE).  The quadrature
re-check uses the same quadrature for the reference and for every height, over
`[-0.6, 0.6]^2` (the learned support reaches 0.456).

| group | MC vertex | quadrature vertex | AD at MC argmin | central difference |
|---|---|---|---|---|
| A true | 0.14999 | 0.15000 | 0.0 | 3.6e-6 |
| B learned, free geometry | 0.14399 | 0.14810 | +2.0e-5 | -5.7e-5 |
| C learned, geometry frozen | 0.15004 | 0.15034 | -1.7e-5 | -1.5e-5 |
| D learned, wide coverage | 0.14447 | 0.15080 | +1.5e-4 | +2.4e-5 |

Reading:

* **The optimiser reaches its own loss minimum.**  The round-3 endpoints
  (B 0.1431-0.1448, D 0.1429-0.1452) coincide with the MC minima, and the AD
  and central-difference derivatives there are ~1e-5.  The earlier
  "gradient descent cannot reach the global solution" is therefore withdrawn.
* **The environment representation shifts the true optimum by <= 0.002.**
  Quadrature minima: A 0.1500, B 0.1481, C 0.1503, D 0.1508.  The 48x48 spot
  check confirms the minimum is near 0.15 for B and D.
* **The finite-sample estimator shifts it by 0.004-0.006.**  B and D move from
  ~0.150 to 0.144 in the cosine-MC loss, which is what the optimiser minimises.

So the recovery bias is dominated by the variance of the estimator used during
optimisation, not by the environment model.  The environment model contributes
a smaller, opposite-sign shift (B left, D right).

`experiments/round3_mc_convergence.py` confirms it by increasing the sample
count (the observation is re-rendered at the same count and seed):

| group | N=32 | N=128 | N=512 | quadrature |
|---|---|---|---|---|
| B free geometry | 0.14399 | 0.14680 | 0.14781 | 0.14810 |
| C frozen geometry | 0.15004 | 0.14999 | 0.15038 | 0.15034 |

B's minimum moves monotonically towards the quadrature value as the estimator
converges, while C's stays at 0.150.  A lower-variance query estimator during
optimisation (more samples, or emitter importance sampling) is therefore the
first thing to try, before changing the environment parameterisation.

### 2.9 SDF target recovery with environment constraints

`experiments/round4_sdf_recovery.py`.  Target: sphere SDF `|p-c| - r` with
`c = (0,0,z0)`, two parameters (`z0 = 0.15`, `r = 0.22`).  Four near-orthographic
training views, two held-out views, soft silhouette coverage, LBFGS.

The environment is initialised **at the truth** in the constraint comparison,
so that the only variable is the constraint itself:

| method | z0 | r | parameter error | centre drift | held-out MSE |
|---|---|---|---|---|---|
| true | 0.1501 | 0.2199 | 1e-4 | 0 | 2.1e-10 |
| freeze | 0.1501 | 0.2199 | 1e-4 | 0 | 2.9e-10 |
| freeze, ray gradient cut | 0.1501 | 0.2199 | 1e-4 | 0 | 2.9e-10 |
| prior (lambda=10) | 0.1501 | 0.2199 | 1e-4 | 0 | 1.4e-10 |
| free | 0.1537 | 0.2163 | 3.7e-3 | 0.0061 | 6.8e-7 |

Free environment geometry drifts by 0.006 and degrades the target parameters by
37x **at the same iteration budget**; the free run was still converging (loss
5.97e-7 at iteration 30, 4.19e-7 at 39, a 30% drop), so the endpoint difference
is a budget-matched comparison, not a converged gap.  Freezing or a strong
prior keeps the environment at the truth and the target at 1e-4.

The free-group error is almost a pure trade between the two parameters:
`z0 + 0.0036592`, `r - 0.0036582`, so the sphere top `z0 + r` is off by
`1.0e-6` while the bottom `z0 - r` is off by `7.3e-3`.  These views and this
illumination constrain the top strongly and the centre/radius separately
weakly.  Reporting only `|z0 - z0*|` and `|r - r*|` hides this cancellation;
the top/bottom decomposition should be reported alongside.

Initialisation sensitivity (separate, environment perturbed **jointly** by
centres 0.02, opacity 0.6x, SH 0.4x): even with the environment **fixed** at
that initialisation, the target recovery fails (`z0` error 0.086, `r` error
0.103); `freeze` fails identically (0.087 / 0.103).  This is a joint
perturbation: it does not separate light position, brightness and opacity as
causes.  So a good environment
initialisation is a separate and stronger requirement than the constraint:
the environment must be fitted from the images, not merely perturbed.

**Position-gradient ablation.**  `freeze_detach` repeats `freeze` with the
environment query's ray gradient cut, keeping the SDF silhouette and normal
gradients: `z0 = 0.1501`, `r = 0.2199`, parameter error 1e-4, held-out 2.9e-10
— identical to `freeze`.  Within this sphere setting, the near-field
illumination gradient is **not** what carries the geometry information; the
remaining signal is the silhouette and the normal-dependent shading.  This is
a statement about this setting, not about SDF targets in general.  The plane-height experiment in §2.3 isolated the
near-field term precisely because a plane's silhouette is fixed.  This
qualifies the earlier motivation: the near-field gradient is necessary when
the silhouette is uninformative, not in general.

Caveats: the clean comparison starts at the true environment, which isolates
the constraint; the image-derived initialisation is exercised separately in
§2.10; the
sphere is an analytic SDF (voxel grid next).

### 2.10 Environment fitted only from training images (round 5)

`experiments/round5_image_env.py`.  Scene: a Gaussian shell (bright patch +
dim surround) around a sphere SDF; 8 training views, 2 held-out, 12x12.  The
environment is pre-fitted from the **background pixels of the training views
only**, then the target (`z0`, `r`, albedo) is recovered with the environment
fixed.  The target mask comes from the true geometry here; the real task would
use segmentation.

Environment initialisation record (needed to migrate to the original scene):
the shell is **procedural** — 120 Gaussians on a Fibonacci sphere of radius
2.5, isotropic scale 0.18, opacity 0.95, SH DC from radiance 1.0 (bright patch,
cos > 0.85 around +x) or 0.02 (surround).  The pre-fit starts from
`perturb_env(true, seed=0)`: centres + N(0, 0.15), scales x U(0.8, 1.2),
opacity x 0.8, SH x 0.6.  **The initial centres, scales and shell radius
therefore come from the true procedural shell, not from images.**  In the
original scene the equivalent input must come from a splatting reconstruction
or a coarse environment estimate.

Environment pre-fit:

| metric | value |
|---|---|
| fit loss | 3.8e-3 -> 3.9e-5 (6 s) |
| background relative error, train | 0.112 |
| background relative error, held-out | 1.259 |
| target illumination error at true geometry | 0.386 |

Target recovery:

| environment | z0 | r | albedo | top err | bottom err | held-out | relight | time |
|---|---|---|---|---|---|---|---|---|
| oracle | 0.1500 | 0.2200 | [0.699, 0.651, 0.599] | 3.7e-5 | 2.7e-5 | 1.1e-9 | 1.1e-9 | 572 s |
| image-fitted | 0.1518 | 0.2162 | [0.456, 0.422, 0.388] | 2.1e-3 | 5.6e-3 | 1.0e-4 | 5.0e-5 | 2265 s |

Reading:

* The oracle control recovers shape and albedo essentially exactly (albedo
  within 0.002), so the target optimiser and the query are not the bottleneck.
* The image-fitted environment overfits the training background (0.112),
  does not generalise (1.259 on held-out views) and provides 38.6% illumination
  error to the target.
* The target recovery then absorbs that error into the albedo: 0.456 vs 0.70,
  i.e. 35% too dark, with shape errors 2-6e-3.  This is the lighting/albedo
  ambiguity in action: the images are fit, but the decomposition is wrong.
* Held-out and relighting errors are small in absolute terms but 1e4-1e5 times
  the oracle.

Conclusion: after the query and the target optimiser are validated, **the
bottleneck moves to the environment pre-fit from images**.  The next round
should improve it (more views / higher resolution, coverage-aware ray
selection, a lower-variance environment estimator) and then repeat this
comparison.  This is the direct evidence the plan asks for: an environment
learned only from training images must be validated on held-out illumination
before it can support the original NeRF-Emitter task.

Caveats: synthetic scene, ground-truth target masks, 8 views at 12x12, and no
comparison with the original NeRF Emitter yet (it needs the full nerfstudio /
CUDA stack).

### 2.11 Brightness diagnostic: the illumination error is not a global scale

`experiments/round5_brightness_diag.py`.  True geometry and material are used
only for this diagnostic.  A single scalar `g` is fitted on the training
views' target foreground and applied unchanged to held-out views.

| metric | value |
|---|---|
| fitted global `g` | 0.7237 (`1/g = 1.3817`) |
| illumination error, train | 0.3864 -> 0.2817 |
| illumination error, held-out | 0.3992 -> 0.2839 |
| per-view `g` | 0.14 ... 1.10, spread 0.955 |
| weighted ratio after correction, bright side | 0.64-0.68 |
| weighted ratio after correction, terminator | 1.8-3.9 |
| weighted ratio after correction, dark side | 2.7-5.1 |
| mean absolute residual, bright side | 1.3-1.7e-2 |
| mean absolute residual, dark side | 1.2-1.4e-2 |

The dark-side ratio is inflated by a small denominator; the *absolute*
residual is comparable to the bright side (~1.3e-2 on both), so localisation
should use both quantities.

Reading:

* A global scale removes only about 27-29% of the error; a large spatial
  residual remains.
* Different views need brightness factors that differ by up to 8x, so the
  fitted environment is wrong in a direction-dependent way, not merely too
  bright.
* The recovered albedo ratio is 0.649, while the best global image correction
  is `g = 0.724`.  In a fixed-geometry Lambertian model a pure global
  illumination error `k` gives both an image correction factor and a
  compensated albedo ratio equal to `1/k`, so the two should coincide.  They
  differ (0.649 vs 0.724), and the bright/dark weighted ratios after correction
  have opposite signs (0.65 vs 4.7), which directly supports a spatial error.
  `1/g = 1.382` is the reciprocal of the best global correction factor, not a
  statement that every direction is 1.382x brighter.

Per the decision rule, the next step is **not** a new shading sampler: it is to
check which training cameras see the bright source and how much of the target's
incident directions are constrained by background observations, comparing the
benefit of more views against higher resolution.  (Increasing the hemisphere
shading samples cannot add bright-source information that the background rays
never observed; the train/test background error ratio is 0.112 / 1.259 = 11.2.)

### 2.12 Fixed image-fitted environment vs joint update

`experiments/round5_joint.py`.  Both groups start from the same perturbed
environment initialisation and see the same full images (target **and**
background radiance).  A pre-fits the environment from background rays and
freezes it; B updates environment opacity + SH (geometry frozen) and the target
(`z0`, `r`, albedo) jointly, with background supervision retained.  40 LBFGS
iterations each.

| group | z0 | r | albedo ratio | Hausdorff | top err | bottom err | held-out illum | relight | time |
|---|---|---|---|---|---|---|---|---|---|
| A fixed | 0.1353 | 0.2340 | 0.600 | 0.0287 | 6.1e-4 | 2.9e-2 | 0.187 | 0.086 | 717 s |
| B joint | 0.1541 | 0.2230 | 0.482 | 0.0071 | 7.1e-3 | 1.2e-3 | 0.273 | 0.160 | 393 s |

The sphere centre moves only along `z`, so the symmetric Hausdorff distance
between two spheres is exactly `|dz0| + |dr|`: A 0.0287, B 0.0071 (**-75%**).
B has the smaller centre and radius errors; A's accurate top comes from a low
centre plus a large radius cancelling.  **By geometry, B is better; by albedo
and relighting, A is better.**

Reading:

* The joint update does **not** pull the albedo back; it pushes it further
  down (0.482 vs 0.600) and increases the held-out illumination and relighting
  errors.
* The environment radiance can absorb the target's albedo, so joint
  optimisation reproduces the lighting/albedo ambiguity *inside* the
  optimisation.  Background supervision constrains only the directions the
  background rays observe; the target's illumination directions remain
  under-constrained.
* The two-stage pre-fit + freeze is better on the illumination, relighting and
  albedo metrics.  The shape is split: A gets the top (6e-4) and B the bottom
  (1e-3), the same `z0`/`r` cancellation as §2.9.
* Conclusion: the update rule is not the blocker.  The environment
  observability/geometry is, so the next step is the environment pre-fit
  (coverage, more views vs higher resolution), then repeat this comparison.

Caveats: both groups freeze the environment geometry at the perturbed
initialisation (the plan's group B updates radiance and target material); a
geometry-updating variant is not run.  40 iterations, losses not necessarily
converged.

### 2.13 Coverage experiment: observation is necessary but not sufficient

`experiments/round6_coverage.py`.  Stage 1 weights each environment Gaussian by
its contribution to the target's shading rays and counts how many training
cameras' background pixels observe it (contribution above 1e-4 of that
camera's maximum).  The true environment is used only for this diagnostic.

| training cameras | weight from 0 cams | 1 cam | >= 2 cams | never observed |
|---|---|---|---|---|
| 8 (baseline) | 0.270 | 0.344 | 0.386 | 54 / 120 |
| 32 | 0.072 | 0.001 | 0.927 | 43 / 120 |

Elevation breakdown with 8 cameras (shell direction z):

| z band | target weight | unobserved fraction |
|---|---|---|
| [0.6, 1.0] | 0.047 | 100% |
| [0.2, 0.6] | 0.339 | 31% |
| [-0.2, 0.2] | 0.397 | 27% |
| [-0.6, -0.2] | 0.196 | 1% |

Stage 2, same raw-pixel budget (environment pre-fit only):

| setting | views | res | raw pixels | fit loss | held-out illum | bright abs | dark abs |
|---|---|---|---|---|---|---|---|
| 8x12 | 8 | 12 | 1152 | 3.8e-3 -> 3.9e-5 | 0.517 | 1.41e-2 | 2.06e-2 |
| 32x12 | 32 | 12 | 4608 | 6.3e-3 -> 9.3e-5 | 0.528 | 1.96e-2 | 1.59e-2 |
| 8x24 | 8 | 24 | 4608 | 4.1e-3 -> 7.5e-5 | 0.491 | 1.25e-2 | 2.00e-2 |

Reading:

* More azimuthal views **do** improve coverage: the unobserved target weight
  falls from 27.0% to 7.2% and the >=2-camera weight rises from 38.6% to
  92.7%.  The 8x24 setting has the same cameras as the baseline, so its
  coverage is essentially unchanged (0.267 / 0.335 / 0.398 with the same
  1e-4 threshold).
* Adding views **redistributes** the error: 32x12 vs 8x12 lowers the dark
  absolute residual by about 23% but raises the bright one by about 39%.
  Bright and dark sides must therefore be reported separately for the
  downstream albedo recovery.
* The coverage number is a **visible-contribution weight**, not a measure of
  parallax or of whether the images identify Gaussian position, opacity and
  radiance; and it counts only the true environment's contributions, so it
  cannot see light the fitted model produces in dark directions.  The
  attribution below is therefore a priority, not a proof.
* But the held-out target illumination error does **not** improve (0.528 vs
  0.517), and higher resolution improves it only slightly (0.491) without
  changing coverage.
* Therefore coverage is necessary but not sufficient: **the fit of the
  observed light is now the bottleneck**, not how many cameras see it.  The
  remaining unobserved part is concentrated in the top band (100% unobserved,
  weight 4.7%), which elevation-diverse cameras would address; but the
  observed 92.8% is still fit badly enough to leave a ~0.5 illumination error.
* Next: improve the environment fit (representation, optimizer,
  regularisation) and add elevation diversity for the top band, then repeat
  this comparison.  This is the branch the plan describes as "coverage is
  already high and the dark side is still too bright".

Caveat: the initialisation still inherits the true shell's positions/scales
(§2.10); the coverage comparison should be repeated with an image-only
initialisation before migrating to the original scene.

### 2.14 Image-derived initialisation and a true-geometry control

`experiments/round7_image_init.py`.  Training input: 8 views at 24x24.  The
image initialisation back-projects background pixels onto a shell whose radius
comes from the camera layout (2.5), bins them (24 x 12), and takes the observed
pixel radiance as each bin's constant radiance; the 216 empty bins are filled
by a dim coarse shell (recorded prior).  No true shell position, scale or
bright-patch location is used.

| setting | illumination rel | bright abs | dark abs |
|---|---|---|---|
| image init, as initialised | 0.356 | 2.63e-2 | 5.67e-3 |
| image init, after 250-iter pre-fit (39 s) | 0.324 | 2.46e-2 | 4.37e-3 |
| true geometry, dim prior on unobserved (66/120 observed) | **0.062** | 8.62e-3 | 2.09e-3 |
| true geometry, true radiance on unobserved | ~0 | — | — |
| baseline (perturbed-truth init, 8x24 pre-fit, §2.13) | 0.491 | 1.25e-2 | 2.00e-2 |

Reading:

* The image-derived initialisation, without any true-shell prior, already beats
  the perturbed-truth initialisation on the overall error (0.356 vs 0.491) and
  on the dark side, but is worse on the bright side: the binning blurs the
  bright patch.
* The true-geometry control is decisive: with accurate positions, scales and
  opacities and only the observed radiance (66 of 120 Gaussians), the target
  illumination error is **6.2%**; with the true radiance on the 54 unobserved
  Gaussians it is essentially zero.
* Therefore the background observations *can* constrain the observed light
  well enough.  The image initialisation's ~32% error is **spatial
  initialisation and opacity**, not radiance observability.
* Next: finer bins / better scale and opacity, or optimise geometry from the
  image initialisation on the observed rays, then repeat the sphere recovery.

Sphere recovery with each environment fixed (8x12 full images, 40 LBFGS
iterations, `experiments/round7_recovery.py`):

| environment | albedo ratio | Hausdorff | held-out illum | relight | time |
|---|---|---|---|---|---|
| oracle | 0.998 | 6e-5 | 1.1e-9 | 1.1e-9 | 572 s |
| perturbed-truth pre-fit (baseline) | 0.600 | 0.0287 | 0.187 | 0.086 | 717 s |
| image-derived init | 0.602 | 0.0725 | 0.574 | 1.350 | 4454 s |

The image-derived environment does **not** improve the sphere recovery: the
albedo ratio is unchanged (0.60), the shape is 2.5x worse and relighting 16x
worse.  Together with the 6.2% true-geometry control this says the image
init's coarse spatial representation (24x12 bins, scale 0.3, blurred bright
patch) is the blocker — not the radiance observability.  The next step is a
finer spatial initialisation (or optimising geometry from the image init on
the observed rays) before repeating this recovery.

Caveat: the shell radius and bin scale are priors derived from the camera
layout; the true radiance is used only in the control's oracle variant.

### 2.15 Metric definitions and round-8 cheap experiments

**Metric definitions (checked in the scripts).**  Every `rel_l2` in this
document is a **squared-norm ratio**, `sum((a-b)^2) / sum(b^2)`; the norm ratio
is its square root.  The true-geometry control's `0.062` is therefore a
`0.249` norm error (24.9%), the image init's `0.324` a `0.569`, the baseline's
`0.491` a `0.701`.  The oracle row's earlier `1.1e-9` came from an MSE over
full test views; under the common target-mask formula it is ~0, so the oracle
row should be read as "~0", not compared digit-for-digit.

**Cheap experiments** on the existing 8x24 background observations:

| experiment | illumination rel_mse | rel_norm | bright abs | dark abs |
|---|---|---|---|---|
| image init (assigned radiance) | 0.3557 | 0.5964 | 2.63e-2 | 5.67e-3 |
| 1. radiance re-solved on the same 288 Gaussians | **0.1704** | **0.4128** | **1.65e-2** | 5.39e-3 |
| 2. bright bins refined (threshold 0.1, x4, scale/2) | 0.4296 | 0.6554 | 2.99e-2 | 5.82e-3 |

Candidate selection on the 8x12 recovery images (direct per-channel albedo
least squares, 7x7 scan around the truth):

| candidate | best shape loss | best (z0, r) | illum norm |
|---|---|---|---|
| image init | 0.186 | (0.170, 0.220) | 0.596 |
| radiance re-solved | **0.149** | **(0.150, 0.220)** | **0.413** |
| bright refined | 0.226 | (0.170, 0.220) | 0.655 |

Reading:

* **The radiance assignment is a significant part of the gap.**  Re-solving
  the radiance on the *same* geometry halves the illumination error and moves
  the shape-loss minimum back to the true `(0.150, 0.220)`.
* The bright patch is diluted by bin averaging: the maximum bin radiance is
  `0.444` against a true `1.0`, which explains the bright-side residual.
* The naive bright-bin split (4 sub-bins, half scale) hurts; a better spatial
  refinement is still needed.
* By the plan's selection rule the radiance-re-solved candidate is the one to
  run long: lower bright-side error and a shape minimum at the truth.

**Long recovery with the radiance-re-solved environment** (8x12 full images,
40 LBFGS iterations):

| environment | albedo ratio | Hausdorff | illum norm | relight norm | time |
|---|---|---|---|---|---|
| oracle | 0.998 | 6e-5 | ~0 | ~0 | 572 s |
| baseline (perturbed-truth pre-fit) | 0.600 | 0.0287 | 0.432 | 0.293 | 717 s |
| image init | 0.602 | 0.0725 | 0.758 | 1.162 | 4454 s |
| radiance re-solved | 0.602 | 0.0538 | 0.772 | 0.408 | 3507 s |

Direct shape loss for the radiance-re-solved environment (8x12, per-shape
optimal albedo): truth `(0.15, 0.22)` = 0.1487; the LBFGS endpoint
`(0.1326, 0.2565)` = 0.2090; `(0.17, 0.22)` = 0.1602.  The global minimum is at
the truth, but LBFGS from the fixed initialisation `(0.05, 0.16)` stops at a
higher local point.

Reading:

* The radiance re-solve improves relighting (1.162 -> 0.408) and Hausdorff
  (0.0725 -> 0.0538), but not beyond the baseline (0.293 / 0.0287).
* The candidate scan correctly identifies the global minimum; the LBFGS
  failure is a **target initialisation / local-minimum** problem, not the
  environment representation.
* Next: initialise the target from the candidate scan (or multi-start) and
  improve the bright-patch spatial refinement (the naive split hurts).

### 2.16 Head scene: environment GS checkpoint and fixed-geometry shading

Data: the official `head.zip` (instant-ngp, 200 views, 512x512 linear HDR EXR,
`x_fov = 90`, OpenGL camera-to-world, `scene_scale = 0.3333`, masks 0 =
background).  `env.exr` is the staircase environment (512x1024, Z-up
equirectangular: `u = atan2(d.y, -d.x)/2pi`, `v = acos(d.z)/pi`); its
correlation with the background pixels of view 0 is **0.896**.

Environment checkpoint (`results/head_env_assigned.pt`): a 96x48 shell of 4608
Gaussians at radius 10, radiance assigned from the background pixels of 16
training views (stride 8); 4209 bins filled, 399 from a dim prior.  The
radiance re-solve (round 8) was tried and **rejected** here: it overfits the
training rays (irradiance mean error 2.05 vs 1.56, `Egs/Egt` 1.59 vs 1.36).

Irradiance against the GT environment map (64 normals x 256 cosine samples):

| metric | value |
|---|---|
| median relative error | **0.141** |
| mean relative error | 1.555 |
| `Egs / Egt` (global) | 1.356 |

Fixed-geometry held-out shading (frame 180, 48x48, 12 hemisphere samples,
initial SDF `sdf-data-.vol`, constant albedo, self-occlusion via SDF shadow
rays; GT env map as oracle):

| metric | raw | scale-normalized |
|---|---|---|
| mean relative error | 0.311 | 0.260 |
| median | 0.174 | 0.155 |
| bright side (GT q80+) | 0.150 | 0.186 |
| dark side (GT q20-) | 0.527 | 0.398 |
| `Egs / Egt` | 1.126 | — |
| corr(GS, GT) | 0.679 | — |
| corr(GS, observed) | 0.209 | — |
| corr(GT, observed) | 0.315 | — |

Reading:

* The GS environment reproduces the target illumination pattern with
  `corr = 0.68` and a 13% global brightness bias; the bright side is within
  15-19%, the dark side 40-53%.
* The correlation with the observed image is low for both the GT and the GS
  shading (0.31 / 0.21).  That only says both fixed shadings differ from the
  photograph; it cannot be attributed entirely to the initial geometry and
  constant albedo, and it is not evidence about the environment alone.
* Self-occlusion is soft **in this measurement**: `n_shadow = 1`, one frame,
  48x48, 12 hemisphere samples per pixel.  A few blocked directions that point
  at a bright source can still produce a visible shadow, and the paper reports
  a head shadow on the shoulders/chest; this result must not be generalised.
  The chest region appears as the dark side here.  This run used a shadow-ray
  offset of 1e-3, which leaves the ray inside the coarse hull for ~55% of the
  samples; the corrected offset (1e-2) is used in §2.17/§2.18, and the §2.16
  numbers should be read as a first pass.
* Next: use the GT/optimised geometry and albedo from the original pipeline
  for a like-for-like shading comparison, and then the first same-task
  comparison with the original NeRF Emitter (shape Chamfer, relighting,
  total time).

Caveats: 16 training views at stride 8; the environment is a shell at radius
10 (all 4608 centres at radius 10, uniform scale 0.3927, opacity 0.95), so the
emitting distance is fixed by the shell radius and per-pixel background detail
is not reproduced.  Agreement with `env.exr` validates the direction
convention and the illumination near the object centre, not the true incident
light at the top of the head, the shoulders or the chest.  The geometry is the
initial SDF and the albedo is constant.

### 2.17 Shared proxy geometry for the three-lighting test

The shipped initial SDF is a pre-optimisation shape: its silhouette IoU against
the masks is only 0.28.  `experiments/head_visual_hull.py` carves a 64^3 visual
hull from the 200 masks (the object rotation per frame is applied when
carving), giving 2.1% occupied voxels.  The frame-180 IoU is 0.505 with the
clean mask (`> 128`); the mean over the 20 eval views is **0.835**.  (The
earlier 0.474 used `mask > 0`, which counts scattered value-1 noise pixels.)
This hull is the shared geometry for the three-lighting comparison
(`experiments/head_three_lighting.py`), which holds the shading points, BSDF,
self-occlusion and sampling fixed and varies only the environment query:

| setting | environment query |
|---|---|
| `map` | `L_map(omega)`, the official environment map (far field) |
| `gs_center` | `L_GS(x_center, omega)` |
| `gs_surface` | `L_GS(x_surface, omega)` |

Results (4 held-out views, 32x32, 16 samples, shadow offset 0.01; relative
error after a per-setting per-channel scale fit):

| frame | rot | map | GS centre | GS surface | chest map | chest centre | chest surface |
|---|---|---|---|---|---|---|---|
| 40 | 0 | 0.939 | 0.937 | **0.873** | 0.0569 | 0.0517 | **0.0386** |
| 90 | 90 | 0.426 | 0.457 | 0.447 | 0.0062 | 0.0070 | 0.0064 |
| 140 | 180 | 0.839 | **0.853** | 0.927 | 0.0082 | **0.0060** | 0.0068 |
| 190 | 270 | 0.971 | **0.966** | 0.967 | 0.0095 | 0.0089 | 0.0089 |
| aggregate | | **0.794** | 0.803 | 0.804 | 0.0202 | 0.0184 | **0.0152** |

Reading:

* The surface-point query is **not** consistently better overall: 0.804 vs
  0.803 for the centre query, with two frames better, one clearly worse
  (frame 140, where the parallax lands in a different shell bin) and one equal.
* It **does** help the chest/shadow region on aggregate (0.0152 vs 0.0184, a
  17% reduction), driven by frame 40 (0.0386 vs 0.0517).
* The map baseline is the best overall (0.794), so the current shell's
  directional quality is below the official environment map.
* By the plan's decision rule the near-field gain is not stable across views;
  the next environment-modeling investment should go to recovering the actual
  **depth** of the bright sources and surrounding scene from multiple views,
  rather than to further directional fitting on a radius-10 shell.

### 2.18 Same-task comparison on Head (reduced budget)

Two runs on the same 200-view Head dataset and the same 20 held-out views
(indices 9, 19, ..., 189, 198, `eval_mode=fraction 0.1`).  **They are not
like-for-like on the target model**; the budget and the difference are stated
explicitly below.

| | original NeRF Emitter (`sdf-nerfacto`, v3) | GS side (this repo) |
|---|---|---|
| target model | SDF + diffuse BSDF + vMF emitter proposal, jointly optimised | **fixed** visual hull + 96^3 RGB albedo |
| environment | **NeRF emitter** (`nerf_emitter_op`, sampled via 64 vMF lobes) for training/novel view; GT `env.exr` only for relight | GS shell fitted from background pixels; relight uses the GT env map |
| training budget | 256x256 MI res, spp 8, 2320 iters | 180 training views, 32x32 rays, 8 hemisphere samples |
| novel view, full image (tonemapped) | **38.08 dB** (median 38.14) | — (surface pixels only) |
| novel view, foreground (mask > 128) | **39.05 dB** (median 40.76) | **21.53 dB** |
| relight ballroom | **29.94 dB**, SSIM 0.904, LPIPS 0.127 | 15.84 dB |
| relight cathedral_prerotate | **28.85 dB**, SSIM 0.903, LPIPS 0.137 | 17.42 dB |
| relight lythwood | **28.57 dB**, SSIM 0.893, LPIPS 0.118 | 14.80 dB |
| geometry proxy (silhouette IoU, 20 eval views) | **0.981** (mean, std 0.004) | **0.835** (mean, std 0.097) |
| wall-clock | **2 h 58 min** training (01:40-04:38) + evals | 287 s env pre-fit + 363 s albedo/eval = **650 s** (+ ~20 s hull) |

Original-side protocol: the checkpoint `step-000002319.ckpt`; novel-view PSNR
computed here from the 20 rendered EXRs (`results/head_v3/novel_view_fixed3`)
against the GT EXRs, tonemapped `x/(1+x)`; relight numbers are the pipeline's
`metric.json` (masked images).
The novel-view render needed a fix in the fork's eval path: the renderer passed
the eval-split-local camera index to the rotater, whose rotation table is in
train-split order, so every frame with rotation != 0 was rendered at rotation 0
(rotation-0 frames 34-45 dB, rotated frames 20-33 dB).  Mapping each eval frame
to its rotation id first raises the novel-view PSNR from 31.39/28.56 dB
(full/foreground) to **38.08/39.05 dB**.  Training used the correct global
index, and the relight data carries no per-frame rotation, so neither is
affected.
**Environment source audit (v3).**  The method config has
`guiding_type: vmf` and `emitter_xml_path: null`; the Mitsuba scene's
environment is `emitters/vmf.xml` (`type="vMF"`, 64 lobes).  The Python plugin
`VonMisesFisherEmitter` overrides only `sample_direction`/`pdf_direction`; it
**inherits `eval` from `NeRFEmitter`**, which calls `eval_nerf` →
`nerf_emitter_op` → `pipeline.model.get_rgb_for_camera_ray_bundle`.  So the
environment radiance in **training and novel view is the NeRF emitter field**;
the vMF lobes are the sampling/pdf proposal, built in the MI phase from
`extract_light_point_cloud` (which calls `get_point_lights_for_camera_ray_bundle`
→ `nerf_emitter_op`).  The relight eval overrides the guiding to
`emitter_xml` and loads `data/head/scenes/emitters/<env>/scene.xml`
(`<emitter type="envmap">`, the env HDR), so **only relight uses the GT map**.
Hence the 39.05 dB is "NeRF environment + optimised SDF", not "GT map +
optimised SDF".  The relight comparison is environment-oracle on both sides.

| phase | `guiding_type` | `emitter_xml_path` | scene emitter | radiance source | `nerf_emitter_op` |
|---|---|---|---|---|---|
| training | `vmf` | null | `emitters/vmf.xml` (`type="vMF"`, 64 lobes) | NeRF emitter field | **yes** |
| novel view | `vmf` | null | same, params from checkpoint | NeRF emitter field | **yes** |
| relight | `emitter_xml` (overridden) | `data/head/scenes/emitters/<env>/scene.xml` | `type="envmap"` (env HDR) | GT env map texture | no |

GS-side protocol (`experiments/head_same_task.py`): the 64^3 visual hull is
fixed; albedo is a per-voxel least-squares fit over the 180 training views
(`sum obs*S / sum S^2`), 96^3, nearest-filled outside the surface; PSNR is on
surface pixels at 32x32 samples per view, tonemapped.

Ablation — same hull/material pipeline, GS environment replaced by the GT
`env.exr` (oracle): held-out **24.24 dB** vs 21.53 dB.  The **2.71 dB** here is
the map ablation *inside the fixed visual-hull pipeline*; it is a different
condition from §2.19's **7.11 dB**, which is the environment-only gap at the
fixed v3 target (NeRF emitter vs GS surface).  The two numbers must not be
conflated.  The proxy also has a ~2x absolute radiance
bias (mean pred/obs 2.0 with the GS env, 2.7 with the map), so its PSNR is a
lower bound, not a calibrated measurement.

Reading:

* The GS environment is **not** the bottleneck in this comparison.  At the
  object centre it matches the GT env map to `corr = 0.68`, `Egs/Egt = 1.13`
  (§2.16), and swapping it for the oracle map moves the held-out PSNR by
  2.7 dB.
* The 17.5 dB gap to the original is dominated by the target model: the visual
  hull is eroded (IoU 0.835 vs the original's 0.981; it misses the close-up
  views, 0.51 on frame 180),
  the albedo is a 96^3 volume with no roughness/BSDF and no joint refinement,
  and the coarse hull normals make the per-view shading inconsistent.
* **This is not evidence that a 3DGS environment is worse than the original's
  environment representation.**  It is evidence that the fixed-hull proxy is
  much weaker than a jointly optimised SDF+BSDF, with the environment held
  approximately fixed.
* Chamfer is not computable (no GT mesh is shipped).  The earlier 0.474 IoU
  figure used `mask > 0`, which counts the scattered value-1 pixels in the
  mask PNG as foreground; with the clean threshold the mean is 0.835.

### 2.19 Step 1: emitter-only comparison on v3's geometry (no retrain)

Purpose: isolate the environment query from geometry and material.  v3's SDF
and diffuse albedo are fixed (checkpoint volumes); the shading points, cosine
directions and shadow-ray visibility are the same for every emitter; only the
environment query changes:

| emitter | query |
|---|---|
| `v3` | the NeRF emitter the v3 renderer uses: `eval_nerf(si.p, +w)` via `nerf_emitter_op` |
| `map` | GT `env.exr`, far field |
| `gs_surface` | GS shell at the shading point |
| `gs_center` | GS shell at the object centre |

`experiments/head_v3_emitter_compare.py`, 64x64 sample grid per eval view
(14699 GT-foreground samples, 14542 SDF hits), 8 cosine samples, SDF shadow
rays with 0.01 offset, GT mask > 128, GT-foreground pixels whose primary ray
misses the SDF counted as prediction 0, tonemap `x/(1+x)`.

| emitter | PSNR mean | PSNR median | pred/obs (median) |
|---|---|---|---|
| v3 NeRF emitter | **26.10** | **26.31** | 0.92 |
| GT env map | 23.13 | 22.66 | 1.15 |
| GS surface | 18.99 | 16.85 | 1.38 |
| GS centre | 19.29 | 17.01 | 1.38 |

Per-frame win counts: v3 > map **17/20** (+2.97 dB); map > GS surface
**20/20** (+4.14 dB); v3 > GS surface **20/20** (+7.11 dB); GS surface vs
centre **10/20** (-0.29 dB).

**2x2 query-origin control** (same pixels, directions, visibility, rotation):

| query origin | NeRF emitter | GS shell |
|---|---|---|
| shading point (surface) | 26.10 (med 26.31) | 18.99 (med 16.85) |
| object centre | 23.41 (med 24.72) | 19.29 (med 17.01) |
| centre + 0.25 MI along w (unoccluded) | 25.22 (med 27.15) | — |

* The NeRF centre query is **degenerate**: the ray starts inside the object's
  density, so its radiance is flat (~0.03) and 8x too dark (`pred/obs = 0.12`).
  The surface-vs-centre difference (2.69 dB, 20/20) is therefore not a
  near-field measurement; it is dominated by self-occlusion inside the NeRF
  field.
* The unoccluded control (origin 0.25 MI outward along the same direction)
  recovers most of it: surface vs offset is **+0.88 dB mean / +0.37 dB
  median** (14/20), but the per-frame difference spans **-2.78 to +7.27 dB**
  and only 5/20 frames are within +/-0.2 dB.  The 0.88 dB is the result of
  this control, **not an upper bound on the value of depth**.  The JSON does
  not record transmittance or the integration start, so it cannot say whether
  the centre darkening comes from residual object density in the NeRF field or
  from a difference between the test query and the official bounding-box
  clipping.
* The GS shell is flat between surface and centre (-0.29 dB, 10/20) because it
  is a radius-10 far-field shell.

Consequence: the first investment should be the shell's **directional radiance
/ angular accuracy** (the clean 4.14 dB gap vs the GT map).  This does not
settle the value of depth: the 0.88 dB surface-vs-offset control is one
experiment with a wide per-frame spread, and the centre origin is not a clean
far-field control.  The 2.97 dB v3-vs-map term is a light-source difference
that includes direction, spatial variation and joint material fit; it is not a
depth measurement either.

**Higher-sample check** (four representative eval views, frames 0/3/8/19, same
pixels): at NS=32, v3 **30.97**, GT map **25.24**, GS surface **22.20**, GS
centre **22.40** dB.  Paired on the same four frames, the NS=8 -> NS=32 mean
differences are: NeRF surface - GS surface **+10.92 -> +8.78 dB**, GT map - GS
surface **+6.34 -> +3.04 dB**, NeRF surface - NeRF offset **+1.80 -> +1.58
dB**, GS surface - GS centre **-0.62 -> -0.20 dB**.  The ordering is more
stable than the magnitudes: NeRF and the GT map beat the GS surface on 4/4
frames at both budgets, and the GS surface/centre difference stays flat.
Absolute values are not comparable to the 20-view table (different subset and
sample count); the check is that the ordering survives a 4x higher sample
count.  Future directional comparisons should use the same high-sample or
deterministic direction integration so shading-sample noise is not mistaken
for an environment-fit improvement.

Reading:

* At fixed v3 geometry the environment-only gap is **7.1 dB**.  The measured
  split is **4.14 dB** (GT map - GS surface, 20/20, median 3.84) and
  **2.97 dB** (v3 NeRF - GT map, 17/20, median 0.56).  The 2.97 dB is a
  difference between two light sources, not a depth measurement: it includes
  the NeRF's learned directional radiance, its spatial variation, and its
  joint optimisation with v3's material.  This experiment cannot assign that
  part to depth alone; only the 4.14 dB is a clean far-field-to-far-field
  representation gap.
* The GS shell at radius 10 is effectively far-field, so querying it at the
  shading point is neutral (10/20, -0.3 dB).  The NeRF surface-vs-offset
  control also shows only a small distance effect (+0.88 dB mean), so at this
  scene scale the environment is effectively far-field and the query-position
  term is small.
* The GS `pred/obs = 1.38` (v3 0.92, map 1.15) means part of the gap is a
  global brightness error.  A scale-fit correction is **not** usable as a
  proxy for what a jointly optimised albedo would absorb: a few HDR outlier
  pixels dominate the least-squares scale.  In the final 64x64 run the
  per-frame `pred/obs` maxima are 7.12x (map) and 6.77x (GS surface), and the
  per-frame scale spans 0.003-4.71; the pooled global fit collapses to
  ~0.01-0.03, so the scaled PSNRs are not interpretable.  (The 28x figure in
  an earlier draft came from the 12x12 smoke test, not this run.)  The raw
  absolute PSNR is the metric reported above.
* Implication for step 2: swapping the current shell into the original
  optimiser would start ~7 dB behind on the environment term.  The 2x2 control
  shows the clean, actionable part is the 4.14 dB shell-vs-map directional /
  radiance gap; the near-field/depth term is small at this scale (surface vs
  unoccluded offset +0.88 dB mean).  Improve the shell's angular radiance and
  bright-source/HDR fit first; depth is not the first bottleneck.  The surface
  query alone does not help.

Caveats: this is a manual shading path (no MIS/BSDF detail); the v3 emitter
query reproduces the rendered background to <1% at sampled pixels, but the
absolute PSNR (26 dB) is below the full render (39 dB), so the table compares
emitters at fixed geometry, not absolute render quality.

Decisive experiment not yet run: swap the GS environment into the **original**
optimiser and keep its SDF+BSDF update identical.  The cheap version is to
render the GS shell to an equirect map (96x48 is the native shell resolution),
point the pipeline at it, and retrain (~3 h at the same reduced budget); the
full version is to query the GS field inside Mitsuba through the validated
`dr.wrap` bridge (`gs_env/bridge.py`).

### 2.20 Directional fitting control: fitted 2D map vs GS shell

The 4.14 dB official-map - GS-surface gap mixes two things: the information in
the training background observations, and the Gaussian representation.  This
control fits a **2D HDR environment map from exactly the same training
background pixels as the shell** (frames[:16], stride 8, background mask,
az = atan2(d.y, d.x), el = asin(d.z), 96x48 bins, per-bin mean, same dim prior)
and evaluates it with the same v3 geometry, shading points, directions,
visibility and tonemapping.

| emitter | PSNR mean | PSNR median | pred/obs |
|---|---|---|---|
| official map (512x1024) | **23.13** | 22.66 | 1.15 |
| official map resampled to 96x48 | 20.01 | 18.13 | 2.34 |
| fitted 2D map (96x48, same data) | 18.63 | 16.34 | 1.38 |
| GS centre (same data) | 19.29 | 17.01 | 1.38 |
| GS surface | 18.99 | 16.85 | 1.38 |

Pairwise: official - fitted2d **+4.50 dB** (20/20, median 4.39); official -
map96 **+3.12 dB** (18/20); map96 - fitted2d **+1.38 dB** (18/20); fitted2d -
GS centre **-0.66 dB** (3/20); map96 - GS centre **+0.72 dB** (13/20).

Reading:

* The fitted 2D map is essentially at the GS level (slightly below it, -0.66
  dB).  The Gaussian representation adds no measurable error on this data: the
  shell's radiance solve / compositing is not the bottleneck.
* The 4.50 dB official-vs-fitted gap splits operationally into **3.12 dB**
  measured by replacing the official full-resolution map with a **bin-centre
  point-sampled 96x48** map, and **1.38 dB** measured by replacing that
  same-size official map with the **training-background-fitted** map (18/20).
  Point sampling can miss a narrow bright source or hit its peak and spread it
  over a bin; the official resample's `pred/obs` rises from 1.15 to 2.34, so
  the 1.38 dB is **not** a strict lower bound on the data term and the split
  is not a physical resolution/data decomposition.  What is clean is the
  GS-centre gap: **3.84 dB = 3.12 + 0.72** (official 96x48 - GS centre); the
  4.50 dB figure belongs to the fitted 2D map.
* Fit-frame check: `head_env.py` uses `frames[:16]`, which includes global
  frame 9 -- one of the held-out eval frames.  The sweep below re-fits from
  the first 16 **training** frames excluding every eval index
  (0-8, 10-16).  The GS checkpoint `head_env_assigned.pt` also used
  `frames[:16]` and therefore includes frame 9; this is a one-view leakage
  and should be re-fit with the clean list before the replacement training.
* Consequence: the first directional-fitting round should **increase angular
  resolution and background-ray sampling** (e.g. 192x96 or 384x192 with more
  fit views / smaller stride / a smoothness prior).  The remaining 1.38 dB is
  a data question: whether the training background rays see the bright
  sources and how HDR pixels enter the fit loss.  The GS radiance solve and
  bright-source blur are not the priority (they are at or slightly better than
  the 2D map at the same resolution).

### 2.21 Resolution/sampling sweep and the HDR bright-source limit

Same protocol as §2.19/§2.20.  The fitted maps use the first 16 **training**
frames (eval frames excluded: 0-8, 10-16); the official references are
solid-angle area averages of `env.exr` over the same bin grid in linear HDR.

| map | PSNR mean | PSNR median | pred/obs |
|---|---|---|---|
| official, full 512x1024 | **23.13** | 22.66 | 2.11 |
| official, area 192x96 | 21.74 | 19.80 | 2.19 |
| official, area 96x48 | 20.56 | 18.60 | 2.13 |
| fitted 192x96, stride 8 | 20.40 | 18.75 | 1.69 |
| fitted 192x96, stride 4 | 19.73 | 17.88 | 1.81 |
| fitted 96x48, stride 8 | 19.24 | 17.52 | 1.52 |
| fitted 96x48, stride 4 | 19.02 | 17.14 | 1.68 |
| GS centre (96x48 shell) | 19.29 | 17.01 | 2.12 |
| GS surface (96x48 shell) | 18.99 | 16.85 | 2.19 |
| GS centre (192x96 shell, clean frames) | 20.94 | 19.60 | 1.64 |
| GS surface (192x96 shell, clean frames) | **21.20** | 19.88 | 1.73 |

Pairwise: full - official192 **+1.39 dB** (17/20); official192 - official96
**+1.18 dB** (17/20); official192 - fitted192_s4 **+2.01 dB** (19/20);
fitted192_s4 - fitted96_s4 **+0.71 dB** (15/20); fitted192_s4 - GS centre
**+0.44 dB** (12/20); official96 - point-sampled96 **+0.55 dB** (20/20).

Reading:

* **192x96 is nearly sufficient for the official map**: it is only 1.39 dB
  below full resolution, while 96x48 is 2.57 dB below.  The earlier 96x48
  point-sampled reference was pessimistic; the solid-angle area average is
  0.55 dB better (20/20).
* At 192x96 the **fitted map is still 2.0 dB below the official map** (19/20).
  This is the data/HDR term at a resolution that is no longer the bottleneck.
* The fitted **stride-8 map beats stride-4 by 0.67 dB** (16/20), which is the
  opposite of a variance story.  The stride-8 map has a hot bin (max 1299 vs
  official 983) while stride 4 averages the bright peak down (max 346): the
  **per-bin mean dilutes narrow HDR bright sources**.  A single-bin maximum
  only describes the peak; the bright-region solid-angle integral is the
  right energy check (the sweep records both; the top-1% integrals are
  4.63/4.05/6.87/4.27 for the four fitted maps vs 6.19/6.49 for the official
  96x48/192x96).  The fit loss/estimator must preserve bright-source energy
  (log/relative loss, a robust or peak-preserving estimator, or a per-ray
  radiance solve with a smoothness prior), not just add samples.
* The fitted 192x96 map is only **+0.44 dB** over the 96x48 GS centre (12/20);
  the Gaussian representation is still not the bottleneck.
* **Building the selected 192x96 shell** (`head_env_192.pt`, clean frames,
  18,432 Gaussians) raises the surface query from 18.99 to **21.20 dB**
  (**+2.21 dB**, 18/20).  That +2.21 is an old-vs-new checkpoint difference:
  it includes both the resolution increase and the removal of the leaked
  eval frame 9.  Against the same-resolution fitted 2D map the GS is
  **+1.47 dB** over stride 4 and **+0.80 dB** over the better stride 8; at
  the same 192x96 resolution it is only **0.54 dB below the official area
  map** (15/20).  The Gaussian compositing smooths the sparse bins better
  than bilinear interpolation.  The environment-only gap to v3 drops from
  7.11 to **4.90 dB** (19/20).
* Fit-frame leakage fixed: the clean 96x48 stride-8 fit is 19.24 dB vs 18.63
  for the old `frames[:16]` map that included eval frame 9.  The 96x48 GS
  checkpoint `head_env_assigned.pt` still uses the leaked list; the new
  `head_env_192.pt` uses the clean list.

Consequence: the selected 192x96 shell is the environment for the replacement
training (surface query, clean fit frames).  The remaining 4.90 dB to v3
splits into 0.54 dB shell-vs-official at 192x96 and ~4.36 dB from the v3
emitter's learned radiance/other effects; it is not a 192x96 resolution
issue.  A future HDR-aware estimator (the stride-8 > stride-4 inversion)
could still recover part of the 0.54 dB.

### 2.22 GS environment integration (Dr.Jit custom op)

The original optimiser runs under Mitsuba 3.4.1 / Dr.Jit 0.4.4, where
`dr.wrap` (used by `gs_env/bridge.py`) does not exist.  The replacement path is
a `dr.CustomOp` (`emitters/gs_env_op.py`) modelled on `nerf_emitter_op`:

* inputs are two `mi.TensorXf` (3, N) tensors (origin, direction components);
* `eval` converts them to torch, calls `gs_env.query`, returns the flattened
  (3N,) radiance tensor; `forward`/`backward` use `torch.autograd.functional.jvp`
  / `torch.autograd.grad` so the query-position gradient reaches the SDF;
* `VonMisesFisherEmitter.eval` is overridden: when a GS is set it queries
  `L_GS(x, w)` in the canonical frame (undoing the per-frame rotation and
  mapping MI -> GL); `sample_direction`/`pdf_direction` stay the vMF proposal.

Validation on the v3 scene with `head_env_192.pt` (18,432 Gaussians):

| check | result |
|---|---|
| emitter `eval` vs direct `gs_env.query` at the same points/directions | max abs diff `5.6e-8` |
| position gradient through the custom op | nonzero, norm 0.78 at a test point |
| pipeline load | `GS environment: 18432 Gaussians` logged; render runs |

The replacement training config (`config_gs192_train.yml`) initialises from the
v3 checkpoint (same SDF/material/vMF proposal), swaps the environment radiance
to the 192x96 GS, and runs 2320 more iterations at the same 256x256 / spp 8
budget.  Output: `outputs/synthetic/head_staircase_v2_gs192/sdf-nerfacto/v1`.
The evaluation to report is the same as P5: Chamfer (official shape package),
held-out foreground PSNR, the three relight scenes, and total wall-clock
including the environment pre-fit.

**Performance blocker (measured).**  The custom op is called once per
`spp_per_batch` (256) samples; the torch query costs ~0.13 s forward / 0.25 s
forward+backward at N=1024, and ~0.53/1.03 s at N=4096 (7.6 GB peak).  With
512 calls per iteration the smoke run takes **~3 min/iteration**, i.e. the full
2320-iteration training would be ~100 h.  The brute-force 18,432-Gaussian
query plus the per-call overhead is the limit, not the renderer.  Options:

* an angular candidate index for the radius-10 shell (keep the ~50-200
  Gaussians within the support angular radius of each ray direction, then run
  the existing query on the candidates) -- the principled fix, preserves the
  selected 192x96 shell;
* a larger `spp_per_batch` (e.g. 2048-4096) to amortise the overhead, at
  7-8 GB peak -- still ~20 h at 2048;
* a reduced budget (fewer rays / spp) or the 96x48 shell as a first
  feasibility run -- the 96x48 surface is 18.99 dB vs 21.20 dB, but its query
  is 4x cheaper.

The replacement training is therefore **ready but not yet launched**: the
integration, gradient and config are validated; the query acceleration (or a
declared reduced budget) is the remaining decision.

### 2.23 Angular candidate index: before/after

`gs_env/angular.py` implements the conservative rule: for shell radius R, an
origin bound B and a Gaussian support bounding sphere s_i, a ray can reach the
Gaussian only if its direction is within theta_i = arcsin((B+s_i)/R) of the
centre direction.  A 64x32 direction grid precomputes, per bin centre, the
Gaussians within theta_max + r_bin (r_bin = the bin's maximum angular radius),
so a ray in that bin cannot miss a Gaussian within its own theta_i.  The exact
per-ray margin is evaluated on the bin's list (k_bin = 771); the differentiable
support/density/compositing then runs on the top-256 candidates with the
original (o, w).  Rays outside B or above 256 candidates fall back to
brute force.

Benchmark (`experiments/bench_gs_index.py`; surface-like origins radius 0.12,
cosine-hemisphere directions, 192x96 shell):

| metric | brute force | indexed |
|---|---|---|
| RGB max abs error | — | **8.5e-6** (mean 3.2e-9) |
| origin VJP rel error | — | **2.9e-7** |
| direction VJP rel error | — | **2.9e-7** |
| candidates per ray median / P99 / max | — | **17 / 109 / 440** |
| fallback fraction | — | 0.27% |
| peak memory (4096 rays, fwd+bwd) | 7.65 GB | **0.29 GB** |
| forward 4096 / 16384 rays | 0.569 / 2.264 s | **0.332 / 1.343 s** |
| forward+backward 4096 rays | 0.956 s | **0.589 s** |

Reading:

* The index is **correct to float precision** on the same rays (RGB 8.5e-6,
  gradients 2.9e-7 relative) and cuts peak memory by 26x; the speedup is
  **~1.7x** because the query's per-call fixed overhead dominates at these
  batch sizes.
* The candidate counts (median 17, P99 109) are well below the 256 cap; the
  0.27% fallback is from origins outside the 0.25 bound in this synthetic
  set.
* These rays are surface-like synthetic rays, not the actual training rays;
  the index rule is geometric, but the user's requested same-training-ray
  check is still to be run.
* Full-iteration timing is the remaining blocker: with `spp_per_batch=4096`
  the smoke run did **not complete its first iteration in ~3 min** (the
  benchmark's 0.59 s/call does not include the cross-framework/pipeline
  overhead; the custom op appears to be invoked on smaller wavefront subsets
  than `spp_per_batch`).  The next levers are (a) batching the shading samples
  into fewer custom-op calls (the indexed query fits 16384 rays in ~1.5 GB),
  (b) reducing the training rays/spp, or (c) moving the query off the
  custom-op path.  A formal 2320-step run needs a measured seconds/iteration
  before a budget is committed.

GS parameter updates: the custom op's backward returns gradients only for the
ray origin/direction; the GS centres/scales/quats/opacities/SH are **not**
updated.  The replacement training is therefore *target recovery under fixed
GS lighting*, not joint environment optimisation.  The current config also
continues from the **v3 checkpoint** (it answers "can the existing shape and
material adapt to the new light"); a fair end-to-end comparison must start
both arms from the same pre-inverse-rendering SDF/material and count the
environment pre-fit in both totals.

### 2.24 Real-training-trajectory diagnostic

Instrumented run: `config_gs192_diag.yml` (64x64 film, spp 1, 7 iterations,
initialised from the v3 checkpoint), with counters in `vMF.eval`, `gs_env_op`
and `query_indexed`.

**The config's `spp_per_batch` does not affect training.**  The training path
calls `render_aggregate(spp=mi_config.spp*primal_spp_mult,
spp_per_batch=mi_config.spp)` (`mitsuba_sdf.py:966`); the config field
`pipeline.spp_per_batch` is read only by the eval path
(`render_forward_gradient`/`get_outputs`, lines 1079/1098).  The batching unit
is spp, and the torch `N` is the wavefront's sample count (film samples), not
`spp_per_batch`.

Measured on the real training path (64x64, spp 1):

| quantity | value |
|---|---|
| emitter `eval` calls per iteration | 5 |
| samples per call (`N`) | 4624 (film 4096 + padding) |
| active samples per call | 4624 (all True; the integrator's `active_s` is all-True here) |
| GS rays per iteration | 23,120 |
| candidate count, mean | ~59 |
| fallback (origin > B or count > 256) | ~1.4% with B=0.6 (was 99% with B=0.25) |
| first iteration, render+backward | ~36 s |
| then the optimizer/volume step | **stalled > 1 min, GPU idle** |

The 99% fallback with the original B=0.25 was the first real bug: the query
origins are surface points anywhere in the GL bbox [-0.333,0.333]^3, whose
corners are 0.577 from the centre; B=0.6 makes the index usable (1.4%
fallback).  The remaining 1.4% are origins slightly outside 0.6 or counts
above 256 and go brute-force.

**Active-only gather/scatter does not reduce this path**: `evaluate_light`
now passes `active_s`, but at these calls every sample is active, so the
gather is the identity.  The GS work equals the valid shading samples.

**Saved-ray mix-up (corrected).**  The first `real_rays.pt` was overwritten
by the bridge benchmark, which had normalised the origins to unit length; its
`||o|| = 1` produced a 100% offline fallback that contradicted the online
1.4%.  The training path's origins are the GL surface points (`||o|| =
0.065-0.493`), saved separately as `results/real_rays_diag.pt`; the save is
now gated by `GS_SAVE_RAYS=1` so a benchmark cannot overwrite it.

**True-ray benchmark** (4624 saved rays, forward+backward, torch only):

| path | mean | min (steady) |
|---|---|---|
| direct brute force | 5.97 s | **1.25 s** |
| direct indexed | 2.04 s | **0.77 s** |

The index is **1.6x faster** on the true rays (fallback 69/4624 = 1.5%,
count median 44, P99 328).  Per ray that is 270 us brute / 165 us indexed.
The `CustomOp` bridge adds only ~2 ms for a cheap differentiable function;
the GS compute dominates.

**Budget estimate**: 256^2 x 8 spp = 524,288 samples per iteration.  At the
true-ray indexed cost (165 us/ray fwd+bwd) that is **86.5 s/iteration**, i.e.
~56 h for 2320 steps; brute force would be 141 s/iteration (~91 h).  A 24 h
run needs <= 37.2 s/step (about 71 us/ray); the indexed cost is ~2.3x too
high.

**`no_update_nerf` branch**: the mixed-precision `_scale is None` comes from
`train_iteration`'s takeover branch: with `no_update_nerf=False` and
`detach_op=False` it sets `should_step=True` and calls
`optimizer_scaler_step_all` without ever calling `grad_scaler.scale`.  For a
fixed GS environment only the Mitsuba SDF/material parameters need updating,
so the diagnostic config sets **`no_update_nerf=True`** (and keeps
`detach_op=False`, preserving the GS ray gradient); `should_step` is then
False and the torch scaler/optimizer is skipped.  A stack dump
(`DUMP_STACKS=1`, `faulthandler.dump_traceback_later(60)`) is enabled to
locate the earlier optimizer/volume stall.

### 2.25 First complete GS-optimiser trajectory

The earlier "optimizer stall" was a **hard abort at the checkpoint save**:
`vmf_guiding.state_dict` exported the vMF parameters with
`dr.ravel(...).torch()`, and the DLPack export aborted under `cuda_ad_rgb`
after the GS custom op's torch interop.  Replacing it with a NumPy copy
(`torch.from_numpy(np.array(dr.ravel(...)))`) lets the save complete.

Diagnostic run (`config_gs192_diag.yml`: 64x64 film, spp 1, 6 iterations,
`no_update_nerf=True`, `detach_op=False`, initialised from the v3 checkpoint):

| step | time |
|---|---|
| 2320 | 42.40 s |
| 2321 | 57.24 s |
| 2322 | 53.04 s |
| 2323 | 46.29 s |
| 2324 | 41.99 s |
| 2325 | 38.89 s |

Parameters do update (2325 vs v3 checkpoint):
SDF volume mean abs diff **8.8e-4** (max 5.5e-3, 16.77M/16.78M voxels
changed); albedo volume mean abs diff **2.8e-4** (max 0.081, 927k/50.3M
voxels changed).  Checkpoints `step-000002320.ckpt` and
`step-000002325.ckpt` were written (444 MB each).

**Did the six steps improve the target?**  Same GS light (192x96 shell),
same four eval views (0/3/8/19), same shading points/directions/visibility and
tonemapping; the v3 checkpoint vs step 2325, evaluated with the manual GS
surface query:

| emitter query | v3 target | step 2325 | delta |
|---|---|---|---|
| GS surface | 25.73 dB | 25.22 dB | **-0.51** |
| GS centre | 27.38 dB | 25.43 dB | -1.95 |

Per-frame surface deltas: -4.39, -0.61, -1.79, +4.74 dB.  The training loss
(`view_loss`) was 7.02, 5.00, 2.66, 2.23, 2.92, 6.33 over the six steps --
noisy because each step renders a different 6-camera batch.  **The six steps
validate the training link, not a quality improvement**: on these four views
the adapted target is slightly worse on average.  A longer run (and the
relight evaluation) is needed before any quality claim.

**Hidden multiplier: the emitter is evaluated ~33 times per iteration, not
once per pixel.**  Over the six iterations the log shows 200 `[gsix]` calls
of N=4624, i.e. **924,800 GS rays** for 6 x 4096 pixels = ~154k rays/iteration
(37x the film size).  The integrator's reparam/MIS wavefront calls
`evaluate_light` on the whole sample set at each pass, and `active_s` is
all-True, so every pass re-queries the GS.  At 165 us/ray the GS query alone
is ~25 s of the ~40-57 s iteration at 64x64/spp1.  Scaled to the formal
256x256/spp8 budget (128x the nominal samples: 64^2*1 -> 256^2*8) and keeping
~33.3 full wavefronts per step gives ~17.48M GS rays/iteration, i.e. a
**scenario estimate** of ~47-48 min/iteration at the current per-ray cost --
far beyond 24 h.  The per-call forward/backward/eval costs still need to be
timed separately.  The next
optimisation must cache/reuse the per-sample environment query across passes
(or call the emitter only once per shading sample), not just speed up the
single query.

### 2.26 Query trace: no reusable duplicate rays

`GS_TRACE=1` run (2 steps, 64x64/spp1, per-call CUDA sync): 60 top-level
emitter calls, **60 unique (o,d) hashes**, 277,440 rays, GS device time
**27.2 s** (~13.6 s/step).  **Duplicate calls: 0** -- every call carries a
different ray batch.  The ~30 calls/step match the upstream batching:
6 cameras x 4 `primal_spp_mult` forward batches + 6 backward re-renders
(the `batch_size=6`, `primal_spp_mult=4` config), not repeated wavefront
passes over the same samples.

Consequence: **there is no reusable-query cache to exploit**.  The 33
calls/step are different views and random samples, so the budget can only
come from (a) fewer samples/spp (a declared reduced budget), or (b) a
faster per-ray kernel.  The current 98-165 us/ray on 15.7-17.5M rays/step
at the formal 256^2/spp8 budget is ~26-45 min/step.

### 2.27 96-step paired adaptation: GS vs NeRF

Both groups start from the same v3 checkpoint, 64x64/spp1, `no_update_nerf=True`,
`detach_op=False`, only the SDF and albedo update; the camera batch order and
seed come from the same config.  GS group: 192x96 GS light; NeRF group: the
original NeRF emitter.  Held-out: the pipeline render at 64x64/spp1 on the 20
eval views, tonemapped, GT foreground mask.

| group | step 0 | step 96 | delta |
|---|---|---|---|
| GS light | 23.04 dB fg | **23.69 dB fg** | **+0.65** (median +0.27, 10/20) |
| NeRF light | 32.88 dB fg | 30.94 dB fg | **-1.94** (median -2.17, **0/20**) |

The GS-vs-NeRF gap narrows 9.84 -> 7.25 dB (-2.59).  But the NeRF control
degrades on **all 20** frames, so most of the narrowing is the control getting
worse, not the GS group improving: the 64x64/spp1 96-step fine-tune is
destructive to the well-fit NeRF model.  Per the decision rule this is the
"both/one group degrades" case -- the low-sampling protocol's discriminative
power is insufficient.  The GS group's +0.65 dB is mixed (10/20 wins, per-frame
-9.07 to +7.23) and not strong evidence.

Training wall-clock: GS 96 steps ~40 min (~22-25 s/step steady; the earlier
46.6 s included the first iteration/save); NeRF 96 steps ~13 min (~8.3 s/step).

Relight evaluations (3 official maps x 3 checkpoints, 20 images, spp 8,
`eval-mode all`):

| env | v3 | gs96 | nerf96 |
|---|---|---|---|
| ballroom | 32.65 / 0.845 / 0.218 | 23.40 / 0.754 / 0.295 | 25.76 / 0.752 / 0.295 |
| cathedral_prerotate | 31.86 / 0.849 / 0.217 | 22.76 / 0.755 / 0.289 | 24.56 / 0.752 / 0.293 |
| lythwood | 31.18 / 0.833 / 0.186 | 20.79 / 0.752 / 0.281 | 22.29 / 0.727 / 0.285 |

(PSNR / SSIM / LPIPS.)  **Both 96-step groups lose ~7-11 dB of relight quality
versus the v3 baseline**, and the GS group is 1.5-2.4 dB below the NeRF group.
The 64x64/spp1 fine-tune is therefore destructive to the material/geometry in
both arms; the low-sampling protocol is not discriminative for the environment
representation.  (The v3 relight numbers here differ from the earlier
`results/head_v3/*/metric.json` run because that used a different eval split;
only the current protocol is used for the paired comparison.)

### 2.28 The base learning rate is overridden by the staged schedule

Effective rates after restoring the v3 checkpoint: `opt_config.learning_rate`
= **0.003** (SDF; the albedo inherits it because `texture_lr` is null), and
`mi_step=320` at trainer step 2320.  The 0.1x run sets
`mi_learning_rate=texture_lr=0.0003`.  A 0-step loop (max=start) hung in the
trainer setup, so the step-0 baseline is the v3 checkpoint itself; the
load/save path is already exercised by the step-2320 saves.

NeRF control, 0.1x lr, 64x64/spp1, same camera order:

| step | held-out fg | ballroom | cathedral | lythwood |
|---|---|---|---|---|
| 0 (v3) | 32.88 | 32.65 | 31.86 | 31.18 |
| 10 | 32.27 | 29.86 | 28.28 | 26.09 |
| 24 | 32.01 | 28.84 | 27.21 | 24.97 |

Held-out is nearly stable (-0.6/-0.9 dB), but **the relight still degrades
by 2.8-6.2 dB**, growing with steps (the 1x run at 96 steps was -7 to -10 dB).
The nominal "0.1x" setting did **not** lower the effective rate (see below),
so this is not a learning-rate ablation; the "lr 10x still ineffective"
reading is withdrawn.
Parameter updates are real (SDF mean |diff| 1.3e-3 at step 10, 1.6e-3 at
step 24; albedo 3.6e-4 / 6.6e-4).  **The config's lr is not the effective lr.**  The fork's `validate()`
calls `opt.set_learning_rate()` from the per-variable `step_lrs` after every
`opt.step()`.  Logged at the takeover (mi_step 320): the SDF lr is
`5.08e-6` before the first `opt.step()`, then **0.001** after
`validate_params()` (the `step_lrs` [1.5e-3, 1e-3] at the post-upsample
stage); the albedo uses `tex_step_lrs` **1.5e-2**.  Both the "1x" and "0.1x"
runs therefore used the *same* effective rates (0.001 SDF / 1.5e-2 albedo):
the config's 0.0003 only sets the initial value and is overwritten by the
step schedule.  The lr-reduction experiment did not test a lower lr; the high
albedo rate (1.5e-2) is the prime suspect for the relight drift.  The GS comparison stays blocked until a higher-fidelity protocol (or
geometry-only adaptation) keeps the NeRF control's relight.

### 2.29 Loss localisation: the SDF carries most of the relight damage

Mixed checkpoints (same relight protocol): step-24 SDF + v3 albedo, and v3
SDF + step-24 albedo.

| env | v3 | both (step 24) | SDF-only | albedo-only |
|---|---|---|---|---|
| ballroom | 32.65 | 28.84 | 29.65 | 30.64 |
| cathedral | 31.86 | 27.21 | 27.84 | 30.14 |
| lythwood | 31.18 | 24.97 | 25.89 | 28.82 |
| mean loss | -- | -4.89 | **-4.10** | -2.03 |

The **SDF-only group reproduces most of the loss** (-4.10 of -4.89 dB); the
albedo-only group loses about half (-2.03 dB).  The geometry drift is the
dominant cause, not the albedo (whose effective lr is 1.5e-2 via
`tex_step_lrs`).

**spp is not the cause.**  Same 10-step budget, same camera order, same
effective lrs, `spp 1 -> 4`:

| env | v3 | spp1, step 10 | spp4, step 10 |
|---|---|---|---|
| ballroom | 32.65 | 29.86 | 29.75 |
| cathedral | 31.86 | 28.28 | 28.27 |
| lythwood | 31.18 | 26.09 | 26.22 |

Identical within +/-0.13 dB.  The relight damage comes from the SDF update at
the `step_lrs`-driven lr (0.001), not from the spp1 sampling noise.  The next
lever is the actual SDF step lr (the `step_lrs` list, not the config's
`mi_learning_rate`) or freezing/regularising the geometry.

### 2.30 Lowering the *actual* SDF step lr preserves the relight

New opt config `diffuse-12-relativel1-hqq-sdf1e4` (`step_lrs` last value
1e-3 -> 1e-4; albedo `tex_step_lrs` kept at 1.5e-2), 64x64/spp1, 10 steps from
v3.  The logged effective SDF lr after `validate_params()` is **1e-4**; the
per-step SDF change (before `opt.step()` -> after `validate_params()`) is
mean ~1e-6, zero-level-set ~3-5e-5, so the SDF does update.

| env | v3 | protocol step 10 (lr 1e-3) | new step 10 (lr 1e-4) |
|---|---|---|---|
| ballroom | 32.65 | 29.86 | **31.83** |
| cathedral | 31.86 | 28.28 | **31.16** |
| lythwood | 31.18 | 26.09 | **29.84** |
| mean | 31.90 | 28.08 | **30.94** |

Reducing the *effective* SDF lr recovers most of the relight quality
(-0.96 dB vs v3, versus -3.82 dB at the original step lr), with the SDF
still updating.  The low-budget protocol is therefore viable once the staged
`step_lrs` are set correctly; the earlier "lr 10x does not help" result was
an artifact of the schedule override.  The same protocol is now applied to
the GS environment for the paired comparison.

### 2.31 Paired 10-step adaptation with the corrected SDF lr

Same protocol as §2.30 (`step_lrs` last value 1e-4, albedo 1.5e-2, 64x64/spp1,
10 steps from v3, `no_update_nerf=True`), applied to both emitters.

| group | held-out step 0 | held-out step 10 | relight mean step 0 | relight mean step 10 |
|---|---|---|---|---|
| NeRF light | 32.88 | 32.83 (-0.05) | 31.90 | 30.94 (-0.96) |
| GS light | 23.04 | **24.04 (+1.00)** | 31.90 | **30.64 (-1.26)** |

Per relight env (GS / NeRF): ballroom 31.51 / 31.83; cathedral 30.88 / 31.16;
lythwood 29.53 / 29.84.  The GS group is within **0.3 dB** of the NeRF control
on every relight, and its own held-out under the GS light improves by 1 dB;
the SDF updates at the effective lr 1e-4 (per-step mean |dSDF| ~1e-6,
zero-level ~3-5e-5).

**This meets the pre-registered signal**: the GS target improves its own
held-out, keeps the relight, and the NeRF control is stable.  Under the
corrected schedule the low-budget adaptation protocol is viable; the
remaining gap is the environment representation itself (GS held-out 24.0 vs
NeRF 32.8), not a training-protocol artefact.  A formal-budget run (or a
longer reduced-budget one) is now justified.

**Update (§2.32).**  The longer reduced-budget run was done: at the same
protocol, the 10-step signal does not survive to 32-96 steps.  The held-out
gain is transient, and the relight degrades monotonically in both groups,
about twice as fast under the GS environment.

### 2.32 96-step paired continuation: the 32-96 trend is negative

Both groups start from the same v3 checkpoint (step 2319), same camera order
and seed, 64x64/spp1, `step_lrs` SDF 1e-4, albedo 1.5e-2,
`no_update_nerf=True`.  The GS group uses the selected 192x96 shell
(`head_env_192.pt`); the NeRF group uses the frozen v3 NeRF emitter.
Checkpoints at steps 2330 / 2352 / 2384 / 2415 (10 / 32 / 64 / 96
iterations).

Held-out foreground PSNR, 20 original eval views, 64x64, spp1, GT mask >128,
tonemap x/(1+x):

| step | GS light | d vs v3 | NeRF light | d vs v3 | NeRF - GS |
|---|---|---|---|---|---|
| 0 (v3) | 23.04 | -- | 32.88 | -- | 9.84 |
| 10 | 23.95 | **+0.91** | 32.83 | -0.05 | 8.88 |
| 32 | **24.44** | **+1.39** | 32.38 | -0.50 | 7.94 |
| 64 | 22.96 | -0.08 | 31.84 | -1.04 | 8.88 |
| 96 | 23.15 | +0.10 | 31.53 | -1.35 | 8.38 |

Relight, mean of the three environments (20 relit GT frames per environment,
512x512, spp8, GT env map).  This path does not contain the GS environment:
rerunning the step-96 ballroom eval with `gs_env_checkpoint: null` gives the
identical 22.886.

| step | GS | d vs v3 | NeRF | d vs v3 | GS - NeRF |
|---|---|---|---|---|---|
| 0 (v3) | 31.90 | -- | 31.90 | -- | -- |
| 10 | 30.47 | -1.42 | 30.83 | -1.07 | -0.35 |
| 32 | 27.10 | -4.80 | 28.77 | -3.12 | -1.67 |
| 64 | 24.04 | -7.85 | 27.05 | -4.85 | -3.00 |
| 96 | 22.39 | **-9.51** | 26.06 | -5.84 | **-3.67** |

Per environment at step 96 (GS / NeRF): ballroom 22.89 / 26.88; cathedral
22.99 / 26.68; lythwood 21.29 / 24.62.  The GS-specific loss (GS - NeRF)
grows monotonically at every step, so it is not a single bad checkpoint.

Geometry, same checkpoints.  Silhouette IoU at 128x128 against the GT masks
(20 eval views): v3 0.9711; GS 0.9708 / 0.9705 / 0.9698 / 0.9692; NeRF 0.9711
/ 0.9704 / 0.9697 / 0.9694.  SDF volume mean |dSDF| vs v3 is identical in the
two groups (2.2e-4 / 3.9e-4 / 5.6e-4 / 7.1e-4; max 0.011 GS, 0.013 NeRF;
voxel 0.0039).  **Geometry is frozen and identical; it is not the
differentiator.**

Mechanism: the visible-surface albedo drifts.  Fraction of surface-band
voxels (|SDF| < 0.02) whose albedo changed by more than 0.1 at steps
10/32/64/96: GS 0.01% / 4.2% / 11.2% / 14.4%; NeRF 0 / 2.4% / 7.0% / 9.8%.
The relight error is entirely inside the object (per-frame fg RMSE in the
saved 8-bit panels 0.047 -> 0.124 from step 10 to 96; background 0.0024 ->
0.0032).  Meanwhile the training `view_loss` falls in both groups (GS
7.04 -> 3.27, NeRF 0.14 -> 0.10): the optimiser is fitting the environment's
radiance error into the albedo.  The GS environment's much larger radiance
error (training view_loss ~7 vs ~0.1) drives the faster drift.

**Decision signal.**  The 32-96 trend is negative.  The GS held-out gain is
transient (+1.4 dB at 32, gone by 64), the GS relight loss grows
monotonically to -9.5 dB vs v3, and the GS-vs-NeRF relight gap widens
monotonically from -0.35 to -3.67 dB.  More optimisation steps at this
protocol make the material worse, not better, so a kernel-accelerated
longer run is **not justified**: the limit is the environment representation
(the 4.9 dB fixed-geometry gap of §2.21 and the ~30-50x larger training
radiance loss), plus the material/environment identifiability, not compute.

**Caveat.**  Both groups continue at a constant 1e-4 lr from a checkpoint
converged at ~5e-6, so part of the relight loss is the continuation itself;
the NeRF control isolates the environment-specific part (GS - NeRF).  A
schedule that anneals 1e-4 back to the v3 final lr is a different experiment
and is the natural next protocol test if this branch is continued.

### 2.33 Phase 1 (depth branch): the chandelier's depth is recoverable, the background's is not

Question: do the training images determine the distance of the bright sources
that illuminate the head, well enough to beat the radius-10 far-field shell
assumption?

**Setup.**  The environment is static in the dataset world; the object
(head+bust) rotates through 4 poses and is masked out.  Camera poses come from
`transforms.json` (OpenGL, -Z forward, f = 256 px, x_fov 90); the origin
projects to the image centre in every view, which verifies the model.  The
dataset-to-GL scale is 0.3333, so the camera sphere radius is 1.5 dataset
units = 0.5 GL and the shell is at 10 GL = 30 dataset units.

**Bright-source detection.**  The chandelier's flames are the only background
pixels above radiance 5 (63 views have >100 such pixels and are fully inside
the frame; the rest are cropped or too small).  Their radiance-weighted
centroid is stable across thresholds 5/20/50/100/200/400 (P varies by <0.005
units), so the centroid is the chandelier hub, not one flame.

**Result table.**

| region | lighting share (env map, diagnosis) | effective cameras | parallax | depth from camera | depth from object centre | depth stability | cross-view prediction |
|---|---|---|---|---|---|---|---|
| chandelier (bright core) | **66.5%** of irradiance | 53 inliers / 63 usable / 200 (all 4 rotations) | 32.3 deg angular spread; 50.8 px per unit depth | 3.42 (2.95-3.69) dataset | **2.276 dataset = 0.759 GL** | **+/-1%** (scan min+1 px: 2.92-2.98) | **1.4 px median** |
| walls / railing (background) | not a bright source | -- | -- | not recoverable | -- | split-half agreement 29% @0.5, 46% @1.0; median abs dz 1.18 | -- |
| radius-10 shell null model | -- | -- | (same) | 30 dataset | 30 dataset | -- | **131 px median, 183 mean** |

Details.  The chandelier's 3D position is P = (-1.597, 0.136, 1.616) dataset
units, |P| = 2.276; the inlier reprojection error is 1.44 px median (max 2.84)
over 53 views.  The per-view table (frame, rotation, camera centre, view
direction, angle to the mean, residual, camera depth) is in
`results/head_depth_phase1.json`; the view directions span 18.1 deg median /
32.3 deg max from the mean, and the camera depths span 2.95-3.69.  Individual
flame boundaries cannot be corresponded unambiguously (the flames are
interchangeable), which is why the constellation centroid is the feature; it
aligns to 1.4 px, so the bright-region position is consistent across views.
Fitting on half the views and predicting the other half gives
1.26-1.62 px median, so the position generalises; it is not an overfit to the
fitted views.  The depth scan along the reference camera ray has its minimum
at t = 2.96 with a min+1 px range of [2.92, 2.98]; the scan is along that one
reference ray, whose camera distance to the chandelier is 2.96, while the 3.42
mean is over all 53 cameras.  The +/-1% is this reference-ray stability range,
not an absolute depth accuracy: the room has no independent 3D ground truth,
and the triangulation residuals (1.3 px) bound the precision only relative to
the assumed camera model.  The best possible
single-direction far-field model (a point on the radius-10 shell, direction
fitted to all 53 views) predicts the same centroids with a **131 px** median
error, ~90x worse than the recovered 3D point: the far-field assumption is
decisively rejected by the observed parallax.

**Lighting share (diagnosis only).**  The official `env.exr` has 127 pixels
above radiance 10, all in the chandelier; they carry 66.5% of the incident
power at the head.  The convention is the solid-angle-weighted radiance
share, sum(L * dOmega) over the bright pixels divided by the sum over the
whole map (no cosine factor, so it is an incident-power share, not the
cosine-weighted irradiance on a particular surface normal); with the 90th
percentile cone (2.68 deg) the share is 64.7%, and the bright pixels' solid
angle is 0.0034 sr (max extent 15.9 deg).  The chandelier is the dominant
source, so its depth is the one that matters.

**Background / occluder depth is not recoverable.**  A dense NCC plane sweep
(5x5 log-radiance patches, 10-45 deg baselines) on a reference view gives
depth maps that do not agree between two disjoint view sets: only 29% of the
background pixels agree within 0.5 units and 46% within 1.0 unit (median
abs dz 1.18).  The dark, low-texture room does not support dense photometric
depth.  A targeted line/plane fit on the staircase railing is the only
remaining option for group C, and there is no evidence yet that the railing
lies on the chandelier-to-head path.

**Verdict.**  The bright source's depth is recoverable to ~1% and predicts
cross-view positions ~90x better than the radius-10 shell, so Phase 2 group B
(move only the bright source to its recovered depth, preserving its angular
size from the object centre) is supported.  (The Phase 2 B shading test in
§2.34 then finds only a small, sub-threshold gain from the depth itself.)  The background/occluder branch
(group C) is not supported by the current capture: the dense depth is flat,
and no locatable occluder has been shown to sit between the chandelier and the
head.  The dark shoulder/chest regions are therefore more likely self-occlusion
(already handled by the SDF shadow rays) than external visibility.

**Caveat.**  The lighting share uses the official env map, which is diagnosis
only; it is not used to estimate any depth.  The env map's azimuth sign is
ambiguous relative to the dataset world (its chandelier direction has y
sign-flipped), which changes the cone centre by ~7 deg but not the share,
because the share is computed from the bright pixels themselves.


### 2.34 Phase 2 B: moving the chandelier to its recovered depth

**Construction.**  The train-only triangulation (46 inlier views, median
1.32 px, held-half 1.35-1.37 px) gives P = (-1.598, 0.136, 1.620) dataset
units, |P| = 2.279 = **0.7596 GL**, direction u = (-0.701, 0.060, 0.711).
The bright core is rebuilt from *all* training background pixels (163 frames,
stride 8): each pixel is projected to its closest approach to P, its direction
from the object centre is binned on a 3 deg tangent grid, and the per-bin
radiance is the solid-angle-weighted mean over all pixels in the bin (bright
and dark).  The core has 86 bins, p90 21.3 deg, and total flux **1.99**,
matching the official env map's bright-pixel incident power (1.95).

A first version used only the bright pixels and multiplied their mean by the
full bin solid angle: it over-counted the flux 90x (175 vs 1.99) and made the
far lamp 4.8x too bright (centre L mean 10.1 vs the old shell's 2.1).  That
version was discarded; the tables below use the area-weighted core.

The background shell is the 192x96 shell with the source's cone (818 bins
within 25 deg of u) removed.  Far = background + core at 10 GL.  Near =
background + core at 0.7596 GL with every scale multiplied by 0.07596.
Centre-view equivalence is exact: far/near centroid (-0.7492, 0.0482, 0.6606)
/ (-0.7496, 0.0484, 0.6601), p90 25.43/25.45 deg, L mean 3.36/3.37
(calibrated core), L max 29.4 in both.  The old shell's *bright-bin* centroid (radiance > 5, Gaussian centres) is
(-0.5232, 0.0276, 0.8518), **13.2 deg** from u; its *centre-view rendered*
radiance-weighted centroid is (-0.6885, -0.0880, 0.7199), **8.52 deg** from u
(the two definitions differ: bin centres vs the rendered radiance field).
The corrected far/near rendered centroids are 4.52 deg / 4.55 deg from u, so
far and near match in direction to 0.03 deg.  The camera-ray smearing places
the old bright bins 10-30 deg away from the true direction, which is why the
corrected direction is a separate change from the depth.  The old shell's
centre-view source energy is ~0.63x the calibrated core's (L mean 2.10 vs
3.36), so the far-old comparison mixes the direction, the angular
distribution and the energy; only far-vs-near isolates the depth.

**Frame correction (integration check).**  The training entry
(`VonMisesFisherEmitter.eval`) applies the emitter's per-frame canonical
transform (`world_transform().inverse()`) before the GS query.  The earlier
evaluation scripts queried the GS environment at the raw object-frame points
and directions, so on the rotations != 0 they saw the environment rotated with
the object: on a rotation-90 frame the two differ by 58%, while the entry
matches the canonical-frame query to 3.6e-7.  Every Phase 2 B number below is
frame-corrected.  The earlier four-cell / seed / NS=32 tables (which used the
raw frame) are withdrawn, and the "corrected source +0.74 / +4.81 dB" of the
previous drafts is withdrawn.  The old-to-new change has **two** causes: the
canonical frame and the bright-core scale calibration.  At the 0-deg pose
(where the frame transform is identity) old16, the official map and the NeRF
score almost the same in both versions, while the corrected far drops 22.86 ->
20.00 and the near 23.85 -> 20.43; over the same change the far's centre-view
mean radiance goes 0.826 -> 3.361.  The record is therefore: after the
canonical-coordinate *and* bright-core-calibration correction, the new table
is authoritative.  The near-vs-far comparison is same-version and unaffected
by either change.

**Frame-fixed MIS table** (20 eval frames, 8 cosine + 16 bright-source
samples, common proposal, fixed v3 SDF/albedo):

| environment (surface query) | PSNR | rotation 0 / 90 / 180 / 270 |
|---|---|---|
| old16 (192x96, 16 views, camera-ray shell) | **23.05** | 21.69 / 24.44 / 21.76 / 24.32 |
| old163 (192x96, same 163 views, camera-ray) | 19.08 | 18.31 / 19.97 / 17.97 / 20.09 |
| far (object-centred source, r=10) | 20.58 | 20.00 / 21.07 / 19.78 / 21.48 |
| near (r=0.7596) | 21.47 | 20.43 / 22.24 / 20.87 / 22.34 |
| official GT env map | 23.93 | 23.20 / 24.04 / 23.11 / 25.38 |
| v3 NeRF emitter | 26.45 | 25.36 / 27.38 / 23.95 / 29.11 |

- near - far **+0.89 dB** (16/20 frames) - the depth-as-distance effect,
  still below the 1 dB bar.
- far - old16 **-2.47** (6/20); far - old163 **+1.50** (18/20);
  old163 - old16 **-3.97**: the same-data plain shell is still worse than the
  16-view shell (more camera-ray observations hurt), and the object-centred
  source beats the same-data shell but **loses to the original 16-view shell**.
- near - map -2.46; near - NeRF -4.98 (3/20 wins).

**Verdict.**  (1) The depth-as-distance is +0.89 dB (16/20), below the
pre-registered 1 dB bar.  (2) In the correct frame the object-centred
"corrected" source does **not** beat the old 16-view camera-ray shell
(20.58 vs 23.05); the earlier positive conclusion came from the frame bug and
is withdrawn.  The same-data control conclusion survives: the object-centred
reconstruction beats the plain shell fitted from the same 163 views (+1.50,
18/20), and using more views with the camera-ray construction still hurts
(-3.97).  The best GS environment remains the old 16-view shell (23.05), 0.88
dB below the official map and 3.40 dB below the v3 NeRF.  (3) The paired
reconstruction used the corrected near lamp.  §2.36 re-evaluates the old16
candidate on the same common init and finds it statistically tied with the
near lamp (22.06 vs 21.97), so an old16 training arm is not justified; at the
common init both GS candidates are ~1.9-2.0 dB below the official map and
~4.2 dB below the NeRF.

**Caveats.**  The MIS uses 8 cosine + 16 source samples; the 3 deg binning;
the core scale calibrated to the centre-view flux (0.46 x bin arc); the fixed
v3 albedo; the 48x48 grid; no GT mesh.  The old16/old163 shells use the
original camera-ray construction; the near/far use the object-centred core.

### 2.35 Paired reconstruction from a common initial SDF and albedo

**Setup.**  The common init is the pipeline's pre-inverse-rendering state: the
TSDF SDF (`scenes/init_voxels/head`) and the flat default albedo (mean 0.50),
i.e. the state the original v3 run had at its takeover step.  The v3
checkpoint's NeRF emitter is loaded as the frozen light for the NeRF group;
the corrected GS light (`head_env_final_near.pt`, background shell + near lamp
at 0.7596 GL) is the frozen light for the GS group.  `PAIRED_RESET_INIT=1`
skips the SDF/albedo variables on checkpoint load, so both groups start from
the same geometry and material and differ only in the illumination.  Both
groups: same camera order/seed, the original lr schedule
(`diffuse-12-relativel1-hqq`, effective SDF lr 3e-3 at the start, albedo
1.5e-2), 64x64/spp1, `no_update_nerf`, takeover 0, 240 iterations.  The 5-step
timing gave ~12 s/step; the two concurrent 240-step runs took 44 min (NeRF)
and 62 min (GS).

**Integration checks (before training).**  (i) The training entry
(`VonMisesFisherEmitter.eval` -> `gs_env_op`) applies the per-frame
`world_transform` inverse; the direct-query scripts must do the same.  On a
rotation-90 frame the entry differs from the raw object-frame query by 58%
but matches the canonical-frame query to 3.6e-7.  (ii) The `R=10` angular
index misses the 0.7596 GL lamp; the index is now the far-shell prefilter plus
the near lamp appended to every bin, with per-Gaussian radii in `select`
(indexed vs brute force 3.3e-16; 0.2% fallback in training).  (iii) The
position gradient matches finite differences exactly per ray (e.g. the near
lamp [-74.34, 58.71, -85.36] both ways).  (iv) The adaptive 64->128 upsample
at step ~127 is handled in the SDF-change diagnostic.

**Table.**  Chamfer in the MI grid units (x 0.6666 for GL); held-out is the
20-frame foreground PSNR at 64x64; relight is the 20-frame all-image PSNR at
512x512/spp8.  No GT mesh is available locally and the authors' v1.1
`shape_data.zip` (which the release notes describe as containing GT / original
/ baseline geometries) could not be downloaded in this session (the
release-assets host timed out mid-transfer), so the references here are the v3
SDF and the 64^3 mask-based visual hull - proxies only.

| state | Chamfer->v3 | Chamfer->hull | held-out fg | relight ballroom / cathedral / lythwood | relight mean |
|---|---|---|---|---|---|
| common init (flat 0.50 albedo) | 0.00597 | 0.11096 | 30.21 (NeRF light) / 21.84 (GS light) | 23.33 / 23.21 / 20.82 | 22.45 |
| NeRF light, 240 steps | 0.00920 | 0.10942 | 29.01 (-1.20) | 22.47 / 21.59 / 19.19 (-0.86 / -1.62 / -1.63) | 21.08 (-1.37) |
| GS light, 240 steps | 0.00894 | 0.10892 | 20.01 (-1.84) | 19.00 / 18.61 / 17.26 (-4.33 / -4.60 / -3.56) | 18.29 (-4.16) |

Both groups beat their own-init held-out on only **1/20** frames, so the
degradation is per-frame consistent, not a few outliers.  The GS relight is
below the NeRF by 3.47 / 2.98 / 1.93 dB per environment (**mean 2.79, max
3.47**).  The foreground linear pred/obs brightness ratio: NeRF light
1.19 -> 1.23 (stable); GS light **1.46 -> 2.58** - the GS optimiser drives the
render 2.6x the GT brightness, the quantitative signature of the material
compensating for the light error.

The held-out deltas are against the same-light init (the init under each
group's own light).  The trained albedo at step 239 (surface mean RGB): NeRF
0.625/0.457/0.416; GS 0.686/0.561/0.523; init 0.50 flat; v3 0.533/0.385/0.343.
The GS albedo is 10-25% brighter per channel than the NeRF albedo.

**Findings.**  (1) At this 1-hour 64x64/spp1/original-lr budget neither group
improves on the common init: the NeRF control also loses 1.2 dB held-out and
0.9-1.6 dB relight, so part of the degradation is the protocol, not the light.
(2) The GS group is worse on every metric: held-out -1.84, relight -3.6 to
-4.6 (mean 2.79 dB below the NeRF, max 3.47), and the GS-vs-NeRF relight gap
widens from 0 at the init to 2.79 dB (mean) at step 239.  The GS albedo is markedly brighter - the target compensating for
the GS light's radiance error.  (3) Geometry is not the differentiator: the
two proxies move in opposite directions (both SDFs move ~0.003 away from the
v3 and ~0.0015-0.002 toward the mask-based hull; the GS is marginally closer
on both, 0.00894 vs 0.00920 to v3 and 0.10892 vs 0.10942 to the hull), so the
table only says how the surface moved relative to the two references, not
whether the true geometry improved.

**Verdict.**  The pre-registered criterion is met: the relight drops (by
3.6-4.6 dB) and the held-out does not improve, so the target is compensating
for the light error rather than recovering a better material.  The distance
scan closes; the joint reconstruction is not supported at this budget.  The
common-init protocol itself is not yet a converged reconstruction (the NeRF
control dips from the init), so a proper-budget protocol (256x256/spp8, or the
annealed lr) is the prerequisite before any light-vs-reconstruction claim.

**Caveats.**  No verified GT mesh (the v1.1 shape_data.zip download failed;
the v3 SDF is itself the NeRF-light result (the GS
is marginally closer to it, so the reference is not obviously biased toward
the NeRF group); 240 steps, 64x64/spp1, the original lr, one seed; the
relight GT is the official relit dataset; the error maps for the two 90-deg
views and the 270-deg frame 17 are in `results/vis_pair/`.


### 2.36 old16 vs the near lamp on the common init

The 23.05 dB of §2.34 for old16 was measured at the fixed **v3** SDF and
albedo.  The paired training starts from the common init (TSDF + the flat
0.50 albedo), so the two candidates were re-evaluated on that state with the
same 20 frames and the canonical-frame MIS (the same protocol as §2.34):

| environment (common init, surface) | PSNR | rotation 0 / 90 / 180 / 270 | pred/obs |
|---|---|---|---|
| old16 | 22.06 | 19.62 / 24.45 / 20.38 / 23.80 | 1.56 |
| near (0.7596 GL) | 21.97 | 20.93 / 22.28 / 21.15 / 23.52 | 1.46 |
| official GT map | 23.98 | 23.23 / 24.90 / 22.56 / 25.23 | 2.70 |
| v3 NeRF | 26.27 | 24.70 / 27.64 / 24.04 / 28.68 | 1.05 |

near - old16 = **-0.09 dB** (10/20 frames): on the actual common init the two
GS candidates are statistically tied.  The old16's v3-condition advantage
(+1.5 dB) does not survive the change of geometry/albedo; the per-rotation
pattern is mixed (old16 better at 90 deg, near better at 0/180 deg).  Both GS
candidates remain ~1.9-2.0 dB below the official map and ~4.2 dB below the
NeRF at the same state.

**Implication.**  An `old16` third training arm is not justified on the
"old16 is the best GS light" argument - it is not better than the near lamp
at the common init.  Both are equivalent GS candidates and both are well below
the NeRF environment; the paired result of §2.35 (near lamp worse than the
NeRF light for material recovery) therefore represents the GS side.


## Artefacts

* `results/p3_nearfield.json` — raw numbers for the three scenes.
* `results/round2_*.json`, `round3_*.json`, `round4_*.json`, `round5_*.json` —
  raw numbers for every round, including the fine scans and the brightness
  diagnostic.
* `probe/probe_ptir_backend.py`, `probe/probe_semantics.py` — the backend
  probes that produced §2 of the design contract.
* `results/head_env_assigned.pt`, `results/head_visual_hull.npz`,
  `results/head_shading.json`, `results/head_three_lighting.json` — Head
  environment, geometry and shading runs.
* `results/head_same_task.json`, `results/head_same_task_map.json` — GS-side
  same-task run and the oracle-environment ablation.
* `results/head_p5_comparison.json` — consolidated P5 numbers and budgets.
* `results/head_v3_emitter_compare.json`, `..._offset.json`, `..._ns32.json`,
  `..._fit2d.json`, `..._map96.json`, `..._sweep.json` — step-1 emitter-only
  comparisons and controls; `results/head_fitted_env2d.npz`,
  `results/fit2d_*.npz`, `results/official_area_*.npz` — the fitted and
  area-averaged maps; `results/head_env_192.pt` — the selected 192x96 GS
  environment.
* `experiments/head_v3_emitter_compare.py`, `probe/check_rotation_mapping.py` —
  the step-1 experiment and the four-rotation frame->rotation-id regression
  check.
* `third_party/nerf-emitter-main/results/head_v3/{ballroom,cathedral_prerotate,
  lythwood}/metric.json`, `.../novel_view/*.exr` — original-side evals.
* `results/head_paired96.json`, `third_party/nerf-emitter-main/results/
  silhouette_paired.json`, `.../geometry_paired.json` — the 96-step paired
  trend table, silhouette IoU and SDF/albedo drift.
* `third_party/nerf-emitter-main/results/head_eval/diag_*` — the relight
  panels saved by `eval.py --render-output-path` and the
  `gs_env_checkpoint: null` control (`config_gs96c_s96_nogs.yml`).
* `experiments/analyze_paired96.py`, `experiments/silhouette_paired.py`,
  `experiments/geometry_paired.py`, `experiments/eval_paired.py` — the
  analysis scripts for §2.31-§2.32.
* `experiments/head_depth_phase1.py`, `results/head_depth_phase1.json` —
  the depth-recovery table of §2.33 (chandelier triangulation, depth scan,
  held-out prediction, far-field null model, illumination share, dense
  background-depth split-half test); `results/vis_head/` holds the bright
  region overlays and the depth-map visualisations.
* `experiments/head_phase2b_lamp.py`, `results/head_phase2b_lamp*.json`,
  `results/head_phase2b_lamp_shade*.json` — Phase 2 B (§2.34): far/near lamp
  construction, centre equivalence, the four-cell shading table and the
  seed/NS=32 checks.
* `results/head_v3_compare_ns32.json` — the NS=32 run of
  `experiments/head_v3_emitter_compare.py` (v3 NeRF, GT map, old shell) on
  the same 8 frames; its 8-frame numbers are the non-converged check
  superseded by the MIS run.
* `experiments/head_phase2b_mis.py`, `results/head_phase2b_mis.json` — the
  MIS recheck (common bright-source + cosine proposal, 20 frames, six
  environments including the same-data plain shell old163 and the NeRF).
* `experiments/build_gs_light_final.py` — the final GS light
  (`results/head_env_final_near.pt`: background shell + near lamp).
* `experiments/eval_old16_common_init.py`,
  `results/head_old16_vs_near_common_init.json` — the §2.36 old16-vs-near
  evaluation on the common init.
* `configs` `config_pair_{nerf,gs}.yml` (training) and
  `config_pair_{nerf,gs}_s{0,120,240}.yml` (evaluation);
  `experiments/geometry_pair.py`, `experiments/analyze_pair.py`,
  `experiments/error_maps_pair.py`, `tools/run_pair_eval.sh`,
  `results/head_pair_table.json`, `results/geometry_pair.json`,
  `results/vis_pair/` — the paired reconstruction (§2.35).
* `tools/train_reduced.log`, `tools/eval_relight_*.log`, `tools/eval_novel3.log`
  — original-side run logs.

## What these results do **not** show

* The controlled-scene results (§P3-§2.17) use a synthetic procedural shell,
  an analytic sphere SDF and a Lambertian BSDF (the GGX is only used in the
  §2.4 shading decomposition).  The Head scene (§2.16-§2.18) is the
  original-paper scene, but its GS side is a fixed-hull proxy.
* No full material model: albedo only; roughness/metallic recovery is not
  attempted.
* The GS environment now runs inside the original SDF+BSDF optimiser
  (§2.22-§2.32), but only as a reduced-budget continuation (96 steps from
  v3 at 64x64/spp1), not the full 2320-step budget.  §2.32 shows the GS
  environment is not competitive at that protocol; a full-budget run is not
  supported by the trend.  The `572 s` / `2265 s` figures are
  target-recovery wall-clock under two GS environments; they are not a
  GS-vs-NeRF speed-up.
* The angular index is an approximate acceleration (conservative candidate
  sets + top-256); its radiance error against brute force is small but not
  zero, and no kernel/BVH implementation exists yet.
* No splatting-initialisation comparison; the environment initialisation comes
  from a perturbed true shell (§2.10), not from images.
* Cross-framework gradients are used in reverse mode under `cuda_ad_rgb`
  through the Dr.Jit custom op; forward mode is implemented but not exercised
  by the optimiser, and `llvm_ad_rgb` is no longer the default path.
