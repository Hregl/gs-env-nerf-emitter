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


### 2.37 Annealed-lr paired reconstruction: the NeRF control stabilises, the GS light still fails

**Why.** §2.35 left the protocol itself unconverged: at a constant lr the
NeRF *control* lost 1.20 dB held-out and 1.37 dB relight, so the GS-vs-NeRF
difference could not be attributed cleanly.  The formal 256x256/spp8 budget is
26-45 min/step (§2.26), i.e. 100+ h for 240 steps, so the alternative named in
§2.35 -- an annealed schedule -- was run.

**Setup.** Identical to §2.35 in everything but the lr: same common init (TSDF
+ flat 0.50 albedo), same frozen lights, same cameras/seed, 64x64/spp1, 240
iterations, `no_update_nerf`, takeover 0.  The Mitsuba SDF/albedo lrs
(3e-3 / 2e-2 at step 0) are cosine-annealed to 0 over the 240 iterations
(`PAIR_ANNEAL_STEPS=240`; the anneal is opt-in and the default path is
unchanged).  Checkpoints at 0 / 120 / 239.  Runs: 32 min (NeRF light) and
45 min (GS light), i.e. **1.41x** for the GS arm, on an RTX 4070 Ti SUPER
(environment preparation cost aside).

**Table.**  Chamfer in the MI grid units (x 0.6666 for GL); held-out is the
20-frame foreground PSNR at 64x64; relight is the 20-frame all-image PSNR at
512x512/spp8 with the official env maps.  Deltas are against the same-light
common init.

| state | Chamfer->v3 | Chamfer->hull | held-out fg | relight ballroom / cathedral / lythwood | relight mean |
|---|---|---|---|---|---|
| common init (relight = pre-step tensors; held-out = saved s0) | 0.00594 | 0.11112 | 30.19 (NeRF light) / 21.66 (GS light) | 23.35 / 23.24 / 20.91 | 22.50 |
| NeRF light, 240 annealed steps | 0.00876 (+0.0028) | 0.11019 (-0.0009) | 29.89 (-0.31) | 23.60 / 22.63 / 20.21 (+0.25 / -0.61 / -0.70) | 22.15 (-0.35) |
| GS light, 240 annealed steps | 0.00770 (+0.0018) | 0.10970 (-0.0014) | 20.03 (-1.63) | 19.83 / 19.52 / 17.80 (-3.52 / -3.72 / -3.11) | 19.05 (-3.45) |

The relight init row is rendered from the tensors dumped immediately before
the first `opt.step()` (§2.38), so the deltas are anchored at the true common
init; the saved step-0 checkpoints are already 0.05 dB below it (22.45).  That
saved-step-0 number still reproduces §2.35 to 0.02 dB, so the rerun is
protocol-equivalent apart from the schedule.  Direct comparison (the §2.35
deltas are against its own saved step 0, i.e. 0.05 dB lower baseline; against
the same pre-step init they would be -1.42 / -4.21):

| quantity | §2.35 constant lr | §2.37 annealed |
|---|---|---|
| NeRF control held-out delta | -1.20 | **-0.31** |
| NeRF control relight delta (mean) | -1.37 | **-0.35** |
| GS held-out delta | -1.84 | -1.63 |
| GS relight delta (mean) | -4.16 | -3.45 |
| GS extra loss vs the control (same pre-step init) | 2.79 | **3.10** |
| +1 dB relight bar vs init (~23.50) reached? | no | no (22.15, 1.35 short) |
| GS - NeRF relight (mean, max loss) | 2.79 (3.47) | 3.10 (3.77) |
| held-out gap init -> step 239 | 8.37 -> 9.00 (+0.63) | **8.53 -> 9.86 (+1.33)** |
| relight at step 120, GS / NeRF | -- | 19.11 / 21.89 |
| frames where the arm beats its init (held-out) | 1/20 (both) | 7/20 (NeRF) / 2/20 (GS) |
| foreground linear pred/obs, NeRF light | 1.19 -> 1.23 | 1.20 -> 1.23 |
| foreground linear pred/obs, GS light | 1.46 -> 2.58 | 1.49 -> 3.34 |
| surface albedo mean at step 239, NeRF light | 0.625/0.457/0.416 | 0.602/0.447/0.410 |
| surface albedo mean at step 239, GS light | 0.686/0.561/0.523 | 0.646/0.541/0.511 |

**Findings.**  (1) **The annealing markedly reduces the control's degradation, but
it does not reach the pre-registered bar.**  The NeRF arm now loses only
0.31 dB held-out and 0.35 dB relight (ballroom +0.25, the other two
-0.61/-0.70), against -1.20/-1.37 in §2.35.  The criterion was a **+1 dB
relight gain over the arm's own init** (23.50 dB); the run gives
22.15 dB, so the bar is missed by 1.35 dB.  A learning rate that reaches zero
stops the parameters from moving; that alone does not establish a converged
reconstruction.  The 26-45 min/step figure for 256x256/spp8 is still an
extrapolation from the old trajectory, not a measurement on this GPU.
(2) **The GS-specific loss survives and is now attributable to the arm.**  The
GS arm loses 1.63 dB held-out and 3.45 dB relight against its own init,
improves on only 2/20 frames (median -1.19), and is below the NeRF arm on every
environment (mean gap 3.10 dB, max 3.77).  Relative to each arm's own init the
control is -0.35 dB and the GS arm -3.45 dB, i.e. **3.10 dB of extra loss**.
The degradation is front-loaded: by step 120 the GS relight is already
19.11 dB (-3.32) and the remaining 120 steps change it by only -0.06 dB; the
first half of the run is where to look for the cause.
(3) **The mechanism is unchanged.**  The GS surface albedo is 1.1-1.2x the
NeRF's per channel (0.646/0.541/0.511 vs 0.602/0.447/0.410; init 0.50, v3
0.533/0.385/0.343), and the foreground linear pred/obs brightness ratio rises
1.49 -> 3.34 under the GS light vs 1.20 -> 1.23 under the NeRF light: the
optimiser still buys training fit with albedo gain, and the relight with the
official maps exposes it.  (4) **The available geometry proxies do not explain
the gap.**  Both SDFs move ~0.002 away from the v3 SDF and ~0.001 toward the
mask hull; GS is marginally closer to both (0.00770 vs 0.00876 to v3; 0.10970
vs 0.11019 to the hull).  v3 and the 64^3 mask hull are proxies, and global
Chamfer is insensitive to the local normal or shadowing differences that could
matter for relighting.  The step-0 meshes differ slightly (7140 vs 7154
points) although both arms start from the same initialization; the pre-step
tensors and the effective lr are verified directly in §2.38.

**Verdict.**  The schedule removes most of the protocol artifact: the NeRF
control is close to stable, so the paired comparison is informative.  What the
round establishes is bounded: **the current frozen near-lamp + background
shell, under this Head protocol, produces 3.10 dB of extra relight loss in the
learned target**, with the material compensating by brightening (pred/obs
1.49 -> 3.34).  It does not show that the 3DGS representation itself is
responsible, because only this one environment representation was tested, and
the data do not yet separate the material from the geometry contribution (the
cross-relight in §2.38 is the first step).

**Caveats.**  One seed; 64x64/spp1 is still below the formal 256x256/spp8
(whose 26-45 min/step is an extrapolation from the old trajectory, not a
measurement on this GPU); the +1 dB relight bar is missed (22.15 vs 23.50);
no GT mesh (the v3 SDF and the
64^3 mask hull are proxies); the relight GT is the official relit dataset; the
step-0 checkpoints are saved after one optimiser step (SDF mean |diff|
~1.8e-4); the anneal horizon equals the run length, so the endpoint lr is 0 by
construction; the GS light is the 0.7596 GL near lamp of §2.34.  An `old16`
third arm is still not justified (§2.36).


### 2.38 Cross-relight: the extra loss follows the albedo, not the SDF

**Common-init check.**  The two arms' SDF and albedo tensors were dumped
immediately before the first `opt.step()` (`PAIR_DUMP_INIT=1`, one-iteration
runs; `results/pair_init_{nerf,gs}/`).  The tensors are bit-identical across
the arms -- the sha256 of the 64^3 SDF and of the 64^3x3 albedo match, max
|diff| = 0, albedo mean exactly 0.500000 -- and the lr the first step actually
used is the same in both (SDF 3e-3, albedo 2e-2).  The small step-0 mesh
difference (7140 vs 7154 points) is therefore the single update taken under
each light, not a different initialization.  Rendering that pre-step init
under the three official maps gives 23.35 / 23.24 / 20.91 (mean 22.50 dB),
0.05 dB above the saved step-0 checkpoints; the relight deltas of §2.37 are
anchored at this number.

**Cross-relight.**  The step-239 SDF and albedo were swapped between the two
checkpoints (everything else kept from the base arm) and evaluated with the
same 20 frames, seed and three official env maps
(`tools/make_cross_relight_ckpts.py`, `tools/run_cross_relight_eval.sh`):

| SDF / albedo | ballroom | cathedral | lythwood | mean | vs NeRF arm |
|---|---|---|---|---|---|
| NeRF / NeRF (NeRF arm) | 23.60 | 22.63 | 20.21 | 22.15 | -- |
| NeRF / GS (mix A) | 20.19 | 19.84 | 17.96 | 19.33 | **-2.82** |
| GS / NeRF (mix B) | 23.70 | 22.55 | 20.25 | 22.17 | **+0.02** |
| GS / GS (GS arm) | 19.83 | 19.52 | 17.80 | 19.05 | -3.10 |

**Findings.**  (1) **The material carries the loss.**  With the NeRF SDF
unchanged, swapping in the GS albedo reproduces 2.82 of the 3.10 dB gap (91%
under this swap order); with the GS SDF unchanged, swapping in the NeRF albedo
removes it (22.17 vs 22.15 for the NeRF arm, +0.02).  (2) **SDF swaps change
the mean by at most 0.3 dB.**  In the same NeRF->GS direction: at fixed NeRF
albedo the SDF swap gives +0.02 dB; at fixed GS albedo it gives -0.28 dB.
A more robust statement than the dB ratio is therefore: **swapping the albedo
costs about 3 dB on either SDF (-2.82 and -3.12), while swapping the SDF moves
the three-environment mean by no more than 0.3 dB on either albedo.**
(3) The mixed states behave like their albedo: mix A sits 0.28 dB above the GS
arm, mix B within 0.02 dB of the NeRF arm, in every environment
(ballroom/cathedral/lythwood gaps vs the NeRF arm: -2.25/-2.79/-3.41 for A;
+2.45/+3.03/+3.87 for B vs the GS arm).

**Verdict.**  Under this protocol the additional loss is carried by the
learned material, not by the SDF.  This is the "GS albedo reproduces most of
the loss" branch of the pre-registered decision rule: the next round should
target the environment brightness fit and albedo constraints (an albedo anchor
or regulariser, and a per-region brightness calibration of the GS light),
rather than local normals or self-occlusion.  The attribution is between these
two endpoints: whether a *better* geometry would also change the relight is not
tested, and a true geometric comparison needs a GT surface.  The result does
not generalise beyond this one near-lamp + shell representation and the Head
protocol.

**Caveats.**  One seed; only the step-239 checkpoints; SDF and albedo are 128^3
grids; the relight path does not use the checkpoint's own emitter, so the
mixture keeping the base arm's remaining state is harmless; the relight GT is
the official dataset.


### 2.39 First-update diagnostic: which light error drives the material

**Setup.**  One iteration per arm with `PAIR_GRAD_DIAG=1`.  The two runs share
the bit-identical init (SDF sha256 and albedo sha256 equal, §2.38), the same six
training cameras (images 102/172/167/95/114/135), the same pixel samples (the
observed RGB is bit-identical across arms; the rendered masks differ by
<1e-7), and the same albedo (0.50); only the frozen light differs.  Per-camera
predicted/observed RGB and masks were saved, plus the accumulated step-0
gradient of the loss w.r.t. the albedo volume (regulariser included).

**Prediction error at the init.**  pred/obs on the foreground, per channel,
split by the observed-luminance median:

| arm | half | R | G | B | frac pred>obs R/G/B |
|---|---|---|---|---|---|
| NeRF | all | 0.784 | 1.245 | 1.457 | 0.28 / 0.73 / 0.78 |
| NeRF | bright | 0.759 | 1.174 | 1.355 | 0.28 / 0.74 / 0.79 |
| NeRF | dark | 0.841 | 1.449 | 1.793 | 0.28 / 0.72 / 0.78 |
| GS | all | 1.058 | 1.846 | 2.369 | 0.43 / 0.67 / 0.72 |
| GS | bright | 1.032 | 1.753 | 2.218 | 0.40 / 0.57 / 0.61 |
| GS | dark | **1.122** | **2.113** | **2.871** | 0.46 / 0.76 / 0.84 |

At the grey init both lights under-predict R and over-predict G/B.  The GS
light's G/B over-prediction is 1.5-1.6x the NeRF's and is largest on the dark
side.  Note that pred/obs here is a *shading* error: it also contains the
difference between the real material and the 0.50 grey used for the init.  The
GS R channel is 1.058 in the aggregate but only 43% of its samples have
pred > obs, i.e. most R samples are under-lit and the aggregate ratio is
slightly above 1.  GS also leaves a much larger severely-underestimated tail:
pred < obs/2 in 12% (G) and 11% (B) of the foreground samples, vs 3% / 3% for
the NeRF light.

**Albedo gradient at the first update.**  Volume gradient on the surface band
(|SDF| < 0.02), per channel; the descent direction is -grad, and the last
column is the actual 0 -> 120 surface-albedo change:

| arm | grad R | grad G | grad B | 0->120 albedo R / G / B |
|---|---|---|---|---|
| NeRF | -1.10e-5 | +4.11e-7 | +2.91e-6 | +0.102 / -0.054 / -0.092 |
| GS | -1.89e-5 | -9.25e-6 | -8.69e-6 | +0.142 / +0.040 / +0.012 |

The channel-level first-step direction predicts the 0 -> 120 change in both
arms: the NeRF light pushes R up and G/B down, the GS light pushes all three
up.  Voxel-wise the first-step sign does not predict the 0 -> 120 change
(agreement ~0.16), i.e. the field reorganises within the first tens of steps --
but the channel-level sign that is measured in the relight table is set at
step 0.

**Where the upward pressure comes from.**  The relative-L1 weight is
(o+eps)/(p+eps)^2 for p<o, so samples the light renders far too dark dominate
the *pixel* loss derivative.  In the severely-underestimated bin (pred<obs/2)
GS carries 2.5x (G) and 3.7x (B) the NeRF arm's upward loss-derivative mass
(G -1.3e4 vs -5.2e3, B -2.7e4 vs -7.3e3 in dL/dp units).  These numbers are the
loss derivative w.r.t. the *prediction*, before the material Jacobian
dp/d(rho); §2.40 measures the actual albedo-gradient contribution of the same
bin by back-propagating it separately and checks that tail + rest reproduces
the full albedo gradient.

**Verdict.**  The GS light biases the material from the first step, in G/B,
through a two-tailed radiometric error: most of the object is over-lit in G/B
(most strongly on the dark side, 2.1x/2.9x the observed), while a much larger
population of samples is rendered nearly black and dominates the relative-L1
gradient through 1/p^2.  The next round should therefore target the G/B
dynamic range of the frozen near-lamp + shell (the background shell's
contribution to shadowed directions first) together with an albedo anchor or
regulariser that limits the 1/p^2-driven brightening.  This experiment does
not say whether the near lamp or the shell dominates the error; the
per-component calibration on training background pixels is the next step.

**Caveats.**  One seed; six training cameras at step 0, 64x64/spp1; the saved
gradient is the accumulated step-0 gradient including the SDF regulariser (the
albedo regulariser is a Laplacian with weight 1e-7); the voxel-wise correlation
is weak, so only the channel-level attribution is supported; no GT geometry.


### 2.40 Background-only light calibration (item 2): the gate fails

**Method.**  The frozen light is split into its two components (background
shell, near lamp) by zeroing the *emitted radiance* of the other component
while keeping its opacity, so transmittance and occlusion are unchanged; the
decomposition is exact (max relative error 4.6e-18).  One non-negative RGB
gain per component multiplies that component's radiance, which is exact for
the compositing.  Gains are fitted on background pixels of 24 training
cameras (indices 17-43) and selected on 16 disjoint cameras (44-61), at
stride 16 (17,219 fit / 11,339 held-out rays); neither set is among the 16
frames used to build the shell nor among the 20 relight-evaluation frames.
Four candidates: original, lamp only, shell only, both.

| model | lamp gain R/G/B | shell gain R/G/B | fit rel | held-out rel | held-out lamp-dom (n=632) | held-out shell-dom (n=10707) |
|---|---|---|---|---|---|---|
| original | 1 / 1 / 1 | 1 / 1 / 1 | 1.453 | 1.258 | 23.53 | 0.947 |
| **lamp only (selected)** | **0.0373 / 0.0357 / 0.0333** | 1 / 1 / 1 | 1.047 | **0.947** | **0.978** | 0.947 |
| shell only | 1 / 1 / 1 | 0.0004 / 0.0003 / 0.0003 | 1.402 | 1.308 | 23.37 | 1.000 |
| both | 0.041 / 0.039 / 0.036 | ~0.0005 | 1.000 | 1.000 | 1.011 | 1.000 |

The shell explains the held-out background only in part: per camera the
correlation is 0.67-0.85 on roughly two thirds of the views and the relative
error is 1.1-5.9 on the rest (near-field parallax / the chandelier), so the
shell gain is not identifiable -- the 6-parameter fit collapses to predicting
about zero, whose relative error is exactly 1.0.  The selected lamp gain is
driven by the 632 lamp-dominated rays and is essentially channel-flat.

**Target check at the true init.**  Three consecutive training batches, same
init and pixels for both lights; pred/obs on the foreground, the observed-
luminance halves, the severely-underestimated tail (pred<obs/2) and the
albedo-gradient mean on the surface band:

| light | batch | pred/obs R/G/B | bright side | dark side | tail R/G/B | albedo grad R/G/B |
|---|---|---|---|---|---|---|
| original | step 0 | 1.063 / 1.857 / 2.384 | 1.071 / 1.865 / 2.389 | 1.029 / 1.802 / 2.341 | 0.22 / 0.11 / 0.10 | -1.95 / -0.99 / -0.96 e-5 |
| original | step 1 | 1.251 / 2.058 / 2.601 | 1.044 / 1.682 / 2.076 | 1.942 / 3.555 / 5.124 | 0.41 / 0.27 / 0.28 | -1.25 / -1.39 / -2.25 e-5 |
| original | step 2 | 1.497 / 2.602 / 3.278 | 1.550 / 2.675 / 3.305 | 1.274 / 2.246 / 3.116 | 0.29 / 0.16 / 0.15 | -0.77 / -0.31 / -0.10 e-5 |
| calibrated | step 0 | 0.541 / 0.813 / 0.867 | 0.440 / 0.659 / 0.700 | 1.022 / 1.784 / 2.308 | 0.33 / 0.17 / 0.16 | -1.21 / -0.68 / -0.29 e-5 |
| calibrated | step 1 | 0.360 / 0.485 / 0.470 | 0.263 / 0.354 / 0.337 | 0.688 / 1.018 / 1.117 | 0.59 / 0.40 / 0.41 | -0.49 / -0.45 / -0.49 e-5 |
| calibrated | step 2 | 0.365 / 0.520 / 0.519 | 0.266 / 0.374 / 0.363 | 0.771 / 1.210 / 1.450 | 0.55 / 0.40 / 0.40 | -0.58 / -0.35 / -0.29 e-5 |

**Tail contribution (original light, step 0).**  Back-propagating the
severely-underestimated samples alone gives albedo-gradient means
-1.59 / -1.13 / -1.21 e-5, against the full -1.95 / -0.99 / -0.96 e-5: the
tail is 82% of the R gradient and **114% / 126% of the G/B gradient**, i.e. the
rest of the pixels push G/B *down* (+1.4e-6 / +2.5e-6).  tail + rest
reproduces the full albedo gradient to 4.1% L2 (the residual is the albedo
regulariser plus the mask term), so the split is consistent and the §2.39
reading holds for the actual material gradient, not only for the pixel loss
derivative.

**Gate.**  (1) The held-out background improves, 1.258 -> 0.947.  (2) On the
target the calibrated light fixes the bright side's G/B over-brightness
(1.87/2.39 -> 0.66/0.70) but overshoots into under-lighting, and it degrades R
(1.07 -> 0.44); the dark side is essentially unchanged (1.80/2.34 ->
1.78/2.31) because it is shell-dominated and the shell gain was rejected by
the held-out fit; the severely-underestimated tail grows (G 0.11 -> 0.17) and
its up-gradient roughly halves.  So one end (G/B, bright side) improves while
another (R, under-lit bright side) worsens.  Per the pre-registered rule the
calibration is **not admitted to the 120-step retrain**.

**Reading.**  No single RGB gain per component, selected on background, meets
the gate.  The near lamp's direct-view radiometry is inconsistent with its
illumination in a channel-dependent way: matching the background lamp pixels
needs ~0.037 on all channels, while the target's over-brightness would be
fixed by roughly 0.88 / 0.21 / 0.12 (R/G/B, first-order interpolation of the
step-0 ratio), and the dark-side over-brightness is shell-dominated and
untouched by the accepted gain.  The failure is therefore in the component
representation / angular distribution, not in a global radiometric scale.
Next candidates (not run): a near-lamp representation whose direct-view and
illumination radiometry are consistent (angular size, opacity, distance), or
a correction of the shell's angular radiance distribution; plus an albedo
anchor/regulariser against the 1/p^2-driven tail.

**Caveats.**  One seed; stride 16; fit and validation cameras disjoint from
the shell-fit and relight-evaluation frames; the target batches at steps 1-2
follow each run's own 3-step trajectory, so their states differ slightly
between lights (step 0 is the clean comparison); gains are per-component RGB
with no per-direction correction; only the two-component split is tested.


### 2.41 Foreground lamp/shell decomposition: what the calibration breaks and why batch 1 differs

**Setup.**  Fixed true init (pre-first-step TSDF + 0.50 albedo), two sampling
batches (step 0: images 102/172/167/95/114/135; step 1:
118/30/64/58/16/90), same cameras, masks and pixels for every light.  Four
renders per batch differ only in the emitted radiance: orig, calibrated
(g*lamp + shell, g = 0.0373/0.0357/0.0333), lamp-only (shell emission zeroed,
opacity kept) and shell-only.  The Mitsuba/Mitsuba-Adam learning rates are set
to 1e-12 so both batches stay at the init (Adam requires lr>0); 380 and 200
foreground pixels.

**Reproduction (dark-side G/B pred/obs).**

| batch | fixed-init orig | fixed-init calib | §2.40 orig | §2.40 calib |
|---|---|---|---|---|
| 0 | 1.793 / 2.325 | 1.781 / 2.303 | 1.802 / 2.341 | 1.784 / 2.308 |
| 1 | 4.056 / 5.836 | 1.067 / 1.196 | 3.555 / 5.124 | 1.018 / 1.117 |

Batch 0 reproduces.  Batch 1 does not, for a known reason: the §2.40 batch-1
renders were taken after one Adam step (the first update moves surface albedo
by up to ~2e-2), while §2.41 renders both batches at the true init as
requested.  The camera sets, masks and observed pixels are identical; the
direction of the effect is unchanged.

**Decomposition residuals.**  No constant fixed term: the per-pixel median
residual is exactly 0 for both identities and all channels.

| identity | batch | mean abs residual R/G/B | max abs R/G/B | median |
|---|---|---|---|---|
| orig - (lamp+shell) | 0 | 0.0214 / 0.0213 / 0.0107 | 3.91 / 3.87 / 1.94 | 0 / 0 / 0 |
| orig - (lamp+shell) | 1 | 0.0104 / 0.0105 / 0.0053 | 0.41 / 0.41 / 0.21 | 0 / 0 / 0 |
| cal - (g*lamp+shell) | 0 | 7.4e-4 / 7.1e-4 / 3.3e-4 | 0.146 / 0.138 / 0.065 | 0 / 0 / 0 |
| cal - (g*lamp+shell) | 1 | 1.9e-4 / 1.8e-4 / 8.4e-5 | 8.7e-3 / 8.6e-3 / 4.1e-3 | 0 / 0 / 0 |

The orig-split residual is a heavy tail on a few bright pixels (95th
percentile |res| 0.02 at batch 0, 0.05 at batch 1), i.e. spp1
emitter-sampling/MIS differences when a component's emission is zeroed, not a
systematic contribution.  The calibrated identity is an order of magnitude
tighter (relative 0.8-0.9% and 0.1%).

**Group A -- pixels newly in the severe tail under the calibrated light**
(p_orig >= obs/2 and p_cal < obs/2):

| batch | ch | n | frac fg | lamp-share median (all fg) | MAE orig -> cal | signed orig -> cal |
|---|---|---|---|---|---|---|
| 0 | R | 37 | 9.7% | 0.86 (0.00) | 0.201 -> 0.120 | +0.164 -> -0.120 |
| 0 | G | 20 | 5.3% | 0.91 (0.00) | 0.127 -> 0.067 | +0.116 -> -0.067 |
| 0 | B | 22 | 5.8% | 0.91 (0.00) | 0.056 -> 0.029 | +0.047 -> -0.029 |
| 1 | R | 34 | 17.0% | 0.78 (0.007) | **0.094 -> 0.143** | +0.056 -> -0.143 |
| 1 | G | 26 | 13.0% | 0.83 (0.011) | 0.128 -> 0.110 | +0.099 -> -0.110 |
| 1 | B | 28 | 14.0% | 0.87 (0.017) | 0.065 -> 0.044 | +0.056 -> -0.044 |

The new tail is strongly lamp-concentrated (median lamp share 0.78-0.91,
against ~0 over the whole foreground).  In batch 0 the calibration reduces the
absolute error of these pixels (they were over by more than they are now
under); in batch 1 it increases the R MAE and slightly reduces G/B.

**Group B -- dark-side pixels already over-bright under the original light**
(dark side + p_orig > obs):

| batch | ch | n | frac of dark | shell-only still over | signed orig / calib / shell |
|---|---|---|---|---|---|
| 0 | R | 94 | 49% | 1.00 | +0.0131 / +0.0131 / +0.0131 |
| 0 | G | 154 | 81% | 0.987 | +0.0118 / +0.0117 / +0.0117 |
| 0 | B | 166 | 87% | 0.994 | +0.0047 / +0.0047 / +0.0047 |
| 1 | R | 44 | 44% | 0.545 | +0.205 / +0.0009 / -0.0070 |
| 1 | G | 63 | 63% | 0.698 | +0.156 / +0.0109 / +0.0056 |
| 1 | B | 67 | 67% | 0.716 | +0.0729 / +0.0050 / +0.0027 |

Batch 0's dark side is **shell-dominated on the selected over-bright pixels**:
scaling the lamp changes their signed error by at most 1e-4 and the shell-only
render still exceeds the observation on 98.7-100% of them, i.e. the shell
alone reproduces almost all of the over-brightness.  Batch 1's dark side is
**lamp-dominated**: the calibration removes most of it, leaving a small shell
component (still over on ~70% of the pixels but with a signed error 10-30x
smaller).

**Per-camera accounting (batch 0, G, same global dark mask as the 154-pixel
table).**  Denominators are the per-camera counts; cam 172 has **0** pixels
under this mask (the earlier +0.18/-0.016 entry for cam 172 came from a
camera-local median mask, 14 px, and is used only as the lamp-affected control
in §2.42):

| camera | n | orig - obs | shell - obs |
|---|---|---|---|
| 102 | 73 | +0.0075 | +0.0075 |
| 167 | 29 | +0.0168 | +0.0168 |
| 95 | 12 | +0.0156 | +0.0156 |
| 114 | 5 | +0.0124 | +0.0079 |
| 135 | 35 | +0.0155 | +0.0154 |
| **weighted** | **154** | **+0.0118** | **+0.0117** |

The shell reproduces the over-brightness on 97-100% of the selected pixels on
every camera except cam 114 (5 px, partial lamp contribution).  The regions are
the lower-central image band: cam 102 left (u 0.00-0.31, v 0.48), cam 167 full
width at v 0.78, cam 95 centre, cam 135 left/centre at v 0.80.

**Verdict and next step.**  Both effects hold.  (1) The new tail is
lamp-concentrated, and the calibration over-corrects R there (batch-1 R MAE
rises), consistent with the near lamp's channel-dependent inconsistency
(direct-view fit needs ~0.037 channel-flat; the target would need roughly
0.88 / 0.21 / 0.12) -- priority: the near lamp's angular size and direction
distribution.  (2) On the selected over-bright dark-side pixels of batch 0,
the shell alone reproduces almost all of the over-brightness and the accepted
lamp gain leaves it unchanged; cameras 102 / 167 / 95 / 135, mainly the
lower-central image band, are the regions to inspect the shell's
incident-direction distribution.  Limited to the grey init and these two batches; the true
material is unknown.

**Caveats.**  spp1; the orig split has heavy-tailed sampling residuals (median
zero) so the group aggregates are robust but individual bright pixels can
deviate; masks are fixed from the original render; lr = 1e-12 is used only to
hold the init (Adam requires lr > 0).


### 2.42 Incident-direction probes: no stable shell direction at this sampling

> **Superseded note (added after §2.43).**  The magnitude tables below were
> produced with an estimator weight bug: the directions are cosine-weighted
> (pdf = cos/pi), so the correct diffuse estimator is (1/N) sum L * vis; the
> script multiplied by an extra cos/pi.  The offline check and the corrected
> values are in §2.43; the qualitative instability of the shell probes
> persists, but the numbers below should be read as the buggy first pass.

**Purpose.**  §2.41 leaves two questions: where the new severe-underestimate
tail is (which pixels) and which *world directions* illuminate the dark-side
over-bright pixels.  This section fixes the true init and probes a few pixels
in world-direction space.

**Per-camera accounting (verification of the §2.41 table).**  Same global dark
mask, batch 0, G channel:

| camera | n | orig - obs | shell - obs | shell still over |
|---|---|---|---|---|
| 102 | 73 | +0.0075 | +0.0075 | 1.000 |
| 167 | 29 | +0.0168 | +0.0168 | 1.000 |
| 95 | 12 | +0.0156 | +0.0156 | 1.000 |
| 114 | 5 | +0.0124 | +0.0079 | 0.800 |
| 135 | 35 | +0.0155 | +0.0154 | 0.971 |
| **weighted** | **154** | **+0.0118** | **+0.0117** | 0.987 |

The weighted row reproduces the 154-pixel totals exactly.  Cam 172 has **0**
pixels under this mask; its earlier +0.18/-0.016 came from a camera-local
median mask (14 px), used only as the lamp-affected control here.  The wording
is therefore "on the selected over-bright pixels, the shell alone reproduces
almost all of the over-brightness", not "the lamp contributes nothing" in
general.

**Probe method.**  Fixed init (`pair_init_exact`), eight probes: three pixels
from cam 102 and three from cam 167 (global dark mask, shell still over) and
two from cam 172 (camera-local mask, lamp-affected).  The step-0 diagnostic
renders are 16x16, so each candidate pixel is hit-tested on a sub-pixel grid
and only hitting candidates are kept (the centre sub-position hit in all eight
cases).  At the surface point a fixed set of 256 cosine-weighted incident
directions is used for all lights, with the same shadow-ray visibility against
the SDF and the same diffuse weight cos/pi; two independent seeds.  GS queries
use the emitter's per-frame inverse transform for both the surface point and
the directions; NeRF uses the frozen vMF emitter.  Contributions are binned in
world coordinates (45 deg bins); the quantity is the per-bin GS-minus-NeRF
G/B contribution.

**Estimator validation.**  The probe's 0.5*mean irradiance (albedo 0.50)
against the 16x16 rendered prediction at the same pixel: cam 102 probes
1.0-1.7x, cam 172 probes 0.10-0.16x, cam 167 probes 0.02-0.06x.  The cam 167
probes are not usable for absolute attribution (the centre-ray surface point
differs strongly from the 16x16 pixel average; likely silhouette/visibility),
and the cosine sampling has a large variance for the small near lamp, so only
the *direction pattern* is interpretable, and only coarsely.

**Probe table** (G channel; totals are sums over the 256 directions; top bin
is the largest GS-minus-NeRF bin):

| probe | seed | mean E_G | lamp / shell / NeRF | top bin (az, el, n) | dGS-NeRF G/B |
|---|---|---|---|---|---|
| 102 (5,14) | 0 | 0.0286 | 3.19 / 4.12 / 5.18 | 112, 22, 9 | +1.88 / +0.92 |
|  | 1 | 0.0192 | 0.15 / 4.77 / 5.43 | 22, -22, 32 | +0.09 / +0.04 |
| 102 (4,14) | 0 | 0.0278 | 3.79 / 3.32 / 4.77 | 112, 22, 13 | +3.53 / +1.77 |
|  | 1 | 0.0362 | 5.61 / 3.67 / 4.63 | 112, 22, 18 | +5.40 / +2.78 |
| 102 (5,13) | 0 | 0.0407 | 6.17 / 4.24 / 5.05 | 112, 22, 13 | +3.25 / +1.58 |
|  | 1 | 0.0461 | 8.06 / 3.74 / 5.94 | 112, 67, 7 | +5.69 / +2.87 |
| 167 (5,13) | 0 | 0.0030 | 0.00 / 0.77 / 0.21 | 202, -22, 19 | +0.07 / +0.03 |
|  | 1 | 0.0030 | 0.00 / 0.77 / 0.22 | 247, 67, 13 | +0.08 / +0.03 |
| 167 (4,13) | 0 | 0.0031 | 0.00 / 0.76 / 0.34 | 202, -22, 21 | +0.08 / +0.04 |
|  | 1 | 0.0029 | 0.00 / 0.76 / 0.31 | 247, 67, 13 | +0.07 / +0.02 |
| 167 (6,13) | 0 | 0.0035 | 0.00 / 0.90 / 0.45 | 202, -22, 23 | +0.10 / +0.05 |
|  | 1 | 0.0036 | 0.00 / 0.91 / 0.48 | 247, 67, 17 | +0.12 / +0.04 |
| 172 (8,9) | 0 | 0.0345 | 24.4 / 1.96 / 3.28 | 22, 22, 24 | +2.69 / +1.43 |
|  | 1 | 0.0846 | 33.1 / 2.43 / 3.70 | 22, -22, 42 | +6.35 / +3.23 |
| 172 (9,13) | 0 | 0.0457 | 31.4 / 3.37 / 5.22 | 67, 22, 12 | +7.20 / +3.60 |
|  | 1 | 0.0776 | 36.7 / 3.65 / 6.40 | 67, 22, 21 | +14.9 / +7.55 |

**Findings.**  (1) **The shell probes do not give a repeatable direction.**
For cam 102 all three seed-0 top bins sit at az 112/el 22, but seed 1 moves
one to az 22/el -22 and another to el 67; the magnitudes differ by 1.5-2x and
the top-bin GS-minus-NeRF share is 1-6 (G) in units where the full probe
irradiance is ~0.03-0.05.  For cam 167 the two seeds disagree completely
(202,-22 vs 247,67) and the magnitudes are tiny; those probes are additionally
invalidated by the 25x probe/render discrepancy.  (2) **The lamp-affected
controls share a coarse direction band.**  Both cam-172 probes put the
lamp-driven excess at low elevation (|el| <= 22 deg) and azimuth 22-68 deg in
both seeds; the magnitudes still vary 1.5-2x and the exact bin can shift by one
45 deg cell, so this is a direction *range*, not a localised shell region.
(3) The GS-minus-NeRF difference is positive wherever the lamp is sampled and
negligible in the shell-only probes' bins; the NeRF reference is not the source
of the dark-side excess on cam 102/167.

**Verdict.**  Per the pre-registered rule, the dark-side over-brightness is
**not localised to a repeatable, separately modifiable shell region** at this
sampling.  The record is "no stable direction identified": the shell probes
vary with point and seed, and only the lamp control supports a coarse
low-elevation azimuth range.  This step does not advance the main line to a
targeted shell edit; the next methodological step would be light/emitter
importance sampling (or a higher-resolution render) so that the probe estimate
no longer depends on the 16x16 pixel footprint and on cosine-sampling
variance.

**Caveats.**  Two seeds, 256 spp, 45 deg bins; the cam 167 probes are not
usable for absolute attribution; the probe's absolute scale differs from the
16x16 render by 0.02-1.7x depending on the camera (pixel-footprint averaging
and sampling variance); NeRF is a paired reference and the true albedo is
unknown; conclusions are limited to the grey init and these two batches.


### 2.43 Offline verification and the three-pixel footprint recheck

**Offline verification (all 8 probes, both seeds).**  Recomputed from the raw
per-direction contributions (`results/probe_bin_verification.json`):

| check | result |
|---|---|
| per-light totals recomputed vs stored | max difference **0.0** (all 16 probe/seed rows) |
| sum of all 45 deg bins vs total | max difference **3.6e-15** |
| mean irradiance recomputed vs stored | max difference **0.0** |

So the aggregation and binning are exact; the probes' internal arithmetic is
not the source of any discrepancy.

**cam 102 (4,14), the repeatable bin (az 112.5, el 22.5).**  The bin is
lamp-dominated, not shell-related:

| seed | n samples | shell G | lamp G | NeRF G | GS G | dGS-NeRF G | shell share of GS | bin share of total dGS-NeRF |
|---|---|---|---|---|---|---|---|---|
| 0 | 13 | 0.0494 | 3.671 | 0.191 | 3.720 | 3.529 | **1.3%** | 1.51 |
| 1 | 18 | 0.0599 | 5.611 | 0.268 | 5.671 | 5.404 | **1.1%** | 1.16 |

The repeatable candidate direction is therefore the **near lamp's** direction;
it is not a shell region to edit.  (The bin's difference exceeds the total
because other bins are negative for GS-minus-NeRF.)

**Estimator weight bug found in the first pass.**  Directions are sampled with
pdf = cos/pi, so the diffuse estimator is (1/N) sum L*vis; the first-pass
scripts multiplied by an extra cos/pi, underestimating the irradiance by
roughly cos/pi (~3-10x for typical directions, more at grazing).  This is the
dominant part of the cam 172 "in-table" difference: before the fix the probe
0.5*E was 0.05-0.08 against the 0.51 render (ratio 0.10-0.16); after the fix
the cam 172 footprint estimate is 0.24-0.28 (ratio 0.47-0.54).  A second check
rules out the reference query: in the same scene at the cam 172 surface point,
the Mitsuba GS emitter's eval and the Python query agree to 1.30x overall and
1.38x on lamp-dominated directions (`results/emitter_vs_query_check.json`),
with max per-direction differences on a few bright samples.

**Three-pixel footprint recheck (8x8 sub-positions inside the 16x16 pixel,
same lights, visibility, cosine sampler, corrected weights).**

| pixel | sub-hits | rendered G | footprint 0.5E G (seed 0 / 1) | ratio (seed 0 / 1) |
|---|---|---|---|---|
| 102 (4,14) | 39/64 | 0.0136 | 0.1597 / 0.1256 | **11.8 / 9.2** |
| 167 (5,13) | 64/64 | 0.0744 | 0.0088 / 0.0123 | **0.12 / 0.17** |
| 172 (8,9) | 64/64 | 0.5063 | 0.2752 / 0.2402 | **0.54 / 0.47** |

The bins sum to the footprint estimate to ~1e-13 (by construction), but the
footprint estimate still does not reproduce the rendered pixel: 102 is ~10x
high, 167 ~7x low, 172 ~2x low.  The pixel-footprint sampling alone does not
explain this.  Two further observations: (i) cam 102 (4,14) is a mixed pixel
(only 39/64 sub-rays hit the foreground; the render averages foreground and
background), and its few lamp-visible sub-positions dominate; (ii) the render
is a single spp sample through the 16x16 film with the emitter's own
MIS/light-sampling, while our estimator is a plain cosine-hemisphere integral
of the same emitter at a different set of surface points and samples.

**Corrected probe directions.**  After the weight fix the direction pattern
is more coherent than in §2.42: all four cam-172 seed/probe rows put the top
bin at **(az 67.5, el 22.5)** (the lamp control), five of the six cam-102
rows at **(az 112.5, el 22.5)** -- and the cam 102 (4,14) breakdown above
shows that bin is lamp-dominated (shell 1.1-1.3%) -- while the cam 167 probes
still disagree between seeds (202,-22 vs 248-292, 68) and are the least
reliable (probe/render 0.12-0.17).  So the *lamp* direction is repeatable at
the 45 deg bin level; the shell does not produce a repeatable top bin.  This
cannot yet be tied to the render, because the estimator-render alignment
below fails.

**Verdict (round completion criteria).**  The offline check passes, and the
cam 172 table difference is explained by the cosine-weight bug plus the
footprint/mixed-pixel statistics.  The stricter criterion -- the three pixels'
direction bins reproducing the rendered contribution with the same samples --
is **not met** (ratios 0.12-12).  Per the pre-registered rule we do **not**
switch to emitter importance sampling; the record is that the render-side
sample accounting has to be instrumented (the actual film samples and path
contributions, or a higher-resolution render without mixed 16x16 pixels)
before the direction bins can be compared to the render.  The repeatable
directions found (cam 102 az 112/el 22, cam 172 az 68/el 22) are both
lamp-dominated, so they do not identify a shell region to modify.

**Caveats.**  Corrected estimator: (1/N) sum L*vis with cosine-weighted
directions; 8x8 footprint grid; the rendered pixel is a single spp sample;
the render and the probe differ in the emitter sampling (MIS vs hemisphere);
true albedo unknown; limited to the grey init and batches 0-1.


### 2.44 Single-pixel reconciliation in the actual renderer: what a pixel contains

**Setup.**  Cam 167, 16x16 film pixel (5,13).  The training integrator
(`sdf_direct_reparam_onesamplemis`) is a Python class, so its `sample` was
wrapped to record, for every primal wavefront, the returned radiance per ray
and the AOVs (shading point, `si_wi`, guiding/MIS weight, active mask); the
normal training entry point (`train.py`, fixed-init config, original seed)
performs the render.  Nothing was re-sampled.

**What the integrator does (from its source, confirmed by the run).**  Each
film sample draws **one strategy** (emitter sampling or BSDF sampling) with
`1/n_strategy`, applies an MIS weight and visibility, and returns that single
contribution; there is no indirect term (the only emitter is the
environment).  A `spp=1` pixel therefore contains **one path**, not a
hemisphere integral.

**Single-pixel table.**

| item | value |
|---|---|
| saved pixel value, G (same run) | 0.07436 |
| recorded primal wavefronts | 48 calls, 400 rays per call |
| best matching recorded sample | 0.06458 (index 210) |
| account 1: recorded sample x film weight (1) vs pixel | **-0.00977 (13%) -- not closed** |
| that sample's `si_wi` | az 219.3, el 19.6 deg |
| `active_s` / guiding weight | 1.0 / 5.03 |
| direct term | 0.06458 (the integrator has no indirect term) |
| direction bins | one sampled direction; its sum is the direct term by construction |
| probe 256-direction estimate at the same pixel (0.5E, G) | 0.0088-0.0123 |
| probe / pixel | 0.12-0.17 |

**Findings.**  (1) The difference between the probe and the pixel is **not a
missing light contribution**: the renderer's pixel is a single-sample,
single-strategy MIS estimate, while the probe is a 256-sample hemisphere
estimate of the same integral; a 0.12-0.17 ratio is ordinary single-sample
variance on a small bright source, not evidence about a shell direction.
(2) The exact per-pixel account did not close: the best recorded primal
sample is 13% below the saved pixel value.  The remaining gap is in the film
bookkeeping (the wavefront is padded to 400 rays per call and the film
accumulation/pass aggregation are not exposed), not in a missing physical
term.  (3) The integrator *does* expose per-sample radiance and `si_wi`, so a
complete account is feasible, but it needs the film's sample-to-pixel mapping
(including padding/active masks) rather than a value match.

**Verdict.**  Per the pre-registered rule, the render-side contribution
accounting is not yet closed, so the direction attribution ends here.  The
single-pixel table does establish the key point for the earlier comparisons:
**the 16x16 pixels used for attribution are one-sample estimates**, so their
0.12-0.17 ratios against the 256-sample probe cannot localise a shell
direction.  A converged per-pixel reference requires spp>1 rendering (or the
film's sample mapping) before any further direction work; emitter importance
sampling is not the next step.

**Caveats.**  One pixel, one run; the wavefront/film mapping is not fully
exposed by the integrator; the recorded sample's strategy (emitter vs BSDF)
is not directly labelled by the AOVs; NeRF is a paired reference; true albedo
unknown.


### 2.45 Seed sweep: is the G/B up-push a low-sampling artifact?

**Setup.**  Batches 0 and 1, original GS light, fixed grey init, the same
cameras and a fixed foreground mask (seed 0's; the rendered alpha is itself
stochastic at spp1).  Sixteen independent spp1 renders per batch via a render-
seed offset (`PAIR_SEED_OFFSET`); per pixel the linear prediction is first
averaged over 16 seeds, then the severe-underestimate tail is defined as
mean prediction < obs/2, and the original relative-L1 is back-propagated with
that fixed pixel mask (one seed's render for the loss; `PAIR_GRAD_MASK=file`).
Full gradients come from the same forward without a mask.

| batch | ch | tail per seed (range, mean) | tail of avg 1 / 4 / 16 seeds | pixels dark in all / no seeds | full grad | averaged-tail grad | tail share of full |
|---|---|---|---|---|---|---|---|
| 0 | G | 0.079-0.161 (0.112) | 0.118 / 0.079 / **0.011** | 0.0% / 55.8% | -1.04e-5 | -7.77e-7 | **7.5%** |
| 0 | B | 0.071-0.153 (0.106) | 0.105 / 0.066 / **0.016** | 0.0% / 60.0% | -1.00e-5 | -9.39e-7 | **9.4%** |
| 1 | G | 0.170-0.325 (0.246) | 0.250 / 0.155 / **0.105** | 1.5% / 32.0% | -8.86e-6 | -1.17e-6 | **13.2%** |
| 1 | B | 0.180-0.325 (0.245) | 0.250 / 0.170 / **0.095** | 1.5% / 35.0% | -1.14e-5 | -3.67e-7 | **3.2%** |

**Findings.**  (1) **The tail is mostly a single-sample artifact.**  In batch 0
no foreground pixel is dark in all 16 seeds (44% are dark in some seeds, 56%
in none); averaging 16 spp reduces the severe-underestimate fraction from
~11% to 1.1-1.6%.  Batch 1 retains a small persistent core (1.5% always dark;
the averaged tail is 10%), with 63-66% of the pixels dark in some but not all
seeds.  (2) **The up-push follows the tail.**  With the averaged-prediction
mask, the tail's signed G/B gradient is only 3-13% of the full single-sample
gradient (batch 0: 7.5%/9.4%; batch 1: 13.2%/3.2%), versus the per-seed
masked analysis of §2.40 where the tail carried 114-126% of the G/B
gradient.  The remaining ~90% of the current up-push is therefore the
transient single-sample tail, i.e. the interaction of low sampling with
relative-L1, not a persistent shading bias.

**Verdict.**  The pre-registered branch "averaging shrinks the tail and the
G/B net up-push weakens" is the one observed.  The next item should verify the
joint low-sampling x relative-L1 effect (e.g., how the relative-L1 weighting
and spp change the material drift), rather than hunt a persistent shading
bias.  Batch 1's small always-dark core (1.5%) is worth keeping as a secondary
signal, but it does not dominate.

> **Correction after §2.46.**  The 3-13% figures above are "the averaged-tail
> pixels' contribution to the *single-sample* gradient", not the gradient of
> the loss on the averaged prediction.  The direct comparison
> `grad l(mean p_s)` vs `mean_s grad l(p_s)` is in §2.46; the corrected
> statement for this section is: in both batches 16-sample averaging
> significantly reduces the severe-underestimate fraction, and the pixels
> still severely underestimated after averaging contribute little to the
> current single-sample albedo gradient; whether the *full* albedo gradient
> weakens after prediction averaging awaited the direct backward in §2.46.

**Caveats.**  16 seeds; the averaged-tail gradient uses one seed's render for
the loss with the averaged mask; the foreground mask is fixed to seed 0;
spp1; one GS light and the grey init; the full gradients are single-sample
training gradients.


### 2.46 Direct comparison: grad l(mean prediction) vs mean grad l(prediction)

**What was missing in §2.45.**  The averaged prediction there only produced a
pixel mask; the backward still happened on a single-sample loss.  The two
quantities that matter are

    g_per_seed_loss(K) = mean_{s<=K} grad_rho l(p_s, o)
    g_avg_pred(K)      = grad_rho l(mean_{s<=K} p_s, o)

`g_avg_pred` is computed directly by making the K renders differentiable and
back-propagating once through the loss on their average
(`PAIR_AVG_PRED_K`, same fixed init, same cameras, same seeds 0..K-1, lr
1e-12); `g_per_seed_loss(K)` is the mean of the existing per-seed full
gradients over the same first-K seeds.  Both are signed means of the albedo
gradient on the surface band (G/B), with the original relative-L1 and
normalisation; the mask loss does not depend on the albedo and the albedo
Laplacian regulariser (weight 1e-7 on a nearly flat field) is negligible, so
the reported values are the image-loss gradient (plus that single regulariser
term).

| batch | K | avg-pred tail G/B | g_avg_pred G/B | g_per_seed_loss G/B | ratio |
|---|---|---|---|---|---|
| 0 | 1 | 0.118 / 0.105 | -9.53e-6 / -9.00e-6 | -1.04e-5 / -1.00e-5 | 0.92 / 0.90 |
| 0 | 4 | 0.079 / 0.066 | -4.16e-6 / -1.60e-6 | -1.54e-5 / -1.48e-5 | 0.27 / 0.11 |
| 0 | 16 | 0.011 / 0.016 | **+5.83e-6 / +6.73e-6** | -1.21e-5 / -1.28e-5 | **-0.48 / -0.53** |
| 1 | 1 | 0.250 / 0.250 | -9.45e-6 / -1.23e-5 | -8.86e-6 / -1.14e-5 | 1.07 / 1.07 |
| 1 | 4 | 0.155 / 0.170 | -9.95e-6 / -1.16e-5 | -6.66e-6 / -9.00e-6 | 1.49 / 1.29 |
| 1 | 16 | 0.105 / 0.095 | **-4.15e-6 / -4.64e-6** | -7.13e-6 / -8.89e-6 | **0.58 / 0.52** |

**Findings.**  (1) **K=1 consistency:** the two computations agree to 7-10%
(0.90-1.07), the residual being run-to-run RNG state rather than a different
estimator; the sign and scale match.  (2) **Batch 0: prediction averaging
reverses the material push.**  With the loss on the 16-sample mean prediction
the G/B albedo gradient is **+5.8/+6.7e-6 (a down-push)**, while the
per-sample-loss average stays at -1.2e-5 (up-push); at K=4 it is already
0.11-0.27 of the per-seed value.  (3) **Batch 1: prediction averaging halves
the push.**  At K=16 the averaged-prediction gradient is still negative but
0.52-0.58 of the per-seed-loss value; the K=4 row (1.29-1.49) is the seed
subset fluctuation (the per-seed mean varies by ~20% between subsets).
(4) **The two estimators diverge with K**, which is exactly the signature of
low sampling interacting with relative-L1: averaging the per-sample losses
keeps the per-sample brightening pressure, while averaging the *predictions*
lets the relative-L1 curvature act on a converged value and removes (batch 0)
or halves (batch 1) it.

**Image loss vs regulariser at K=16.**  A second K=16 run with the
regulariser backward skipped (`PAIR_SKIP_REG=1`) separates the two terms
(separate runs, so run-to-run variation of ~10% applies):

| batch | total g_avg G/B | image-loss only G/B | regulariser G/B |
|---|---|---|---|
| 0 | +5.83e-6 / +6.73e-6 | +7.52e-6 / +9.37e-6 | -1.68e-6 / -2.65e-6 |
| 1 | -4.15e-6 / -4.64e-6 | -3.57e-6 / -3.94e-6 | -0.59e-6 / -0.70e-6 |

The regulariser (albedo Laplacian, weight 1e-7) pushes G/B **down** and is
counted once in both gradient computations; the image-loss-only gradient
strengthens batch 0's reversal (+7.5/+9.4e-6) and makes batch 1's residual
up-push smaller (-3.6/-3.9e-6, about half the per-seed-loss value).  The sign
conclusion is unchanged.

**Verdict.**  The direct backward confirms the branch: `g_avg_pred` weakens
markedly with K and flips sign in batch 0, while `g_per_seed_loss` stays
up-pushing at every K.  This directly supports **low sampling x relative-L1
jointly driving the material brightening**.  The decision between changing
the sampling (spp) and changing the loss (the relative-L1 weighting) is the
next choice; the table gives the evidence for both.

**Caveats.**  One run per K; K=1's 7-10% run-to-run difference sets the scale
of the seed-subset fluctuations (visible in the K=4 rows); 16 seeds maximum;
fixed foreground mask (seed 0); true init and grey albedo; one GS light; the
per-seed gradients are single-sample training gradients; only the vertical
mean on the surface band is reported (no spatial breakdown).


### 2.47 K=1 vs K=16 over 24 updates of the original schedule

**Setup.**  Both arms start from the same pre-update state (the bit-identical
true init: TSDF, 0.50 albedo, and the checkpoint's optimizer state), the same
frozen original GS light, the same cameras/pixels and the 240-step cosine
schedule; only the loss input differs: K=1 uses the first seed's single
render, K=16 the differentiable average of 16 seeds (seeds 0..15, K=1's seed
is seed 0).  Each batch takes one `opt.step()`; the regulariser is applied
once.  States are saved before any update (`pair_init_exact`), after 8
updates (step 7) and after 24 updates (step 23).  Learning rate at update 24:
2.927e-3 (both arms, from the same cosine).  Step time: K=1 ~10 s, K=16
~127 s (12.6x).

| state | albedo mean RGB | d vs 0.50 | held-out fg (GS light) | relight ballroom / cathedral / lythwood | relight mean |
|---|---|---|---|---|---|
| true init | 0.500 / 0.500 / 0.500 | 0 / 0 / 0 | 21.55 | 23.35 / 23.24 / 20.91 | 22.50 |
| K1, update 8 | 0.510 / 0.501 / 0.498 | +0.010 / +0.001 / -0.002 | 21.73 | 22.95 / 22.37 / 20.03 | 21.78 |
| K1, update 24 | 0.536 / 0.502 / 0.493 | +0.036 / +0.002 / -0.007 | 20.86 | 22.48 / 21.70 / 19.41 | 21.20 |
| K16, update 8 | 0.513 / 0.468 / 0.462 | +0.013 / -0.032 / -0.038 | 22.10 | 23.87 / 23.18 / 20.71 | 22.59 |
| K16, update 24 | 0.542 / 0.428 / 0.407 | +0.042 / -0.072 / -0.093 | 22.10 | 24.06 / 23.32 / 20.68 | 22.68 |
| **K16 - K1 at update 24** | -- | -- | **+1.24** | **+1.58 / +1.61 / +1.26** | **+1.49 +- 0.06** |
| K16 / K1 vs init at update 24 | -- | -- | +0.55 / -0.69 | +0.18 / -1.30 | +0.18 / -1.30 |

**Findings.**  (1) **Relight: the K16 arm is clearly better.**  The paired
K16-K1 difference is +1.26 to +1.61 dB per environment (mean +1.49 +- 0.06
from the per-frame standard errors), far above the evaluation fluctuation;
against the true init, K16 is +0.18 dB while K1 is -1.30 dB after only 24
updates.  (2) **Held-out: stable for K16, degrading for K1.**  K16 holds
22.10 dB (above the 21.55 init and +1.24 over K1), while K1 falls to 20.86.
(3) **Albedo:** both arms brighten R similarly (+0.036 / +0.042); at update 24
K1's G/B are still close to 0.50 (+0.002 / -0.007 -- the brightening drift
develops later), while K16 pushes G/B *down* (-0.072 / -0.093), i.e. it
reverses the up-drift direction rather than merely slowing it, consistent
with §2.46.  (4) The K16 arm reaches 22.68 dB relight, 0.82 dB short of the
pre-registered +1 dB bar (23.50) at this early stage.

**Decision.**  The pre-registered extension condition (paired relight
improvement above the evaluation fluctuation and a stable held-out) is met:
the K16 arm is continued along the original 240-step cosine schedule from
update 24 to 120 (`config_pair_gs_k16_120.yml`).  The step-120 relight will be
compared with the original GS's 19.11 dB at the same stage; the +1 dB bar
remains the absolute criterion.

* `configs/config_pair_gs_{k1,k16}_24.yml`, `configs/config_pair_gs_k16_120.yml`,
  `configs/config_k24_*.yml`, `results/k24_eval/`, `results/k24_summary.json`
  — the K=1/K=16 24-update comparison (§2.47) and the K16 continuation to
  update 120 (§2.48).
* `configs/config_swap_{u24sdf_u120alb,u120sdf_u24alb}.yml`,
  `results/k24_eval/swap_*` — the u24/u120 cross-swap relight of §2.49;
  `configs/config_pair_gs_k16_{l1rel,l1lin}_48.yml` — the linear-L1 vs
  relative-L1 24-update arms from u24 (§2.50); `configs/config_l48_*.yml`,
  `results/k24_eval/{l1rel,l1lin}_u48*` — their evaluation.
* `configs/config_pair_gs_k16_l1lin_120.yml`, `configs/config_l120_l1lin_u*.yml`,
  `results/k24_eval/l1lin_u*`, `results/l1lin_120_summary.json`,
  `experiments/analyze_l1lin_120.py` — the linear-L1 continuation to update
  120 (§2.51, including the 64-spp batched-render speedup).
* `configs/config_pair_gs_k16_eqtest.yml`, `results/eqtest/`,
  `results/impl_equiv.json`, `experiments/analyze_impl_equiv.py` — the
  K-render vs 64-spp implementation equivalence check of §2.52.
* `configs/config_nerf_ctrl_{u24,u48}.yml`, `configs/config_nerf_ctrl_*_eval.yml`,
  `results/nerf_ctrl_eval/`, `results/nerf_vs_gs/`, `results/nerf_vs_gs.json`,
  `experiments/analyze_nerf_vs_gs.py` — the NeRF control arm and the
  NeRF-vs-GS comparison of §2.53 (`PAIR_EVAL_DUMP` per-image metrics).
* `experiments/reconcile_gs_query.py`, `results/gs_query_reconcile.json` —
  the per-ray GS emitter vs reference-query reconciliation of §2.54.
* `experiments/geometry_vs_gt.py`, `results/geometry_vs_gt.json`,
  `results/vis_gt/` — the v1.1 GT head geometry comparison of §2.55 (the GT
  PLYs are the release's shape_data.zip, extracted to `D:/_tmp/shape_data_head`).
* `configs/config_mix_{nerfsdf_gsalb,gssdf_nerfalb}.yml`,
  `results/nerf_vs_gs/mix_*` — the u48 cross-swap of §2.56;
  `configs/config_{gs,nerf}_timing.yml`, `tools/timing_{gs,nerf}.log` — the
  same-batch timing of §2.57 (`PAIR_TIMING`).
* `experiments/measure_lamp_vs_env.py`, `results/lamp_vs_env.json` — the
  near-lamp HDR comparison against the released env.exr (§2.58);
  `results/gs_trace.jsonl`, `tools/timing_gs_trace.log` — the query-level
  forward/backward tracing of §2.59 (`GS_TRACE=1`).
* `experiments/build_lamp_variants.py`, `experiments/build_compact_lamp.py`,
  `experiments/analyze_lamp_variants.py`, `results/lamp_variants_center.json`,
  `results/lamp_variants_summary.json`, `results/lamp_variants/{A,B,C}_s{0,1}/`,
  `results/head_env_final_near_{B,C}.pt`, `results/lamp_C_fine_grid.npz`,
  `configs/config_lamp_var{A,B,C}.yml` — the lamp variants B/C, the
  same-domain integrals and the fixed-target forward comparison of
  §2.60-§2.61.
* `experiments/bench_query_batch.py`, `results/query_batch_bench.json`,
  `results/query_batch_bench.log` — the 192k-ray batch-size replay of §2.62.
* `experiments/fit_lamp_offset_from_images.py`,
  `results/lamp_offset_from_images.json` — the image-only lamp-offset fit of
  §2.63; `experiments/check_lamp_offset_query.py`,
  `results/lamp_offset_query_check.json`,
  `results/head_env_final_near_fit.pt`, `configs/config_lamp_varF.yml`,
  `results/lamp_variants/F_s{0,1}/` — the query-level check and the
  image-fitted lamp F.
* `experiments/analyze_query_profile.py`, `results/gs_query_profile.json`,
  `results/query_profile/`, `tools/profile_gs_k16.log`,
  `configs/config_gs_profile.yml` — the same-run query phase profile of
  §2.65 (`GS_QUERY_PROFILE=1` / `PAIR_PROFILE=1`).
* `configs/config_pair_gs_k16_fit_48.yml`, `configs/config_l48_fit_u48.yml`,
  `tools/run_fit_eval.sh`, `tools/arm_fit_48.log`,
  `results/k24_eval/fit_u48*` — the fitted-lamp u24->u48 arm and its
  evaluation of §2.64.
* `results/gs_query_profile_c512.json`, `tools/profile_gs_k16_c512.log` —
  the chunk-512 speed test of §2.65 (`GS_QUERY_CHUNK=512`).
* `configs/config_pair_gs_k16_24_c512.yml`,
  `configs/config_pair_gs_k16_l1lin_48_c512.yml`,
  `configs/config_l48_l1lin_c512.yml`, `configs/config_pair_gs_k16_init1_c128.yml`,
  `tools/arena512_seg{1,2}.log`, `tools/arena_c128_step0.log`,
  `results/arena_c128_diag/`, `results/arena_c512_diag/`,
  `tools/run_c512_eval.sh`, `results/k24_eval/a512_u48*`,
  `results/nerf_vs_gs/a512_u48_*_perimage.json`, `results/a512_vs_a.json`,
  `experiments/analyze_a512.py` — the full A/512 arm, the first-batch
  gradient check and the u48 evaluation of §2.66.
* `experiments/check_chunk_vjp.py`, `results/chunk_vjp_check.json` — the
  fixed-upstream VJP chunk check of §2.67.
* `configs/config_pair_gs_k16_light_48.yml`, `configs/config_l48_light_u48.yml`,
  `tools/arm_light_48.log`, `tools/run_light_eval.sh`,
  `results/head_env_trained.pt`, `results/k24_eval/light_u48*`,
  `experiments/analyze_light.py` — the trainable-light arm of §2.68
  (`GS_TRAIN_LIGHT=1`, per-channel log-gain on the near lamp).
* `experiments/scan_gain_background.py`, `results/gain_scan_background.json`,
  `results/head_env_gain*.pt`, `tools/run_gain_scan.sh`,
  `results/gain_scan/`, `results/gain_scan_foreground*.json`
  — the fixed-checkpoint gain scan of §2.69 (training foreground curve,
  2x2 held-out cross, object-centred background gains).
* `experiments/measure_lamp_region.py`, `results/lamp_region_measure.json`,
  `results/lamp_multiview_fit.json`, `results/head_env_fitlamp_mv.pt`,
  `results/lamp_variants/MV_s0/` — the multi-view lamp measurement, the
  7-parameter fit and the fixed-target transfer test of §2.70.

**Caveats.**  24 updates only; one training seed per step; the two arms share
the init and optimizer state; the relight noise is the per-frame standard
error of the mean; the K16 cost is 12.6x per step; the albedo is a diagnostic,
the true material is unknown.


### 2.48 K=16 at update 120: same-stage gain, drift not removed

**Setup.**  The K=16 arm was continued along the original 240-step cosine from
update 24 to 120 (96 more updates, 2m02s/step, lr at update 120 = 1.5e-3).
The step-119 checkpoint is evaluated with the same protocol as §2.47.  (On
resume the trainer restarts its render-seed counter, so the sample sequence
for updates 24-119 is not the uninterrupted one; the protocol is unchanged.)

| state | albedo mean RGB | held-out fg (GS light) | relight ballroom / cathedral / lythwood | relight mean |
|---|---|---|---|---|
| true init | 0.500 / 0.500 / 0.500 | 21.55 | 23.35 / 23.24 / 20.91 | 22.50 |
| K16, update 24 | 0.542 / 0.428 / 0.407 | 22.10 | 24.06 / 23.32 / 20.68 | 22.68 |
| **K16, update 120** | **0.610 / 0.427 / 0.372** | **21.91** | **21.74 / 21.27 / 19.23** | **20.75** |
| original GS (K=1 protocol), update 120 (2.37) | -- | 21.21 | 19.90 / 19.60 / 17.83 | 19.11 |
| **K16 - original at update 120** | -- | **+0.70** | **+1.84 / +1.67 / +1.40** | **+1.64** |
| K16 vs init at update 120 | -- | +0.36 | -1.61 / -1.97 / -1.68 | **-1.75** |

**Findings.**  (1) **Same-stage gain is real.**  At update 120 the K16 arm
beats the original K=1 protocol by +1.40 to +1.84 dB per environment (mean
+1.64) and its held-out is +0.70 dB better, so the averaged-prediction loss
does reduce the degradation at the same budget.  (2) **But the drift resumes
and the bar is missed.**  Between updates 24 and 120 the relight falls from
22.68 to 20.75 and the albedo drifts to 0.610 / 0.427 / 0.372: R +0.11 while
G/B go *below* 0.50 (-0.073 / -0.128).  The averaging changed the direction of
the material drift (G/B now darken instead of brighten), not its existence;
the relight ends 1.75 dB below the init and 2.75 dB below the pre-registered
+1 dB bar (23.50).  (3) The held-out stays close to the init (21.91 vs 21.55),
so the relight loss is a material/lighting effect, not a geometry collapse.

**Verdict.**  K=16 is a genuine but partial fix at the same stage.  It is
**not** sufficient to continue to 240 along the unchanged schedule: the
remaining drift is in the material (R up, G/B down) and the relight is still
below the init at update 120.  The next iteration should target the remaining
loss/material driver (e.g., the relative-L1 weighting or an albedo anchor),
with the K16/step-120 state as the new starting point if that is chosen.

**Caveats.**  One continuation seed sequence (seeds restart on resume);
updates 120 only; the original GS 19.11 is from §2.37's K=1 run; the relight
noise is the per-frame standard error; true albedo unknown.


### 2.49 Cross-swap of the u24 / u120 target: the material carries the drop

**Resolution and frame check.**  The u24 (step 23) and u120 (step 119)
checkpoints of the K16 run both store a 64^3 SDF and a 64^3x3 albedo (the
adaptive upsample triggers at step 127, so neither is upsampled), with
identical key sets and the same canonical frame.  No resampling is needed;
the original pairings are therefore directly comparable and were not
re-run.  Note: the eval pipeline resolves the checkpoint directory from
`experiment_name/timestamp` (it overwrites `load_dir` in `eval_setup`), so the
mixed configs must carry the mixed run as their experiment name; a first
attempt that only changed `load_dir` silently reloaded the originals and
reproduced their scores exactly, which is how the issue was caught.

**Relight (20 frames, 512^2/spp8, official env maps).**

| state | ballroom | cathedral | lythwood | mean |
|---|---|---|---|---|
| u24 (orig) | 24.06 | 23.32 | 20.68 | 22.68 |
| u120 (orig) | 21.74 | 21.27 | 19.23 | 20.75 |
| u24 SDF + u120 albedo | 22.09 | 21.70 | 19.92 | 21.24 |
| u120 SDF + u24 albedo | 23.73 | 22.84 | 20.13 | 22.23 |

**Findings.**  The u24 -> u120 drop is 1.93 dB.  Swapping in the u120 albedo
on the u24 geometry reproduces **1.44 dB (75%)** of it; swapping the u24
albedo back onto the u120 geometry recovers **1.48 dB (77%)**.  Per
environment the two swaps agree in sign and roughly in size: A
(1.97/1.62/0.76 dB of the 1.93 total), B (+1.99/+1.57/+0.90); lythwood is the
smallest both ways.  The geometry contribution is the remainder, ~0.45-0.49
dB (u24 geometry is better at fixed albedo).  The material therefore carries
most of the late degradation, and the two swaps give a consistent verdict.

**Decision.**  The pre-registered condition ("u120 albedo reproduces most of
the drop and the u24 albedo recovers most of the score") is met, so a
24-update single-factor loss experiment is run from u24: both arms keep K16,
the u24 optimizer state and the original cosine schedule; the control keeps
relative-L1, the experiment replaces the image term with linear-RGB L1;
comparison at update 48 (results in §2.50).

**Caveats.**  One seed trajectory for each state; the u24/u120 checkpoints
come from the same run; the relight noise is the per-frame standard error;
true albedo unknown.


### 2.50 Linear L1 vs relative-L1 from u24 (updates 24 -> 48)

**Setup.**  Both arms resume from the K16 u24 state (step 23, its optimizer
state) and the original 240-step cosine; K16 is kept.  Control: the original
relative-L1 image term; experiment: linear-RGB L1 (`PAIR_IMAGE_LOSS=l1`).
24 updates each; same cameras/seeds/protocol; lr at update 48 = 2.714e-3.

| state | albedo mean RGB | d vs 0.50 | held-out fg | relight ballroom / cathedral / lythwood | relight mean |
|---|---|---|---|---|---|
| u24 (start) | 0.542 / 0.428 / 0.407 | +0.042 / -0.072 / -0.093 | 22.10 | 24.06 / 23.32 / 20.68 | 22.68 |
| **u48, relative-L1 (control)** | 0.574 / 0.421 / 0.374 | +0.074 / -0.079 / -0.126 | 22.29 | 23.06 / 22.47 / 20.18 | **21.91** |
| **u48, linear L1** | 0.534 / 0.402 / 0.380 | +0.034 / -0.098 / -0.120 | 22.45 | 24.43 / 23.43 / 20.98 | **22.95** |
| u120 (same control path, later) | 0.610 / 0.427 / 0.372 | +0.110 / -0.073 / -0.128 | 21.91 | 21.74 / 21.27 / 19.23 | 20.75 |
| true init | 0.500 / 0.500 / 0.500 | 0 / 0 / 0 | 21.55 | 23.35 / 23.24 / 20.91 | 22.50 |

**Findings.**  (1) **Linear L1 preserves the relight gain.**  At update 48 the
linear-L1 arm is 22.95 dB, **+1.04 dB above the same-stage relative-L1
control** (per environment +1.37 / +0.96 / +0.80) and +0.27 above the u24
starting point, while the control has fallen to 21.91 (-0.77 from u24).  The
linear-L1 arm is also above the true init (22.50).  (2) **The R-albedo drift
is halved:** +0.034 vs the control's +0.074; G/B are still below 0.50 in both
(-0.098/-0.120 vs -0.079/-0.126), so the drift is not eliminated, only the
R-brightening component is strongly reduced.  (3) **Held-out is stable:**
22.45 (linear) / 22.29 (control), both above u24's 22.10.  (4) The control's
u24->u48 decline (-0.77 dB) is consistent with its later u120 value
(20.75); the linear-L1 arm at u48 has not yet shown that decline.

**Verdict.**  The pre-registered single-factor test is positive: replacing
relative-L1 with linear RGB L1 at the same sampling and schedule keeps the
u24 relight score at update 48 (+1.04 dB over the control, above the init),
with a stable held-out and a markedly smaller R-brightening drift.  This
supports relative-L1's prediction weighting as a driver of the late
degradation.  A continuation of the linear-L1 arm to update 120 (same
protocol, control = §2.48's 20.75) would test whether the gain persists; it
is the natural next step but was not run in this round.

**Caveats.**  24 updates; one seed trajectory per arm; the control arm was
re-run from u24 for the same-stage comparison (the §2.48 continuation has no
step-47 checkpoint); per-environment relight noise ~0.1-0.3 dB (per-frame
standard error); true albedo unknown.


### 2.51 Linear L1 continued to update 120: ahead of the control, but falling

**Setup.**  From the linear-L1 u48 state (step 47, optimizer state) the arm was
continued to update 120, keeping K16, the original GS light, linear RGB L1 and
the 240-step cosine (lr at update 120 = 1.5e-3).  From update 48 the 16
separate 4-spp renders were replaced by one 64-spp render per camera
(`PAIR_AVG_PRED_SPP`): the same estimator (the per-pixel mean of 64 samples),
but a single wavefront.  Measured step time 50-56 s vs 125 s for the K-loop
(2.2-2.4x), GPU utilisation 12-28% instead of 2-48% bursts.  Checkpoints at
u72 (step 71), u96 (step 95), u120 (step 119); same evaluation frames/seed.

| state | albedo mean RGB | d vs 0.50 | held-out fg | relight ballroom / cathedral / lythwood | relight mean |
|---|---|---|---|---|---|
| true init | 0.500 / 0.500 / 0.500 | 0 / 0 / 0 | 21.55 | 23.35 / 23.24 / 20.91 | 22.50 |
| u48 (linear L1) | 0.534 / 0.402 / 0.380 | +0.034 / -0.098 / -0.120 | 22.45 | 24.43 / 23.43 / 20.98 | 22.95 |
| u72 | 0.492 / 0.348 / 0.327 | -0.008 / -0.152 / -0.173 | 22.78 | 24.22 / 23.07 / 20.80 | 22.70 |
| u96 | 0.475 / 0.327 / 0.303 | -0.025 / -0.173 / -0.197 | 23.11 | 23.38 / 22.37 / 20.21 | 21.99 |
| u120 | 0.468 / 0.318 / 0.292 | -0.032 / -0.182 / -0.208 | 22.99 | 23.01 / 22.07 / 19.90 | 21.66 |
| relative-L1, u120 (2.48) | 0.610 / 0.427 / 0.372 | +0.110 / -0.073 / -0.128 | 21.91 | 21.74 / 21.27 / 19.23 | 20.75 |
| **linear u120 - relative u120** | -- | -- | **+1.08** | **+1.27 / +0.80 / +0.67** | **+0.91** |
| **linear u120 - linear u48** | -- | -- | +0.54 | -1.42 / -1.36 / -1.08 | **-1.29** |

**Findings.**  (1) **u48 is the clean paired result; u120 mixes
implementations.**  At u48 both arms used the same sampling implementation,
so the +1.04 dB there is the direct paired effect of the linear L1.  After
u48 the linear arm switched to one 64-spp pass while the historical control
used 16 x (4 x 1-spp) renders (see the spp note above); the nominal sample
count is the same but the gradient equivalence is not yet verified, so the
u120 **+0.91 dB** (per environment +1.27/+0.80/+0.67, held-out +1.08) is
recorded as "**the fast-implementation linear-L1 path leads the historical
control**", not as a pure loss-function effect.  (2) **The arm declines after
u48:** 22.95 -> 22.70 -> 21.99 -> 21.66, a monotone -1.29 dB from u48 to
u120, well above the evaluation noise; even the same-implementation segment
u72 -> u120 falls 22.70 -> 21.66.  (3) **From the u48 fork point all three
albedo channels darken:** R -0.066, G -0.084, B -0.088 (u48 0.534/0.402/0.380
-> u120 0.468/0.318/0.292), the opposite sign to the relative-L1 arm's
R-brightening.  Over the same interval the held-out under the training light
*rises* (22.45 -> 22.99) while the official-env-map relight falls 1.29 dB:
on this Head scene, held-out PSNR alone would select u120 and miss u48, which
is 1.29 dB better across lighting.  (4) The pre-registered bar (23.50,
init +1 dB) is missed by 1.84 dB at u120.

**Verdict.**  Per the pre-registered rule ("only ahead of the historical
control while itself flat or falling -> stop at u120"), the linear-L1 arm
**stops at update 120**, and **u48 is retained as the best evaluated
checkpoint of this training path**: 22.95 dB mean relight, +0.45 over the
true init and 0.55 below the acceptance bar.  The u120 fast-implementation
path is ahead of the historical control (+0.91), but it is 1.29 dB below its
own u48 value and 1.84 dB below the bar, with all three albedo channels
drifting down.  The loss-function attribution is limited to the u48 paired
result until the implementation equivalence is checked (§2.52).

**spp note (what "4 spp" and "spp1" mean here).**  The pipeline config's
`spp: 1` overrides the mi config's 128; with `primal_spp_mult = 4` each
`render_aggregate` call uses `spp = 1 x 4 = 4` and `spp_per_batch = 1`, i.e.
four one-spp passes averaged.  The K=16 mode performs 16 such calls (64
one-spp passes = 64 samples).  The fast mode performs one call with 64 spp
(one wavefront, 64 samples).  The earlier §2.35 "spp1" is the config value
(mi_config.spp = 1), while the actual forward there was also 4 samples per
render.  The u48 -> u72 transition therefore mixes more updates with this
implementation change.

**Caveats.**  Updates 48-120 mix the K-render estimator (u48) with the
64-spp batched estimator (u72+): same 64-sample mean in expectation,
different sample layout and unverified gradient equivalence (§2.52).  One
seed trajectory; the held-out is under the training light and does not
detect the material drift; true albedo unknown.


### 2.52 Implementation equivalence check at the u48 checkpoint

**What was tested.**  The fast 64-spp mode used after u48 is *not* the same
statistical object as the K-render mode.  At the fixed u48 checkpoint, on the
same two camera batches (the u48 continuation's steps 48/49: 102/172/167/95/
114/135 and 118/30/64/58/16/90), with linear L1, the regulariser skipped and
three seed offsets per implementation, the two modes were compared on the
linear-RGB prediction, the linear L1 loss and the signed G/B albedo gradient:

| batch | mode | pred mean | pred seed std | linear L1 | grad G | grad B |
|---|---|---|---|---|---|---|
| 48 | K-loop 16x(4x1spp) | 0.0697 | 0.0046 | 0.0395 | 3.55e-7 | 2.45e-7 |
| 48 | one 64-spp pass | 0.0676 | 0.048 | 0.0492 | 7.96e-7 | 4.24e-7 |
| 49 | K-loop | 0.1442 | 0.0074 | 0.0791 | 3.46e-7 | 2.20e-7 |
| 49 | one 64-spp pass | 0.1149 | 0.040 | 0.0544 | 4.91e-7 | 2.85e-7 |

**Findings.**  (1) **The fast mode behaves like ~one effective sample.**  Its
seed-to-seed prediction std is 0.040-0.048, i.e. the single-sample level,
against 0.0046-0.0074 for the K-loop (whose 64 one-spp passes average as
expected).  The 64 spp of one `mi.render` are therefore effectively
correlated/under-diversified in this scene, not 64 independent samples.
(2) The per-pixel predictions of the two modes differ by ~0.05 (about the
single-sample noise) while their means agree within 3% on batch 48 and differ
by 20% on batch 49; the linear L1 differs by 0.4 pooled std on batch 48 but
4.5 pooled std on batch 49.  (3) The image-loss gradients differ by 3-7
pooled seed-std (fast mode 1.4-2.2x larger), so the two modes are **not
gradient-equivalent**.

**Verdict.**  The 2.2-2.4x speedup is real but the implementation is not
equivalent to the K-render mode: it under-samples the per-pixel prediction
and changes the gradient by several seed-stds.  Consequences: (i) the §2.51
u120 +0.91 dB attribution must stay as "fast-implementation linear-L1 path
vs the historical control" (as recorded); (ii) the fast mode should not be
used for future comparable experiments until the spp handling is fixed (e.g.
keep `spp_per_batch` at the per-pass 1 and loop, or verify with a
Mitsuba-level sample count).  The u48-retention and stop-at-u120 decisions
are unaffected (they rest on u48's paired result and on the evaluated u72 ->
u120 decline).  This training branch is archived at u48.

**Caveats.**  Three seed offsets per mode; steps 48/49 of the u48 run; fixed
foreground mask (A seed 0); the check is at one checkpoint, but the effective
sample count is a property of the render path; the per-pixel prediction
comparison mixes the sampling difference with the finite-sample noise.

### 2.53 NeRF control vs GS at u24 / u48 (same protocol)

**Setup.**  The NeRF arm starts from the same pre-update state as the GS arm
(TSDF, 0.50 albedo, checkpoint optimizer state), with the frozen v3 NeRF
emitter as the light.  It follows exactly the GS path: the original K16 loop
16 x (4 x 1 spp), relative-L1 for updates 0-24, linear RGB L1 for updates
24-48, the same camera order, foreground-mask policy, seed plan
(PAIR_SEED_OFFSET=0) and 240-step cosine.  u48 is the pre-registered
comparison point.  Same eval frames, seed and three official env maps; the
per-frame table uses the `PAIR_EVAL_DUMP` per-image metrics (60 frames = 20 x
3 environments).

| arm | state | ballroom | cathedral | lythwood | mean | gain vs 22.50 | gap to 23.50 | held-out (own light) | train time |
|---|---|---|---|---|---|---|---|---|---|
| NeRF | u24 | 26.81 | 25.08 | 22.85 | **24.91** | +2.41 | **+1.41** | 31.32 | 37 min |
| NeRF | u48 | 26.63 | 25.11 | 22.52 | **24.75** | +2.25 | **+1.25** | 31.20 | 38 min (75 total) |
| GS | u24 | 24.06 | 23.32 | 20.68 | 22.68 | +0.18 | -0.82 | 22.10 | 51 min |
| GS | u48 | 24.43 | 23.43 | 20.98 | **22.95** | +0.45 | **-0.55** | 22.45 | 49 min (100 total) |

**Per-frame pairing (GS - NeRF, 60 frames).**  u24: **-2.23 +- 0.82 dB**, GS
better on 0/60 frames.  u48: **-1.81 +- 0.72 dB**, GS better on 0/60 frames.
The per-environment gaps at u48 are -2.20 / -1.68 / -1.54 dB.

**Findings.**  (1) **The NeRF arm meets the pre-registered bar** at both
checkpoints (+1.41 at u24, +1.25 at u48 over the init-relative 23.50
threshold), while the GS arm misses it at both (+0.18 / +0.45, i.e. -0.82 /
-0.55 short).  (2) **The gap is systematic and per-frame consistent:** GS is
1.8-2.2 dB below NeRF on every one of the 60 frames, and the gap narrows only
slightly from u24 to u48 (-2.23 -> -1.81) as the GS arm improves (+0.27) while
the NeRF arm drifts down slightly (-0.16).  (3) The two arms share the init,
the updates, the schedule, the loss switch and the seed plan; the only
difference is the light.  Under this protocol the reconstruction is therefore
**sufficient when the light is the NeRF emitter**, and the GS light is the
bottleneck.  (4) Held-out under each arm's own light is not comparable across
lights (NeRF 31.2 vs GS 22.1-22.45); it is reported as the auxiliary metric
only.  (5) Cost: the NeRF path took 75 min for the two 24-update stages, the
GS path 100 min (~1.3x).  The 5.3x figure in §2.54 compares the GS emitter
with the Python reference query, not the two training arms; the same-batch
timing of the two arms (emitter forward/backward, ray counts, whole-step time)
is in §2.57: +35 s/step for GS (forward +21 s, backward +14 s over ~187k GS
rays/step), i.e. the 25 min gap over 48 updates.

**Verdict.**  This is the pre-registered "NeRF meets the bar while GS stays
below it" branch.  The next round should **prioritise the GS light
replacement gap** (the environment representation/calibration identified in
§2.40-2.52), not the shared reconstruction protocol: the same protocol
reaches 24.75 dB with the NeRF light and only 22.95 dB with the GS light.
The GS arm's u48 state remains its best checkpoint (22.95), and the branch is
archived there.

**Caveats.**  One training seed per arm; the NeRF arm's relight is evaluated
with the official env maps (light-independent), so the comparison is
protocol-matched; the held-out is under each arm's training light; the
per-frame metric dump is the eval run's per-image PSNR; training times are
wall-clock for the two 24-update stages on this machine.

### 2.54 GS query reconciliation: the 1.3x was an aggregation effect

**Per-ray check.**  The "Mitsuba GS emitter" is a Dr.Jit CustomOp that wraps
`gs_env.query` itself (`gs_env_op.py`), so this comparison is the emitter's
transform/index path against the direct reference, not two independent
implementations.  At three fixed surface points (cam 172 (8,9), cam 102
(4,14), cam 167 (4,13)) and a fixed 256-direction hemisphere per point, the
emitter's `eval` and the Python reference query (shell + lamp) were compared
ray by ray.  The correct frame is the one
already used in §2.43: origin `perm(inv(p)*2-1)*s`, direction
`perm(inv(d))`, support icosphere, max depth 16.

| point | lamp-dominated | mean ratio (op/query) | median per-ray ratio | correlation | rel. L2 |
|---|---|---|---|---|---|
| 172 (8,9) | 100% | 1.173 | 0.999 | 0.984 | 0.210 |
| 102 (4,14) | 100% | 1.023 | 0.998 | 0.9985 | 0.053 |
| 167 (4,13) | 0% | 0.991 | 0.998 | 0.988 | 0.119 |

**Findings.**  (1) **Per ray the two sides agree**: the median ratio is
0.998-0.999 and the correlation 0.98-0.9986.  The §2.43 aggregate ratios
(1.30 / 1.38) came from averaging over 256 directions at one point, where a
few of the brightest near-lamp rays dominate the mean; the 172 point's mean
ratio 1.173 with rel. L2 0.21 is that tail, not a frame error.  (2) **The
frame variants are ruled out**: dropping the inverse transform on the origin
or direction, the `perm` step, or flipping `si.wi` degrades the correlation
to 0.29 / -0.04 / -0.04 / -0.20 (and the ratio to 0.6-16).  sigma3 support and
max depth 64 change nothing (rel. L2 0.18 vs 0.21 at 172; identical at the
other points).  (3) **Timing:** one batched emitter eval costs 0.23 ms/ray
against 1.22 ms/ray for the Python query (5.3x slower).  The training logs
show 18.4M and 20.5M GS rays per u24->u120 run, so the GS arm's extra training
time is the ray volume through the op, not a query defect.

**Verdict.**  The GS query definitions are consistent at the per-ray level;
there is no frame bug to fix.  The qualification is that **the lamp-dominated
point still has a mean ratio of 1.173 and a relative L2 of 0.210**: a few
bright directions can significantly influence the lighting integral, so those
directions deserve a separate check when the lamp is revisited.  With that
caveat, the remaining GS-vs-NeRF gap is in the light fitting/representation,
not in how Mitsuba reads the GS radiance.

**Caveats.**  Three points, 256 directions each; the 172 surface point is
lamp-dominated; the op timing is a batched eval, the Python timing includes
two queries (shell + lamp); GPU/CPU mix as in the diagnostics.

### 2.55 Geometry vs the authors' v1.1 GT head mesh

**Data and frame.**  `shape_data.zip` (v1.1 release) provides
`head/{gt,ours,baseline}.ply`.  Their bbox matches the pipeline's 0..1 SDF
grid; our marching-cubes vertices map into that frame by **(x, y, z) ->
(z, y, x)** (validated: vendor `ours` -> GT Chamfer 0.0060; our frame's
nearest fallback 0.099 with the identity).  Same Chamfer definition as the
paired work (bidirectional nearest-vertex mean and p95).

| state | n points | Chamfer -> GT (mean) | a->b p95 | -> vendor ours | dist to GT mean / p95 |
|---|---|---|---|---|---|
| common init | 6752 | 0.00995 | 0.0135 | 0.00678 | 0.00797 / 0.0135 |
| NeRF u48 | 7798 | 0.01147 | 0.0187 | 0.00856 | 0.00981 / 0.0187 |
| GS u48 | 8252 | 0.01181 | 0.0214 | 0.00954 | 0.01075 / 0.0214 |
| vendor ours -> GT | 437k | 0.00599 | -- | -- | -- |
| vendor baseline -> GT | 442k | 0.00673 | -- | -- | -- |

Per-vertex distance-colored PLYs for the three states are in
`results/vis_gt/`.

**Findings.**  (1) **The global mean is close, but not identical**: Chamfer
to GT 0.01147 (NeRF) vs 0.01181 (GS), a difference of 0.00034 (about 3% of the
mean), while the one-way p95 differs by about 14% (0.0187 vs 0.0214) and the
relight by 1.81 dB.  **Point density matters**: the GT/reference meshes have
~440k vertices against our ~8k (64^3 marching cubes), so nearest-vertex
distances are biased by the sampling; these numbers alone cannot say how much
of the difference is the 64^3 discretisation.  (2) Both trained states
are slightly *farther* from the GT than the common init (0.00995 -> 0.01147 /
0.01181), mostly in the p95 tail (0.0135 -> 0.0187 / 0.0214); the vendor's
dense reconstruction is at 0.0060, so the 64^3 discretisation limits all
three of our states.  (3) The 1.81 dB relight gap between the arms is
therefore **not a geometry difference**; it is carried by the material/light,
consistent with the cross-swap (§2.49) and the albedo drift (§2.50-§2.51).

**Verdict.**  Under this Chamfer definition the two arms' global shape
difference is small (0.0003) but the tails differ (p95 ~14%), so the data
support "the global mean is close", not "geometry is identical".  The GT
comparison cannot by itself separate the arms' local normal/shadowing
differences from the 64^3 discretisation; what it does establish is that the
1.81 dB relight gap is not accompanied by a comparable global shape gap.
Combined with §2.54 and the u48 cross-swap (§2.56), the gap decomposes into a
material part and a geometry part rather than a query defect.

**Caveats.**  Chamfer is vertex-to-vertex between a 64^3 marching-cubes mesh
and the 46k-vertex GT; the frame mapping is a (z,y,x) swap validated against
the vendor reconstruction; the vendor GT is the released shape, not measured
ground truth; one checkpoint per arm.

### 2.56 u48 cross-swap: the GS-vs-NeRF gap is mixed, material-dominant

**Setup.**  The two §2.53 u48 checkpoints (NeRF control step 47 and GS
linear-L1 step 47) both store a 64^3 SDF and a 64^3x3 albedo with identical
keys and frame, so no resampling is needed.  Two mixed checkpoints were built
and verified with `torch.equal` (SDF from one arm, albedo from the other);
the relight eval uses the same frames, seed and three official env maps, and
resolves the mixed checkpoint via its experiment name (the §2.49 pitfall).

| SDF | albedo | ballroom | cathedral | lythwood | mean |
|---|---|---|---|---|---|
| NeRF | NeRF | 26.63 | 25.11 | 22.52 | **24.75** |
| NeRF | GS | 24.80 | 23.76 | 21.59 | **23.38** |
| GS | NeRF | 25.81 | 24.47 | 21.69 | **23.99** |
| GS | GS | 24.43 | 23.43 | 20.98 | **22.95** |

**Findings.**  The total gap is 1.80 dB.  Swapping in the GS albedo on the
NeRF SDF reproduces **1.37 dB (76%)**; putting the NeRF albedo on the GS SDF
recovers **1.04 dB (58%)**, leaving 0.76 dB that follows the SDF.  Equivalently
the albedo effect at fixed SDF is 1.04-1.37 dB and the geometry effect at
fixed albedo is 0.43-0.76 dB.  Per environment the directions agree (ballroom
and cathedral carry the largest albedo effect; lythwood the smallest).  This
differs from the same-path u24 -> u120 swap (§2.49, 75-77% albedo): here the
gap between the *lights* has a non-negligible geometry component.

**Verdict.**  The 1.81 dB GS-vs-NeRF gap is **material-dominant but not
material-only**: the majority follows the learned albedo, and roughly
0.4-0.8 dB follows the SDF.  Per the pre-registered rule, the next quality
change should target **which part of the GS incident light biases the
material** (the near lamp's angular size and integral brightness against an
independent HDR reference), with the NeRF light as the control and the three
official env maps kept for evaluation; if the residual follows the SDF, the
GT error maps (§2.55) can localise the local normals/shadow boundaries.

**Caveats.**  64^3 checkpoints; relight eval noise ~0.1-0.3 dB (per-frame
standard error); one seed per arm; the mixed checkpoint keeps the base arm's
unused emitter state (the relight overrides the emitter).


### 2.57 Same-batch timing of the two arms at u48

**Setup.**  Both arms load their u48 checkpoint with lr = 1e-12 (state fixed)
and run the same three steps (48-50, hence the same camera batches), K16,
linear L1.  `PAIR_TIMING=1` wraps each per-camera render and the backward in
Python timers; the GS op ray count comes from the `[gsop]` totals.

| arm | step total (s) | render / forward (s) | backward (s) | GS rays / step | emitter |
|---|---|---|---|---|---|
| GS | **139.2** (137.3 / 140.4 / 140.0) | 94.6 | 42.7 | ~187k | GS op |
| NeRF | **104.2** (101.8 / 101.4 / 109.4) | 73.2 | 29.0 | 0 | vMF |

**Findings.**  (1) The GS arm costs **+35.0 s/step (1.34x)**: +21.4 s in the
render/forward and +13.7 s in the backward.  Over 48 updates this is ~28 min,
consistent with the observed ~25 min gap between the two u48 paths.  (2) The
GS extra time is spread over ~187k GS rays/step (the batched op totals), i.e.
~188 us/ray forward+backward, in line with the §2.26 range; it is the ray
volume through the emitter, not a query-definition or Python-loop artefact.
(3) The NeRF arm's vMF emitter appears only as the forward/backward baseline
(no GS rays); its internal breakdown is not exposed.

**Verdict.**  The speed gap is explained at the step level by the GS emitter's
forward and backward cost over the training ray volume.  Speeding up the GS
path therefore means reducing rays (sampling/limits) or the per-ray kernel,
not fixing the query definitions (which §2.54 shows are consistent).

**Caveats.**  Python-level timers around the render calls and the backward;
one run per arm; lr=1e-12 (no optimizer movement, so the step cost is
render+backward); the vMF emitter's internal forward/backward split is not
available.

### 2.58 The near lamp against the released HDR light (env.exr)

**Reference.**  The Head release ships `env.exr` (1024x512, Z-up
equirectangular) and its 90/180/270 rotations - the original HDR light at the
object centre.  The three relight evaluation maps are *other* lighting and are
not this reference.  We sample `env.exr` and the candidates on a 384x192
direction grid at the scene centre: the GS full / shell-only / near-lamp-only
through `gs_env.query` (the same function the training emitter wraps, §2.54),
and the frozen NeRF emitter through the Mitsuba vMF emitter at the centre.
The lamp region is the top 1% of the reference's peak radiance (19
directions; the peak is ~1069 against a ~0.1 surround).

| source | lamp centre az / el | r90 / solid angle | integrated linear RGB | mean radiance | outside vs env (ratio / rel L2) |
|---|---|---|---|---|---|
| env.exr | 175.2 / 45.3 | **2.11 deg / 4.28e-3 sr** | 2.172 / 2.224 / 1.089 | 508 / 520 / 255 | -- |
| GS near lamp | **175.9 / 41.2** | **21.89 deg / 0.453 sr** | 2.361 / 2.350 / 1.174 | 5.2 / 5.2 / 2.6 | 1.89 / 6.96 |
| GS shell | 147.4 / 70.4 | 0.92 deg / 8.2e-4 sr | 0.375 / 0.407 / 0.182 | 460 / 500 / 223 | 1.40 / 32.6 |
| GS full | 173.7 / 47.6 | 26.3 deg / 0.649 sr | 1.435 / 1.463 / 0.710 | 2.2 / 2.3 / 1.1 | 3.30 / 33.3 |
| frozen NeRF | -- (smooth) | no compact region | ~1e-4 in the env lamp core | -- | 0.24 / 0.94 |

**Findings.**  (1) **The near lamp's direction is right, its total radiation
is close, its angular size is not.**  The GS lamp centre is within ~1 deg in
azimuth and ~4 deg in elevation; its integrated flux is only ~7% above the
reference (2.36/2.35/1.17 vs 2.17/2.22/1.09); but its 90%-flux radius is
**21.9 deg against 2.11 deg** (solid angle 106x larger), so its mean radiance
is ~100x too low (5.2 vs 508).  In the reference's 2.1-deg core the GS light
contributes essentially nothing (one grid cell, ~5e-4): the core is missing
and the same flux is smeared over a ~22-deg halo.  (2) **Outside the lamp the
GS light is too bright**: the full light is 3.3x the reference (the shell
1.40x, the lamp leakage 1.89x).  The shell itself contains a compact bright
spot (0.92 deg, radiance ~460-500) at az 147 / el 70 - possibly the removed
source residue or a bright background direction.  (3) **The frozen NeRF light
is smooth**: no compact lamp region (its core contribution is ~1e-4) and 0.24x
the reference outside; a very different distribution, yet the better relight.
(4) The §2.54 op/query bright-ray residual shifts a lamp-dominated
hemispherical integral by ~17% in the mean while the median ray agrees to
0.1%; the **106x solid-angle smearing is two orders of magnitude larger**, so
the lamp's distribution, not the query path, dominates the integral error.

**Verdict.**  The near lamp's radiometry is right in *total* but wrong in
*distribution*: a broad, dim 22-deg halo instead of a compact 2-deg source,
with ~7% excess flux and a 3.3x too bright surround.  The next quality change
should target the near-lamp representation - its angular footprint
(scales/opacity at the recovered distance) and its core radiance against this
HDR reference - and then the shell's 1.4x excess and compact bright spot.

**Caveats.**  `env.exr` is the released original HDR light (the three relight
eval maps are different lighting); the query grid is 0.94 deg (coarser than
the 1024x512 reference); the compact region is 1% of each source's peak; the
near-field radiance depends on the origin (object centre); the vMF eval at the
centre may not reflect its sampled guiding state; one reference map.

### 2.59 Query-level timing and the step-difference reconciliation

**Setup.**  The GS u48 arm runs the same three steps as §2.57 with
`GS_TRACE=1`; the op (which wraps `gs_env.query`, §2.54) logs every forward
call and every backward call with its ray count and device time
(`results/gs_trace.jsonl`).

| item | per step |
|---|---|
| forward query calls | 480 |
| forward query rays | **192,000** (400 per call) |
| forward query device time | **25.0 s** (~130 us/ray) |
| backward query calls | 96 |
| backward query rays | 38,400 |
| backward query device time | **2.85 s** (~74 us/ray) |
| whole step (traced) | 124.8 s (render 85.0 s, backward 38.0 s) |

**Reconciliation.**  Untraced step times (§2.57): GS 139.2 s (render 94.6,
backward 42.7), NeRF 104.2 s (73.2, 29.0).  (1) **Forward:** the GS forward
difference is 21.4 s and the GS forward query alone is 25.0 s/step; the NeRF
arm's vMF emitter has its own forward cost inside its 73.2 s, so the single
GS query essentially accounts for the whole forward difference.  (2)
**Backward:** the GS backward difference is 13.7 s, but the query's backward
is only 2.85 s/step; the remaining ~11 s is the custom-op/Dr.Jit AD plumbing
around the query (the op's forward also runs the guidance/proposal passes,
and the backward graph is not the query alone).  (3) The traced run's whole
step is ~10% faster than the untraced one (GPU clock state), so the arm
comparison uses the untraced numbers and the trace supplies the query's
device time; the conclusion is order-of-magnitude robust.

**Verdict.**  The forward extra time is the **single GS query** (25 s/step,
130 us/ray over 192k rays); the backward extra time is **not** the query
(2.85 s) but the AD plumbing around the custom op.  Speeding up the GS path
therefore has two separate targets: the per-ray query kernel (forward) and
the op's AD path (backward).  If instead the sampling is reduced, the u48
relight quality must be re-checked, as §2.47-§2.51 showed the low-sampling
tail feeds the material drift.

**Caveats.**  Tracing synchronises per call (device-time accuracy, but the
run's overall step is ~10% faster than untraced); the ray counts include the
guidance/proposal passes; the vMF emitter's internal cost is not separately
instrumented; one traced run.

### 2.60 Near-lamp variants and the same-domain integrals

**Reference core (full EXR resolution).**  `env.exr` > 1% of its peak:
centre **az 175.07 / el 45.21**, r90 **2.236 deg**, 126 pixels, solid angle
**3.35e-3 sr**, integrated linear RGB **[2.332 / 2.349 / 1.163]** (mean
radiance ~732/738/365).  This is the reference used for the variants.

**Variants.**  A = the current final light.  B = A with the lamp group rotated
about the object centre so its radiance centroid matches the reference
(angular shift **4.08 deg**), width unchanged.  C = a compact lamp: 86
Gaussians on a Fibonacci disk filling the reference core (r90 2.62 deg), at
the recovered near radius 0.7596, with the SH radiance set to the reference
core's mean radiance (not an integral gain).  The background shell is
unchanged in B and C.  All centre numbers are through `gs_env.query` (the
function the training emitter wraps); the shading tests (§2.61) use the
actual pipeline emitter.

| source | centre az / el | r90 | core integral |
|---|---|---|---|
| env.exr (full res) | 175.07 / 45.21 | 2.24 deg | 2.332 / 2.349 / 1.163 |
| A lamp | 175.90 / 41.18 | 21.89 deg | 0.0005 / 0.0005 / 0.0002 |
| B lamp | **175.10 / 45.21** | 21.87 deg | 0.0045 / 0.0042 / 0.0021 |
| C lamp | 175.1 / 45.1 (192x96 grid) | **2.62 deg** | 2.04 / 2.055 / 1.017 |

The A->B rotation is 4.076 deg; C's radiance is the reference core mean
(732/738/365 per 0.95 mean opacity), not a gain on A's emission.

**Same-domain integrals** (384x192 grid at the centre; core = the reference's
19 cells; full = lamp + shell checked in every domain to <=1e-16):

| source | core | periphery | whole sphere |
|---|---|---|---|
| env.exr | 2.172 / 2.224 / 1.089 | 1.416 / 1.109 / 0.416 | 3.589 / 3.333 / 1.506 |
| A full | 0.0005 / 0.0005 / 0.0002 | 3.866 / 3.621 / 1.676 | 3.866 / 3.621 / 1.676 |
| A lamp | 0.0005 / 0.0005 / 0.0002 | 2.373 / 2.362 / 1.180 | 2.373 / 2.362 / 1.180 |
| A shell | 0 | 1.493 / 1.259 / 0.495 | 1.493 / 1.259 / 0.495 |
| B lamp | 0.0045 / 0.0042 / 0.0021 | 2.370 / 2.360 / 1.179 | 2.375 / 2.364 / 1.181 |
| C lamp (fine grid) | **2.04 / 2.055 / 1.017** (87% of ref) | -- | -- |

(The C row is the 0.15-deg local grid from `build_compact_lamp.py`; the C
entries in `lamp_variants_center.json` come from a discarded earlier build
whose centre spread was 21 deg and must not be used.  The A/B rows are the
384x192 centre grid; C's own r90 on that grid is 2.62 deg.)

**Findings.**  (1) **The whole-sphere total is close (+7.7 / +8.6 / +11.3%
R/G/B) but the
core/periphery split is wrong**: A's lamp puts 0 in the reference core and
2.37 in the periphery, against the reference's 2.17 core and 1.42 periphery;
the earlier "total radiation is close" statement holds only for the
whole-sphere integral, not for the domain that matters.  (2) B moves the
centroid onto the reference (4.08 deg shift) but keeps the 21.9-deg width, so
its core integral is still 0.2% of the reference.  (3) C fills the core and
its fine-grid integral is 87% of the reference (the residual is the disk's
edge coverage); its r90 is 2.62 deg against 2.24.  (4) The 106x solid-angle
ratio and the 17% query-integral residual are different measures: the
former is the distribution error (A's core is empty), the latter is a
per-ray path difference at lamp-heavy points; neither directly says how much
the shading changes, which is why §2.61 runs the forward shading.

### 2.61 Fixed-target forward shading: A vs B vs C

**Setup.**  The u48 GS checkpoint (fixed material/geometry) is rendered at
the two earlier batches (step 0/1 camera sets, via `override_start_step=0`
with the u48 state loaded), two seed offsets, through the actual pipeline
emitter for each variant.  Reported: foreground linear MAE, mean pred/obs,
and the G/B severe-underestimate fraction; seed spread = |seed0 - seed1| of
the MAE.

| batch | variant | linear MAE | seed spread | pred/obs R/G/B | tail G/B |
|---|---|---|---|---|---|
| 0 (102,172,167,95,114,135) | A | 0.0572 | 0.0061 | 1.467 / 1.815 / 2.262 | 0.168 / 0.157 |
| | **B** | **0.0407** | 0.0041 | **1.134 / 1.300 / 1.560** | 0.196 / 0.186 |
| | C | 0.2330 | 0.0250 | 6.279 / 5.129 / 6.156 | 0.068 / 0.055 |
| 1 (118,30,64,58,16,90) | A | 0.1303 | 0.0269 | 1.746 / 2.109 / 2.359 | 0.234 / 0.246 |
| | **B** | **0.0869** | 0.0261 | **1.325 / 1.546 / 1.693** | 0.244 / 0.259 |
| | C | 0.0733 | 0.0045 | 1.498 / 1.800 / 2.020 | 0.029 / 0.041 |

The expected lamp-core hit count is ~98 of 192k shading rays per step (core
solid angle 3.2e-3 sr / 2pi), so a few paths cannot drive the A/B
differences; the A->B change is 4.0x / 3.1x the cross-seed spread in batch 0
and 1.7x / 1.7x in batch 1, and B is lower than A in **every one of the four
seed/batch cells** (per-seed MAE: batch 0 0.0602->0.0387 and 0.0541->0.0428;
batch 1 0.1168->0.0739 and 0.1437->0.0999).

**Findings.**  (1) **Aligning the lamp centre (B) is a repeatable,
single-variable improvement**: foreground linear MAE -29% (batch 0) and -33%
(batch 1), the G/B pred/obs ratio drops from 1.8-2.4x to 1.3-1.7x, and the
sign/magnitude reproduce across seeds and both batches.  The ~4.1-deg centre
offset of the current lamp is a real light error.  (2) **Narrowing the lamp
(C) is not repeatable**: batch 0 over-brightens 5-6x (MAE 4x B) while batch 1
is slightly better than B; the compact near-field lamp subtends a larger
solid angle at surfaces close to it, so the centre-calibrated radiance does
not transfer to the target.  (3) Therefore the pre-registered gate ("C
improves repeatably over B before any short training") is **not met**; no
short training is started.  (4) The vMF "NeRF" measurement of §2.58 uses the
emitter's `eval`, which is the radiance the integrator consumes in training:
`NeRFEmitter.eval` -> `eval_nerf_ray` -> the NeRF radiance op
(`emitters/nerf.py:56-72`); its guiding/sampling density is a separate
luminance-built hierarchical warp (`emitters/envmap.py:139-152`,
`m_warp`) used only by `sample_ray`/pdf, not the radiance - the smooth NeRF
distribution is the radiance, not a sampling artifact.

**Verdict.**  The next quality change should first **align the near lamp's
centre** (B: one repeatable improvement, -30% forward error, G/B over-brightness
from 1.8-2.4x to 1.3-1.7x).  The angular width must be revisited with a
near-field-aware calibration (surface-distance-dependent solid angle), not
with the centre integral; C as constructed shows that narrowing alone can
over-brighten nearby surfaces.  Any improvement obtained with `env.exr` is a
**GT-light-assisted diagnostic**; a final GS-vs-NeRF claim needs equal input
information for both arms.

**Caveats.**  Two seeds, two batches, one target checkpoint; the C variant is
a synthetic disk of Gaussians (a representation probe, not a fit); the
diagnostics use the u48 GS target; `env.exr` is the released original light;
the core-hit count is an estimate (the render does not expose per-ray lamp
hits), so a few high-weight paths cannot be excluded as the cause of the
batch-1/batch-0 split.  If C is reopened, log the actual per-batch lamp hit
counts and the brightest-path contribution share before any training.

### 2.62 Batch-size replay of the same 192,000 rays

**Setup.**  The §2.59 training-ray set (`results/real_rays_diag.pt`, tiled
to 192,000 rays) is replayed through `gs_env.query` with the same
configuration (max_depth 16, icosphere support, float64) at batch sizes
400/800/1600/3200/6400, i.e. 480 down to 30 calls per step.  The query's
inner chunk is **fixed at 256** in every arm, so only the per-call batch
changes; outputs are compared against the 400-ray arm.  Timing is wall time
from the first launch to the final synchronisation (outputs are copied to
CPU per call, which forces a sync), under `torch.no_grad`.

| per-call batch | calls | total | us/ray | max abs diff |
|---|---|---|---|---|
| 400 | 480 | 68.08 s | 354.6 | 0 |
| 800 | 240 | 67.68 s | 352.5 | 0 |
| 1600 | 120 | 66.46 s | 346.1 | 0 |
| 3200 | 60 | 66.07 s | 344.1 | 0 |
| 6400 | 30 | **65.57 s** | **341.5** | 0 |

**Findings.**  (1) **Merging the 400-ray calls into 6400-ray calls recovers
only 3.7%** (68.08 -> 65.57 s; ~5.6 ms per saved call), and the outputs are
bit-identical.  The per-call batching overhead is therefore not the source
of the GS forward cost.  (2) The inner chunk matters roughly as much: the
first attempt at the training chunk (1024) measured 63.6 s for the same
192,000 rays at 400/call, 6.6% better than 68.1 s at chunk 256.  (3) Both
are small against the total.  This bench's wall time is **not** comparable
to the 25 s of traced device time in §2.59: that trace used the training
chunk (1024), ran inside training, and recorded CUDA-event device time,
while this replay uses chunk 256, `no_grad`, and forces a sync per call.
The two must not be subtracted to attribute a CPU share (an earlier draft
of this section did so, incorrectly).  The per-phase split - sort, the
16-step gather/composite loop, allocation, sync - still has to be measured
in one real training forward (§2.63).  What this section does establish is
only that call-level batching is a low-value lever (3.7%), so the first
optimisation target must be chosen from the same-run phase profile.

**Verified.**  All five arms produce bit-identical radiance (max abs diff 0
against the 400-ray reference).

**Caveats.**  (a) The first attempted run kept the autograd graph alive and
used the default chunk 1024: at batch 800 the float64 `(m, N)` intermediates
(N = 17,700 Gaussians) reached 15.9 of 16 GB and the process stalled with
the driver spilling to shared memory; the reported run uses `no_grad` and
chunk 256.  (b) The reported time is wall time with a forced sync per call and a
different inner chunk from §2.59; it is comparable across arms but not to
the traced device time, and no CPU/GPU attribution follows from it.  (c) The rays are replicated from the real
training set; the query only (no shading/integrator); one run per
configuration.

### 2.63 The lamp-centre offset recovered from the training images

**Setup.**  The near lamp's position was originally fit from the training
images (`head_phase2b_lamp.train_fit`: 46 inlier views, 1.3 px median
reprojection).  Here the same image evidence is used to test the **HDR
a->B rotation** independently of `env.exr`: for every training camera that
sees the chandelier (bright pixels lum > 5, mask > 128 excluded: **56
cameras**), the observed bright-pixel centroid is compared with the
emission-weighted image centroid of the 86 lamp Gaussians (weight = SH DC
radiance x opacity; GL positions scaled back to world by 1/0.3333).  The only
free parameter is a rigid rotation of the lamp group about the object centre,
on a 2D tangent grid (+-6 deg, 0.5 deg, axes at u_true); width, radiance and
the background shell stay fixed.  The grid is fitted on **half the cameras**
(even index) and evaluated on the held-out half.

| rotation | tangent (t1, t2) | magnitude | median px, fit half | median px, held-out half |
|---|---|---|---|---|
| A (none) | 0 / 0 | 0 | 16.93 | 16.18 |
| **image fit** | **-1.0 / +4.5 deg** | **4.61 deg** | **3.25** | **2.60** |
| HDR a->B | -0.55 / +4.08 deg | 4.13 deg | 3.17 | 3.02 |

The fitted and HDR rotations have direction cosine **1.000** (0.3 deg apart
in magnitude).  B moves the projected source by a median **-13.2 px** per
camera, and the fitted rotation does the same; the held-out cameras, which
never entered the fit, improve identically (16.18 -> 2.60 px).

**Query-level check.**  Repeating the measurement with `gs_env.query` along
the rays of the observed bright pixels (28 held-out cameras; predicted
centroid = luminance-weighted mean pixel of the queried radiance) gives
median **A 40.2 px, B 24.5 px, image-fitted 23.3 px**.  The absolute residual
is much larger than the analytic one because the lamp is a sparse set of 86
small Gaussians, so the queried radiance inside the observed bright region is
a few dots, not a smooth blob; the *relative* improvement is the same, and the
analytic projection is the better position estimator.

**Forward shading with the image-fitted lamp (F).**  The same fixed-target
test as §2.61, two seeds, through the pipeline emitter:

| batch | variant | linear MAE | seed spread | pred/obs R/G/B | tail G/B |
|---|---|---|---|---|---|
| 0 | A | 0.0572 | 0.0061 | 1.467 / 1.815 / 2.262 | 0.168 / 0.157 |
| | B | 0.0407 | 0.0041 | 1.134 / 1.300 / 1.560 | 0.196 / 0.186 |
| | **F** | **0.0407** | **0.0017** | 1.145 / 1.317 / 1.584 | 0.190 / 0.182 |
| 1 | A | 0.1303 | 0.0269 | 1.746 / 2.109 / 2.359 | 0.234 / 0.246 |
| | B | 0.0869 | 0.0261 | 1.325 / 1.546 / 1.693 | 0.244 / 0.259 |
| | **F** | **0.0949** | 0.0464 | 1.389 / 1.660 / 1.851 | 0.251 / 0.283 |

**Findings.**  (1) **The 4.1-deg HDR correction is independently recoverable
from the training images**: the image fit returns 4.61 deg in the same
direction and validates on the held-out cameras (16.2 -> 2.6 px).  It is not
a GT-light artifact.  (2) The correction is supported as a *rigid rotation of
the lamp group*, i.e. by the emission-weighted position of the source; a
redistribution of emission inside the group could fit the images equally
well and was not tested.  (3) The image-fitted lamp reproduces B's forward
improvement (batch 0 identical MAE; batch 1 slightly weaker, 0.0949 vs
0.0869, with a larger seed spread), and the G/B severe-underestimate fraction
rises slightly in both batches (as with B), so the conclusion stays at the
level of "better average foreground shading error at fixed u48 material".
(4) The data-derived correction F is used for the short training of §2.64, so
the arm does not depend on `env.exr`.

**Caveats.**  The fit uses an analytic emission-weighted projection, not the
full renderer (see the query check); the observed centroid is a bright-pixel
detector (threshold 5, mask class > 128 excluded); weights use the DC SH
term only; the rigid-rotation family is a modelling choice; one detector and
56 cameras, with half-split validation only.

### 2.64 Only the lamp centre: a u24->u48 paired short training

**Setup.**  Both arms resume from the same K16 u24 state (step 23, optimizer
state included), keep the original 240-step cosine and the K16 + linear-L1
protocol, and run 24 updates to u48.  The A arm is the existing linear-L1
run (22.95 dB); the F arm changes **only the frozen light**: the near lamp is
rotated 4.61 deg about the object centre (the image-fitted offset of §2.63),
with width, radiance and the background shell fixed.  Evaluation is the same
as §2.50: held-out 20 frames at 64^2 (foreground PSNR) and the three official
env maps (ballroom / cathedral_prerotate / lythwood, 20 frames, spp 8), with
per-image dumps for paired frame comparisons.  Chunk size 128 in both arms.

| state | held-out fg | relight ball / cath / lyth | relight mean | paired F-A (60 frames) | paired vs NeRF |
|---|---|---|---|---|---|
| A (original lamp) | 22.45 | 24.43 / 23.43 / 20.98 | 22.95 | -- | -1.81 +- 0.72 |
| **F (image-fitted lamp)** | **22.71** | **24.34 / 23.32 / 20.90** | **22.85** | **-0.10 +- 0.34** (23/60 better) | **-1.90 +- 0.67** (0/60) |
| NeRF control (u48) | -- | 26.63 / 25.11 / 22.52 | 24.75 | | |

Training time: F 120.5 s/step on average (render 82.4 s, backward 36.4 s over
24 updates), the same as the A arm (~2 min/step, §2.48) - the light change
costs nothing.

**Findings.**  (1) **The lamp-centre correction does not transfer to the
official relight**: the paired difference is -0.10 +- 0.34 dB, F is better on
only 23 of 60 frames, and the relight mean falls slightly (22.95 -> 22.85);
all three maps move by -0.08 to -0.11 dB.  (2) **It closes none of the
GS-NeRF gap**: F is -1.90 +- 0.67 dB from the NeRF arm (A: -1.81 +- 0.72),
better on 0/60 frames.  (3) The held-out foreground improves slightly
(22.45 -> 22.71, +0.25 dB; the per-frame SE is 1.1/sqrt(20) = 0.25 dB, so
this is ~1 sigma), consistent with the forward test in direction but not
decisive.  (4) **Starting from u24, correcting the lamp centre improved the
light's position (held-out reprojection 16.18 -> 2.60 px; the actual emitter
query 40.2 -> 23.3 px) and the fixed-target shading (-29% / -27% linear MAE
for F), but it did not improve the u48 cross-light reconstruction.**  The
1.81 dB GS-NeRF gap is **not** explained by the 4-deg lamp-centre offset.
(5) The interpretation that the forward gain merely compensated a material
error is *not* established by these data: the training does not identify
which parameters absorbed the gain, so the result is stated as a negative
outcome of this intervention, not as a mechanism.

**Caveats.**  One seed per arm; the paired frame SE (0.04 dB) understates the
arm-level uncertainty because the training trajectory itself is stochastic -
a rerun at the same settings differs by as much as a chunk-size change
(§2.65) - so a small negative difference cannot be cleanly separated from
training noise; what the data do exclude is any improvement of the size the
forward test suggested.  Only a rigid rotation was tested, at one update
budget and one camera protocol.

### 2.65 Same-run query profile and the first speed lever

**Setup.**  The K16 training forward is instrumented inside `gs_env.query`:
CUDA events bracket `select` (the angular index), `prep` (coordinate
transforms, support hit, density/alpha), `sort` (argsort/topk), `loop` (the
max_depth gather/composite steps) and the brute-force `fallback`; the CPU
dispatch wall of each phase is recorded alongside (`GS_QUERY_PROFILE=1`), and
the events are resolved once at exit so the run is not serialised.  Two
steps of the GS arm (u48 state, K16 + linear L1, chunk_size 128 as in the
arms) after the JIT warm-up.  This replaces the earlier mismatch: the §2.59
25 s was a device trace and the §2.62 66 s a different no-grad replay, so
their difference was never a CPU share.

| phase | calls/step | wall/step | device/step | share of query |
|---|---|---|---|---|
| select | 576 | 1.04 s | 1.89 s | 6% |
| prep | 2304 | 3.71 s | 4.11 s | 13% |
| sort | 2304 | 0.24 s | 0.38 s | **1.2%** |
| loop (16 steps) | 2304 | 22.30 s | 21.70 s | **69%** |
| fallback | 576 | 2.17 s | 2.16 s | 7% |
| **query total** | | **31.8 s** | **31.6 s** | |
| step (render / backward / total) | | 87.0 / 38.2 / 128.0 s | | |

**Findings.**  (1) **The query is device-bound, not Python-dispatch-bound**:
every large phase has device/wall ~0.96-1.0.  (2) **The 16-step
gather/composite loop dominates (69%)**; the sort is negligible (1.2%),
prep 13%, fallback 7%, select 6%, and ~6% is the chunk-level bookkeeping in
`gather` outside the three sub-phases.  The loop is 2304 chunks/step x 16 steps =
37k small kernels on (m <= 128) tensors, i.e. launch/serialisation on tiny
work, not FLOPs.  (3) The query is 32 s of the 87 s render; the rest is the
Mitsuba integrator, guidance and shading.  (4) The torch CPU table for the
same step (82 s self CPU over 2 steps) is dominated by elementwise ops
(`aten::where` 7.6 s, `aten::unsqueeze` 5.2, `aten::slice` 4.7,
`aten::mul` 4.5) and by 40k `_local_scalar_dense` calls - the per-step
`bool(step_alive.any())` in the loop, each a device sync.

**First lever: the query chunk size.**  The training config uses
`chunk_size=128`, so a 400-ray call runs 4 chunks.  Raising it to 512 makes
it one chunk; on the same two steps the query drops from **31.8 to
12.6 s/step (-60%)** (select 1.0 + gather 9.4 + fallback 2.2) and the whole
step to **106 s** (render 73.5, backward 30.0) - **-19.1%** against the
131 s profiled step (or -17.2% against the 128 s unprofiled mean; the two
denominators differ only by the instrumentation overhead).  The phase
table at chunk 512: loop 6.7 s, prep 0.9 s, sort 0.04 s per step, with
gather 9.4 s.  A query on fixed training rays is bit-identical across chunk
64/128/512, but the full render differs at ~1e-7 (mask) and sporadically
~0.1-0.7 on bright pixels (Russian-roulette path changes), mean ~4e-3;
reruns at the *same* setting differ by the same amount (max 0.32), so the
change is at the run-to-run noise level, not systematic.  The A-vs-F
training (§2.64) keeps chunk 128 for strict comparability; chunk 512 is the
engineering result.

**Verdict.**  By measured share the first target is the 16-step loop, and
its cheapest fix is fewer, larger launches (chunk size), not the sort or the
outer batch calls.  The remaining loop cost is then per-step kernel
serialisation; fusing/vectorising the 16 steps is the next candidate, not
attempted here.  The 106 s/step is close to the NeRF arm's 104.2 s/step
(§2.57), but the two were measured in different runs and hardware states, so
the gap between them must be re-measured with aligned timing boundaries
(§2.66); step time is the explanation, total wall is the verdict.  Note also
that device/wall ~1 does **not** prove the GPU is saturated: the loop's
`bool(step_alive.any())` forces a synchronisation each step, so a
launch-bound serial loop also shows device ~ wall.

**Caveats.**  Two steps, one run per setting; the event instrumentation adds
~2-3% (the profiled step matches the untraced 139 s within 5%); GPU clock
state differs from §2.57; the downstream quality of chunk 512 is evaluated in
§2.66.









### 2.66 A/512 end to end: quality and the full 48-update wall clock

**Setup.**  The original light A, chunk 512, the original K16 loop and camera
and seed sequence: 24 updates with relative-L1 (u0 -> u24) and 24 with linear
L1 (u24 -> u48), started from the true common init (PAIRED_RESET_INIT=1,
step 2319).  Evaluation is the §2.50 protocol: held-out 20 frames at 64^2 and
the three official env maps (20 frames, spp 8), per-image dumps for paired
comparisons.  `chunk=512` and the peak VRAM are logged per step.

**First matching batch.**  The step-0 camera batch is identical to a chunk-128
control run from the same init (cameras 102/172/167/95/114/135, same seed):

| quantity | chunk 128 | chunk 512 |
|---|---|---|
| predictions (non-RR pixels) | -- | agree to <=1e-7; bright pixels up to 0.5 |
| SDF gradient, rel. L2 / corr | -- | **0.82 / 0.61** |
| albedo gradient, rel. L2 / corr | -- | **1.01 / 0.44** |
| Adam SDF step mean / max | 2.5572e-4 / 2.874e-3 | 2.5562e-4 / 2.874e-3 |
| peak VRAM | 2.29 GB | 2.29 GB (u0->u24), 1.24 GB (u24->u48) |

The chunk change leaves the predictions and the step magnitudes essentially
unchanged but decorrelates the per-voxel gradients (albedo correlation 0.44,
with a few bright pixels' predictions differing by up to 0.5).  This proves
the gradients change; it does **not** establish that the two runs are draws
from the same training distribution.  The cheapest check if A/512 is ever
promoted: fix one ray batch, the forward/backward random numbers and the
upstream pixel gradients, compare the query's gradients at the two chunk
sizes, and repeat A/128 at the same chunk to measure its own rerun
difference (one batch).

**Training wall clock (same machine, same protocol; segment walls from the
logs).**

| arm | u0->u24 | u24->u48 | total 48 | mean step |
|---|---|---|---|---|
| GS A/128 (original) | 50.9 min | 49.1 min | **100.0 min** | ~125 s |
| NeRF control | 37.0 min | 37.5 min | **74.5 min** | ~93 s |
| **GS A/512** | **41.4 min** | **41.0 min** | **82.4 min** | **101.7 s** |

A/512 cuts the full run by **17.6 min (-17.6%)**, recovering about **69% of
the original 25.5 min gap** to the NeRF control (25.5 -> 7.9 min).  It is
still **7.9 min (10.6%) slower than NeRF**.  On the full-wall basis A/512 is
**103.0 s/step** (82.4 min / 48); the **101.7 s/step** above is the mean of
the logged training steps (it excludes the segment startup).  At that
boundary, matching NeRF would need a further **~9.9 s/step**.  Step time
explains the gap; total wall is the verdict.

**u48 quality.**

| state | held-out fg | vs true init (21.55) | relight ball / cath / lyth | relight mean | paired 512-128 |
|---|---|---|---|---|---|
| A/128 | 22.45 | **+0.90** | 24.43 / 23.43 / 20.98 | **22.95** | -- |
| **A/512** | **21.93** | **+0.38** | **24.18 / 23.33 / 20.82** | **22.78** | **-0.17 +- 0.35 dB** (12/60 frames better) |
| NeRF | -- | -- | 26.63 / 25.11 / 22.52 | 24.75 | 512-NeRF -1.97 +- 0.77 |

A/512 therefore gains **0.52 dB less** held-out foreground than A/128.  Per
env, 512-128 is -0.24 +- 0.27 (ballroom), -0.10 +- 0.44 (cathedral),
-0.15 +- 0.33 (lythwood); held-out fg is -0.52 +- 1.76 per frame (SE 0.39,
10/20 frames better).  Both the -0.17 dB relight and the -0.52 dB held-out
are **observations of this one training run**; the cross-seed variability of
the arm is not measured.  The u48 albedo means agree (0.4934 vs 0.4936) and the
SDF means agree (0.2323 vs 0.2324), with relative L2 differences of 6.3%
(albedo) and 2.2% (SDF).

**Verdict.**  Chunk 512 delivers the expected speed (100.0 -> 82.4 min,
-17.6%) but **does not clearly preserve quality**: the relight mean is
-0.17 dB and every environment moves in the same direction, the held-out
foreground is -0.52 dB (the arm still improves on the true init, 21.93 vs
21.55, but by 0.90 dB less than A/128).  With one seed per arm the arm-level uncertainty is
not measured; the paired per-frame SE (0.05 dB relight) understates it, and
the held-out difference alone is ~1.3 sigma.  The decision rule applied:
**A/128 remains the quality baseline; chunk 512 is not adopted as the
default GS baseline** until a seed-replicated check (or a variant that keeps
the per-voxel gradient path, e.g. merging only the render calls rather than
the query chunk) shows the quality difference is within training noise.
Even if adopted, GS would remain ~8 min slower than the NeRF arm.

**Caveats.**  One seed per arm; the A/128 reference is the original run
(different session, same protocol); the chunk-512 per-step time and VRAM are
from the two segments; the wall windows include each segment's startup
(~0.5-1 min); the gradient comparison is one batch at the true init.

### 2.67 Is the chunk change numerically safe? A fixed-upstream VJP check

**Setup.**  The same 400 real training rays and the same upstream pixel
gradient (a fixed N(0,1) field scaled to norm 10) are pushed through the
query's backward at chunk 128 twice and at chunk 512, i.e. the forward
numbers and the renderer are held fixed, so only the query's own chunking
can differ.  Gradients are taken with respect to the ray origins, the ray
directions and the light's SH coefficients.

| comparison | dL/do rel. L2 | dL/dd rel. L2 | dL/dSH rel. L2 | forward L max diff |
|---|---|---|---|---|
| 128 vs 128 (rerun) | 0 | 0 | 0 | 0 |
| 128 vs 512 | 1.7e-18 | 1.5e-17 | 9.6e-17 | 0 |

**Findings.**  With the upstream fixed, the query's forward **and** backward
are bit-identical across chunk sizes (differences are float roundoff).  The
per-voxel gradient decorrelation seen at the training step (§2.66: albedo
correlation 0.44) therefore comes from the **upstream**, i.e. the renderer's
Russian-roulette path changes under tiny radiance differences, not from the
query's chunking.  The chunk size is safe at the query level; whether the
two training runs are draws from the same distribution still needs a
cross-seed comparison, but any difference is not attributable to the query
kernel.

**Caveats.**  One batch, one upstream field, brute-force query (the training
uses the indexed path, which shares the same per-chunk code); the check
isolates the query, not the renderer.

### 2.68 Letting the GS light take part in the inverse rendering

**Setup.**  Both arms start from the same A/128 u24 state (step 23), keep K16
+ linear L1 and the same SDF/albedo updates, and run 24 updates to u48.  The
frozen control is the existing linear-L1 arm (22.95 dB).  In the light arm
the near lamp's emission takes part in the fit: the 86 Gaussians' DC is
reparameterised as a global per-channel log-gain (`rad = rad0 * exp(g)`,
Adam lr 0.02 on `g`), with positions, scales, opacities, the higher SH
coefficients and the background shell all fixed.  The gradient arrives
through the GS custom op's backward (dL/dSH is accumulated and converted to
dL/dg; §2.67 shows this path is chunk-safe).  A per-Gaussian DC was tried
first and rejected: the 86 bins span 0.1..700, so one Adam step moved the
dim bins by ~50%.  No background HDR pixel term was added this round (the
foreground alone constrains the light).

**Light trajectory.**  The gain falls almost linearly -0.017 per update:

| update | 24 | 31 | 39 | 47 |
|---|---|---|---|---|
| gain (R/G/B) | -0.02 | -0.144 | -0.282 | **-0.414 / -0.416 / -0.417** |
| scale | 0.980 | 0.866 | 0.754 | **0.661 / 0.659 / 0.659** |

The lamp is dimmed by ~34% uniformly; the shell and the Gaussian centres are
bit-unchanged.  The gain is still falling at u48 (not converged).

**Cost.**  51.4 min wall for the 24 updates (frozen segment: 49.1 min),
**+2.3 min (+4.7%)**; mean step 127.5 s vs 124.5 s (**+3.0 s/step, +2.4%**;
render 84.1 vs 82.4 s, backward 41.6 vs 36.4 s), peak VRAM 1.24 GB.

**Quality (u48).**

| state | held-out fg (own light) | relight ball / cath / lyth | relight mean | paired light-frozen |
|---|---|---|---|---|
| frozen A/128 | 22.45 | 24.43 / 23.43 / 20.98 | **22.95** | -- |
| **light arm** | **24.04** (trained light x0.66) | **24.24 / 23.29 / 20.85** | **22.79** | **-0.15 +- 0.18 dB** (15/60 frames better) |
| NeRF | -- | 26.63 / 25.11 / 22.52 | 24.75 | light-NeRF -1.96 +- 0.71 |

Per env, light-frozen is -0.19 +- 0.18 (ballroom), -0.14 +- 0.21 (cathedral),
-0.13 +- 0.17 (lythwood).

**Findings.**  (1) **The held-out foreground improves by +1.59 dB (22.45 ->
24.04) - but under the arm's own light**, which was dimmed to x0.66.  This
figure is the joint result of the light, the material and the geometry
changing together; the two rows cannot attribute how much of it comes from
the light, which is why §2.69 runs the fixed-checkpoint gain scan.  (2) **The material does not
improve under new lighting**: the official-map relight is -0.15 dB (all three
environments negative, only 15/60 frames better), i.e. the pre-registered
first criterion (beating the 22.95 frozen control) is not met, and the
GS-NeRF gap is unchanged (-1.96 vs -1.81).  (3) The light/material
ambiguity is explicit: the optimizer used the light as the sink (-34%
brightness) instead of correcting the material, and the light was still
moving toward dimmer at u48.  (4) The cost of freeing the light is
+3.0 s/step (+2.4%), +2.3 min per 24 updates.

**Verdict.**  Freeing the light's global brightness/colour does **not**
recover quality in the cross-light reconstruction: it absorbs the training
residual and leaves the material no better (and slightly worse) under the
official maps.  The measurement answers the round's question - how much
quality the light release recovers (0 dB on relight; +1.59 dB only when
re-rendered under the arm's own light) and what it costs (+2.4% step time).
A per-Gaussian DC release with a well-scaled parameterisation remains
untested.  A background HDR pixel term is the natural constraint on the
ambiguity - background pixels are independent of the object albedo - but it
would not necessarily settle it: §2.40's background calibration already
pushed the lamp gain to about **0.037** (0.0373 / 0.0357 / 0.0333), far
darker than this round's 0.66, so the same background loss could keep
dimming an already-too-wide lamp.  That is why the next step is the
fixed-checkpoint gain scan (§2.69), not another training arm.

**Caveats.**  One seed; only a global per-channel gain; foreground-only
constraint; the gain had not converged; the held-out foreground is measured
under each arm's own light and is not comparable across the two arms; one
update budget.
### 2.69 Fixed-checkpoint gain scan: where the +1.59 dB comes from

**Setup.**  Two u48 checkpoints (frozen-light A/128 and the §2.68 light arm)
with SDF and albedo fixed.  The near lamp's radiance is scaled by a global
gain g (shell unchanged), and the same cameras/observations/seed are used
throughout.  The held-out foreground is rendered at four combinations; the
training foreground is measured with the fixed-target diagnostic on the same
two batches; the background uses the object-centred directions through the
query (chunk 512, safe per §2.67).

**Held-out foreground, 2 x 2 (tone-mapped 64^2 PSNR, same 20 frames).**

| checkpoint \ light gain | 1.0 | 0.66 |
|---|---|---|
| frozen A/128 | 22.45 | **23.93** |
| light arm | 22.63 | **24.04** |

The light change alone reproduces **+1.48 dB** of the +1.59 dB
(A@1.0 -> A@0.66); the material/geometry change contributes **+0.18 dB at
gain 1.0** and **+0.11 dB at 0.66**.  The +1.59 dB is therefore almost
entirely the dimmer light, not a better material.

**Training foreground vs gain** (fixed object; linear MAE, same metric as
§2.61, plus MSE / normalised L1 / relative L1):

| gain | A MAE | A MSE | A normL1 | light MAE | light MSE |
|---|---|---|---|---|---|
| 0.037 | **0.0328** | **0.0047** | **0.570** | 0.0406 | 0.0181 |
| 0.2 | 0.0337 | 0.0050 | 0.585 | 0.0412 | 0.0189 |
| 0.4 | 0.0428 | 0.0113 | 0.745 | 0.0471 | 0.0231 |
| 0.66 | 0.0581 | 0.0292 | 1.009 | 0.0574 | 0.0343 |
| 1.0 | 0.0796 | 0.0686 | 1.383 | 0.0787 | 0.0639 |

Every metric decreases monotonically as the lamp dims, and **0.037 is the
lowest-error point among the tested gains** (still decreasing there).  At
gain 1.0 the foreground pred/obs is 1.6-2.3, so the current light+material
combination over-predicts brightness; this scan cannot separate a too-bright
material from a too-strong light.  This is not a metric
artifact: MSE, normalised L1 and relative L1 agree.  At the same gain the two
checkpoints are close (A@0.66 0.0581 vs light@0.66 0.0574; A@0.037 0.0328 vs
light@0.037 0.0406 - the light-trained material is worse in the dim regime).

**Background.**  A pixel-wise scan on the observed bright pixels is **not
usable**: the lamp is 86 small Gaussians, so the queried radiance on a
sampled observed bright pixel is ~0.3% of the observation at every gain (the
rays miss the dots; the same sparsity caveat as §2.63).  The meaningful
background measure is the object-centred solid-angle integral (§2.60), and
the shell must be included: with the shell fixed, the matching gain solves
**S + g L = R** (S shell, L near lamp, R reference), not R/L:

| domain | S / L / R (R channel) | best gain (R/G/B) |
|---|---|---|
| reference periphery | 1.493 / 2.373 / 1.416 | **-0.032 / -0.064 / -0.067** |
| whole sphere | 1.493 / 2.373 / 3.589 | **0.883 / 0.878 / 0.857** |
| reference core | S ~ 0, L ~ 0.0005 / R 2.332 | unbounded (the lamp cannot fill the core) |
| training foreground | -- | 0.037 is the lowest-error point **among the tested gains** (still decreasing) |

The periphery has **no non-negative solution**: the shell alone already
exceeds the reference periphery by **+5.4% / +13.5% / +19.0%** (R/G/B), so
with the current components and occlusion any g >= 0 cannot match that
total.  The earlier 0.60 / 0.47 / 0.35 row was R/L, i.e. it ignored the
shell, and is superseded by this table.

**Verdict.**  No single global gain satisfies the domains: the whole sphere
wants 0.86-0.88, the periphery has **no** non-negative solution (the shell is
already too bright there), the core cannot be filled by a scalar, and the
training foreground keeps improving down to 0.037.  The global-gain branch is
closed.  The data show that the current light+material combination
over-predicts brightness; the scan alone cannot say whether the material
itself is too bright.  The next quality change should re-shape how the near
lamp's radiance is distributed (and check the shell's periphery excess),
constrained by the multi-view background, not free per-Gaussian brightness.

**Caveats.**  One seed, one update budget, two checkpoints; the held-out
foreground at each (checkpoint, gain) is rendered under that light, so the
cross table measures re-rendering agreement, not the material's relight
quality (which is the 22.79/22.95 row of §2.68); the background gains are
derived from the §2.60 integrals rather than a new per-pixel scan.
### 2.70 Multi-view lamp measurement and fit: image vs illumination

**Setup.**  For the 46 training cameras that see the chandelier (the fit's
inlier frames) and the 9 held-out eval frames that see it, a region around
the full lamp image (bright bbox + 30 px) is integrated after subtracting a
local annular background; the luminance centroid, the apparent angular size
(geometric mean of the second moments) and the linear RGB integral
(radiance * sr) are recorded.  The model side projects the 86 near-lamp
Gaussians analytically (per-Gaussian flux L * opacity * 2 pi (s/d)^2) and
produces the same quantities.  The 7-parameter 3D fit (position, radius, RGB
radiance, uniform-disc assumption) uses the same whole-camera split;
`env.exr` is only the independent check.

| quantity (median) | observed | model A | ratio |
|---|---|---|---|
| centroid error, training | -- | 16.3 px | -- |
| centroid error, held-out | -- | 21.1 px | -- |
| apparent size alpha, training | 1.47 deg | 9.39 deg | **0.16** |
| apparent size alpha, held-out | 1.84 deg | 12.46 deg | 0.15 |
| integrated RGB, training | 1.612 / 1.598 / 0.798 | 1.337 / 1.330 / 0.665 | **0.85** |
| integrated RGB, held-out | 3.543 / 3.530 / 1.765 | 1.580 / 1.572 / 0.786 | 0.41 |

**Findings.**  (1) **The size is the robust failure**: the observed lamp
core is ~6x narrower in second-moment size than model A, at both training
and held-out cameras - the 22-deg smear is not supported by the images.
(2) The training integrated flux is only 15% low, but the held-out frames'
observed flux is 2.2x the training median; those frames are also ~2x
brighter overall (image mean 0.81 vs 0.41; p99.9 highlights 131 vs 2.6)
while their background medians are similar (0.079 vs 0.092), so this is not
a simple global exposure - the lamp's brightness is view-dependent (the
chandelier's bulb structure), and the per-camera flux scatter is ~80% (IQR).
(3) The 7-parameter fit recovers a compact source: P from the image
triangulation (1.3 px), radius **0.09 world** under the sigma-radius
assumption (0.18 under R = 2 sigma for a uniform disc; A's implied ~0.58),
radiance [756 / 749 / 373] (sigma) or [194 / 192 / 96] (2 sigma); the
held-out size prediction is 1.61 deg against 1.84 observed (good), but the
held-out integrals stay ~2x below the prediction - a constant-radiance lamp
cannot match the view-dependent brightness.

**Transfer to the illumination (fixed object, batches 0/1).**  Building a
compact lamp from the fitted size and the training-median camera flux and
running the §2.61 fixed-target test:

| lamp | linear MAE | pred/obs R/G/B | tail G/B |
|---|---|---|---|
| A (current) | 0.0796 | 1.59 / 1.97 / 2.32 | 0.176 / 0.183 |
| **multi-view fitted** | **0.1141** | **2.37 / 2.39 / 2.99** | 0.119 / 0.104 |

The image-fitted compact lamp **over-illuminates the object** (worse than A),
because the same physical source subtends a much larger solid angle at the
object than at the cameras (near-field): a disc of radius 0.18 world at
|P| = 2.28 has Omega_obj = 1.97e-2 sr, versus Omega_cam = 8.3e-3 sr at the
camera distance ~3.5, a factor **2.4**.  Its object-centred integral is
~3.8 (radiance * sr), against 2.37 for A and 2.33 for the reference core.

**Verdict.**  **A single isotropic 3D lamp cannot explain both the camera
images and the object illumination**: the images want a compact source
(~3 deg, ~6x narrower than A), but placing that source at the fitted
position and brightness over-illuminates the object by ~1.6x; matching the
illumination (A's total flux) requires either a broader source (rejected by
the images) or an anisotropic/beamed emission, or the lamp core in the
images is not photometrically linear (saturation/roll-off - the observed
per-view brightness is inconsistent at the 80% level).  The gate for the
next training round is not met: the multi-view fit does not improve the
target shading (0.114 vs 0.080).  The next quantified check is the **shell's
periphery excess** (+5.4 / +13.5 / +19.0% R/G/B from §2.69): with the lamp's
image constrained to a compact source, the over-illumination must come from
the shell's periphery or from the emission's angular dependence.

**Caveats.**  The size comparison uses second moments (the observed lamp is
structured, not a disc; the sigma-vs-radius factor of 2 is stated); the
bright-pixel region is defined by the lum > 5 detector with a 30 px margin;
the background annulus is local and may include shell structure; the
per-view brightness scatter and the held-out/training brightness gap are not
fully explained (exposure vs view-dependent emission); one seed, one fixed
object; the analytic model ignores compositing overlap.
### 2.71 Stage conclusion: the Head chandelier branch is archived

**Where the Head line stands (same protocol, u48).**

| arm | relight mean | full 48-update wall |
|---|---|---|
| NeRF emitter (control) | 24.75 dB | 74.5 min |
| GS, best quality (A/128) | 22.95 dB | 100.0 min |
| GS, fastest (A/512) | 22.78 dB | 82.4 min |

The GS emitter completes frozen-light diffuse reconstruction and is behind the
NeRF arm in both quality and time.  The near-lamp work (§2.58-§2.70: centre,
width, gain, multi-view image fit) has produced a clear local picture - the
reconstructed lamp is a 22-deg smear whose image is ~6x broader than the
observed core, the shell alone exceeds the reference periphery by 5-19%, and
a compact image-fitted lamp over-illuminates the object by the near-field
solid-angle factor - but these are **single-scene diagnostics, not a test of
whether the GS emitter generalises**.  Whether the optimizer is in a local
optimum in the mathematical sense is not established by any of them.

**Archived.**  The chandelier branch and the per-camera photometric
corrections stop here.  Further lamp tuning needs cross-scene evidence.

**Stage plan.**

1. **Credible NeRF baseline.** Keep the existing Head frozen-NeRF results;
   separately verify the authors' original training procedure (joint light /
   geometry / material optimization, foreground mask and Chamfer
   conventions).  The paper's 27.99 dB is the four-synthetic-scene relight
   mean, not a Head single-scene line.  Label results as "paper-protocol
   reproduction" vs "local low-budget paired experiment".
2. **GS task coverage, scene by scene.**  NeRF first, then GS on the same
   inputs.  Priority: Teapot albedo + roughness recovery and a trainable GS
   light jointly optimized with SDF and material (the three global-RGB-gain
   experiments are the simplest control).  Then the other synthetic scenes
   and real data.  Both emitters must output novel views, relightings and an
   evaluable mesh; glossy scenes must output roughness.  Lower GS scores are
   allowed at this stage.
3. **Surpassing.**  Aggregate quality and time across scenes on the same
   hardware/inputs; record emitter construction, reconstruction and
   end-to-end time separately.  The same GS configuration must beat NeRF
   under predetermined quality and time criteria - not a mix of the
   best-quality and fastest variants.

**Next task.**  Teapot NeRF -> GS paired: run the official NeRF path for
albedo, roughness, geometry, novel views and relighting, then the GS emitter
on the same inputs.  Success criteria for that round: task coverage,
credible baseline, measurable gap.

### 2.72 Teapot baseline acceptance: light source, glossy material, geometry

**Light source of the GS arms (explicit).**  The GS environment
`results/teapot_env_gs.pt` is built from
`data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated/env.exr`, i.e. the
**released GT environment map that ships with the official v1.0 dataset** (the
same map the authors' Envmap baseline uses).  It is **not** fitted from the
training images and **not** taken from the NeRF emitter's output.  Therefore:
(a) the frozen GS arm answers "given this GT light, can a GS environment
substitute the emitter end to end" - the analogue of the Envmap baseline with
a Gaussian-splat representation; (b) it does **not** support a "reconstructed
from the same observations" claim; (c) the NeRF ("ours") arm optimises its
emitter jointly from the images, so the frozen GS arm is **not
input-symmetric** with it - the GS arm receives a stronger light prior.  The
gain arm also starts from the GT map and trains only a global per-channel
log-gain on the foreground, so it tests "given this GT light, does a limited
light correction help", not light reconstruction from scratch.  A
same-observation GS arm (light fitted from background pixels only) is the
missing arm for the stronger claim; its light-fitting time would have to be
added to the end-to-end budget.

**End-to-end accounting for the GS arms.**  Light construction = load the GT
map + build the 18,432-Gaussian shell (<1 s, to be listed separately); the
reconstruction (2320 steps) and the evaluation follow the same budget as the
NeRF baseline.

**Acceptance convention.**  Chamfer = bidirectional nearest-vertex distance to
the released GT mesh `shape_data/teapot-unirough-0.2/gt_face.ply` (75,281
vertices), reported as mean absolute and mean squared.  Material: the
`unirough-0.2` scene optimises a **single global roughness** (the roughness
volume is 1x1x1); GT = 0.2.  The base colour volume (256^3 x 3) is
summarised over the SDF surface band (|sdf| < 0.02).  The released shape
data has no GT base-colour map, so albedo acceptance is cross-arm
comparability plus visualisation.

**NeRF baseline row (same script for the GS arms).**

| item | value |
|---|---|
| relight mean (lyth/ball/cath) | 29.100 (28.876 / 29.276 / 29.147) |
| novel view (official eval.py) | 30.779 +- 2.204, ssim 0.9783, lpips 0.0122 on **200 frames (train+test, `--eval-mode all`)**; the **20-frame test split** of the complete model (step-2319) gives **29.7005 / 0.9823 / 0.0218** (256 spp + denoise EXRs, official metric; §3.7).  The earlier 21.753 / 0.9654 / 0.0379 were step-2010 of a different run and are withdrawn. |
| Chamfer mean abs / mean sq | 2.967e-3 / 1.581e-5 |
| roughness (GT 0.2) | 0.2436 |
| base colour (band mean) | 0.738 / 0.712 / 0.424 (std 0.111 / 0.099 / 0.127) |

Reference under the same Chamfer convention: the authors' released
`ours.ply` gives 3.401e-3 / 2.028e-5 and `baseline.ply` 5.581e-3 / 5.597e-5;
our NeRF baseline (2.967e-3 / 1.581e-5) is slightly better than the released
"ours" mesh, which supports the baseline's credibility.  The paper's 8.35e-6
is a four-scene mean under a different (likely point-to-surface) convention
and is not directly comparable.

**Open item.**  The frozen arm vs NeRF answers "how the whole path performs";
the frozen-vs-gain pair answers "does the three-channel gain help".  Both GS
rows will be produced by `experiments/teapot_acceptance.py` with the same
conventions.

### 2.73 Teapot GS arm: light-frame error, checkpoint loss, and the corrected light

**What happened.**  The first GS frozen run (14:36 -> 07:12) trained against a
GS environment built from the raw `env.exr` with a hand-rolled equirect
convention.  At SDF step 293 it died with Dr.Jit `jit_kernel_write(): I/O
error 112` (the system drive/page file filled), and the near-final checkpoint
(step 2290, saved by the then-current trainer state) was then deleted by a
stale restart that began training from scratch (`save_only_latest_checkpoint:
true`).  Process fixes: TEMP/Dr.Jit cache moved to D:, `--save-only-latest-
checkpoint False`, chunked query forward/backward.  These are engineering
incidents, not results; the 21.1 dB relight from the 2290 checkpoint is void.

**The light-frame error (the real finding).**  Comparing the GS shell with the
pipeline's NeRF emitter on the same 4096 world directions gave correlation
-0.01/-0.09/-0.11, centroid separation **111.8 deg**, rho 1.10-1.25 total -
i.e. the frozen light was pointing in the wrong direction.  A rotation fit
over the raw map did not fix it (best relL1 1.14).  Probing the emitter showed
that the scene's light used in training is **the learned NeRF field**
(`emitter.eval`), which is close to a *uniform ambient* (mean 0.702/0.626/
0.276, max 0.80) - the raw map (`eval_spectrum`) is uncorrelated with it
(corr -0.1).  The fair GS substitution therefore has to represent the same
learned field, not the raw EXR.

**Corrected GS light (`teapot_env_gs3.pt`).**  24,000 Gaussians on a sphere,
radiance sampled from the pipeline's own `emitter.eval` at 24,000 Fibonacci
directions (scene frame), radius 10 GL.  Verification against the NeRF field:
corr **0.935 / 0.926 / 0.969**, relL1 **0.068**, centroid separation
**0.02 deg**, total ratio 0.94/0.94/0.89.  The residual is the GS
representation error.

**Restart.**  The frozen arm restarted at 07:52 with this light (24,000
Gaussians, depth 3, candidate 128, chunk 2048, forward/backward chunked,
checkpoints kept, TEMP on D:).  The paired interpretation changes accordingly:
the GS arm receives **the same light as the NeRF arm represents**, so the
comparison isolates the emitter representation (learned NeRF field vs GS
shell), not the light estimation.  This must be stated in the table.

### 2.74 Teapot GS frozen arm: results (single-shell light) and the spatial-variation failure

**Run.**  The corrected arm trained 2320 steps (07:52 -> 03:15, 19.4 h) with
the GS shell sampled from the NeRF emitter's field at the **scene centre**
(24,000 Gaussians, verified corr 0.94 against the field at the centre).

| item | GS frozen | NeRF baseline |
|---|---|---|
| relight lythwood / ballroom / cathedral | 13.18 / 15.11 / 13.54 | 28.88 / 29.28 / 29.15 |
| relight mean | **13.94** | **29.10** |
| Chamfer mean_sq (gt_face) | **1.84e-02** | 1.58e-05 |
| roughness (GT 0.2) | **0.632** | 0.244 |
| albedo band mean | 0.541 / 0.488 / 0.450 | 0.738 / 0.712 / 0.424 |
| training wall | 19.4 h | 14.3 h |

**Why it fails (measured).**  The NeRF emitter is **spatially varying**: at
surface points ~0.05-0.07 mi units from the centre the field drops to
0.41/0.39/0.14 (relL1 35-41% vs the centre).  The shell sampled at the centre
therefore over-illuminates the object surface by ~1.7-2.5x, the material
compensates by darkening, and under the official relight maps the result is
badly underexposed.  The earlier shell built from the raw map (wrong frame,
relight 21.1) was accidentally closer in *mean brightness* to the surface
light, which is why it scored higher - a coincidence, not a better light.

**Novel-view metric.**  The official eval.py novel metric never completed:
it ran from 03:56 to 19:48 (342k GS calls, 22.4e9 rays) and the process died
(no metric.json); the three relights were then run directly (21:11-21:14).
The render.py 256-spp novel EXRs (20 frames) exist for a reference-metric
comparison.

**Conclusion and next step.**  A single distant GS shell cannot represent the
NeRF emitter's spatially varying (occlusion-aware) light; the resulting
material is unusable (relight -15.2 dB, Chamfer 1e3x worse, roughness 3x).
A global-gain arm cannot fix this.  The GS emitter needs a **spatially
varying representation** (a light field: per-region / per-position shells, or
a GS field indexed by the shading point), and the shell for a shading-side
approximation must be sampled at the **object surface**, not the scene
centre.

### 2.75 Teapot: multi-position light decomposition and the first spatial prototype

**Task 1 - decomposition at surface points.**  Six surface points (spout,
handle, lid, base, body front/back) on the reconstructed GT teapot; the same
256 world incident directions; the NeRF emitter's frozen light, the raw
environment map through the emitter's own `eval_spectrum`, and the two GS
shells (gs3 = centre-sampled field, gs2 = map-based).  Visibility by
brute-force ray casting the GT mesh, reported separately (self-occlusion
counted once; visible fraction 0.50-0.63).

| point | vis | map vs NeRF (relL1) | gs2(map) vs map | gs2 vs NeRF | gs3(centre) vs NeRF |
|---|---|---|---|---|---|
| spout | 0.54 | 0.91 | 0.30 | 1.38 | 0.68 |
| handle | 0.63 | 0.83 | 0.20 | 2.51 | 1.15 |
| lid | 0.53 | 1.78 | 0.26 | 1.16 | 0.81 |
| base | 0.52 | 0.89 | 0.18 | 2.81 | 1.44 |
| body_front | 0.51 | 1.16 | 0.20 | 1.16 | 0.55 |
| body_back | 0.50 | 0.91 | 0.12 | 2.98 | 1.39 |

Reading: **the map/centre light loses 0.83-1.78 relL1 of the field at the
surface** (the spatial variation dominates); **the GS conversion of the map
adds only 0.12-0.30** (the GS directional representation is adequate); and a
centre-sampled field shell is still 0.55-1.44 off at the surface.  The NeRF
field's self-occluded directions are not dark (corr with visibility 0.03):
the "light" is a learned spatially varying radiance field, not an
occlusion-aware environment.

**Task 2 - minimal spatial prototype (K=12 probes + Gaussian RBF).**  Probes
from k-means on the training half of the surface; targets are the NeRF
emitter's own queries (**NeRF-distillation diagnostic**).  Held-out surface
positions (disjoint half) x 128 directions: probe relL1 **0.794** vs the
centre shell **0.880** - only ~10% better; the field's spatial variation is
too fine for 12 probes.  Teacher cost: 12 probes x 1024 directions in
**0.42 s**.  GS query cost measured on the same batch: 25,600 rays at chunk
512 = 64 s (**2.5 ms/ray**, per-chunk overhead dominated); at chunk 8192 the
same shell benchmarked at **1.8 us/ray** (590k rays in 1.06 s).

**Verdict.**  The decomposition is clear and the representation is the
bottleneck, not the teacher: the map/centre light is the dominant error, the
GS conversion is small, and a 12-probe interpolation is insufficient.  The
next step is to scale the spatial representation (more probes / a continuous
position-conditioned field) and re-measure the held-out error before any
image-side acceptance; the frozen arm's official novel-view cell stays
"evaluation process aborted, no metric.json" (the 20 EXRs are the offline
reference).

### 2.76 Teapot: three paired forward images (shell / K-probe / NeRF teacher)

**Setup.**  Fixed reconstructed NeRF Teapot (step 2319: SDF, base colour,
roughness).  Three held-out cameras (19, 89, 179) rendered at spp 16 with the
same seed and background; only the surface-shading light is swapped:
teacher = the frozen NeRF emitter, shell = the centre GS shell (gs3),
probe = the K-probe prototype sampled from the teacher.

**Foreground MAE vs the observation (linear).**

| view | teacher | shell | probe K12,s1 | probe K12,s0.5 | probe K64,s1 |
|---|---|---|---|---|---|
| 19 | 0.2502 | 0.2686 | 0.1656 | 0.1555 | **0.1532** |
| 89 | 0.5704 | 0.6051 | 0.5513 | **0.4312** | 0.5539 |
| 179 | 0.2122 | 0.2906 | 0.1958 | 0.2154 | **0.1846** |

**Probe vs teacher (image).**  K12,s1 0.1231 / 0.6773 / 0.1938; K12,s0.5
0.1571 / 0.5366 / 0.1826; K64,s1 **0.1528 / 0.5261 / 0.1547**; shell vs
teacher 0.1934 / 0.7910 / 0.2718.  All probe variants beat the shell on both
the observation and the teacher match in every view; K64,s1 is the best
teacher matcher.

**Highlights (teacher top-1% luminance pixels).**  Teacher 6.04 / 3.33 / 2.34;
shell 0.46 / 0.29 / 0.30; probe K12,s1 0.20 / 0.55 / 0.46; K12,s0.5 0.20 /
0.95 / 0.56; **K64,s1 0.17 / 1.11 / 0.97**.  The highlights stay 2-30x dimmer
than the teacher in every variant, and the highlight centroids scatter.

**Direction check at the probe positions (the tree's second branch).**  Held-
out directions (a different Fibonacci set) at the 12 probe positions: relL1
0.041 (1024-dir table), 0.025 (8192); top-1% brightest directions 0.25 / 0.12
with a mean predicted/teacher ratio of 0.91.  The directional representation
at the probes is therefore **not** the bottleneck (4% aggregate, 12% even at
the brightest 1% with the finer table).

**Verdict (corrected per the round's criteria).**  The original K=12, sigma=1
arm passes the three-view acceptance: versus the centre shell it lowers both
the foreground MAE to the observation and the image MAE to the NeRF teacher
in views 19, 89 and 179.  The acceptance is stated at the **full-foreground
level** ("overall foreground passes; highlights still show a clear
residual"); no diffuse-only claim is made, since the statistic mixes the
diffuse and highlight pixels.  The paired short training therefore proceeds
with the original K=12, sigma=1 (not K=64).  The highlight measurement itself
needs care: the same 16-spp teacher image was used both to select the
brightest 1% pixels and to measure their teacher brightness, so accidentally
bright samples are preferentially selected; the 6.04-vs-0.20 on view 19 is an
observation that needs explanation, not a calibrated underestimate factor.
The probe-position direction check (aggregate relL1 0.041, brightest 1% 0.25)
is kept in the interpretation.

**Query timing (verified).**  Same rays, precision, warm-up and explicit GPU
synchronisation, on the **indexed** path the emitter uses: 25,600 rays at
chunk 512 = 0.169 s (6.6 us/ray), at chunk 8192 = 0.030 s (1.17 us/ray),
outputs bit-identical; 590,000 rays at chunk 8192 = 0.551 s (0.93 us/ray);
index build 0.28 s.  The earlier 64 s / 2.5 ms-per-ray figure was the
brute-force path at chunk 512, not the training path.  The 0.42 s teacher
query remains the teacher-acquisition cost; end-to-end distillation also
includes obtaining the teacher.

### 2.77 Teapot short paired training: centre shell vs K=12 spatial light

**Setup.**  Two arms from the same initial state (the init voxels; 2000
pretrain steps + **24 Mitsuba parameter updates**), identical schedule and
opt config; the only difference is the surface-shading incident light: the
centre GS shell (gs3) vs the K=12, sigma=1 probe prototype (NeRF-distillation
diagnostic; teacher query 0.42 s + teacher acquisition).  Evaluation: the
three official relight maps, the final roughness against the 0.2 ground
truth, and the training wall.

| arm | relight lyth / ball / cath | mean | roughness (err vs 0.2) | albedo band mean | train wall |
|---|---|---|---|---|---|
| centre shell | 14.67 / 15.58 / 15.60 | **15.28** | 0.564 (0.364) | 0.487 / 0.461 / 0.378 | 12.5 min |
| **K=12 probe** | 15.21 / 17.72 / 16.86 | **16.60** | **0.439 (0.239)** | 0.573 / 0.593 / 0.579 | 6.6 min |

Per-environment gain: +0.54 / +2.14 / +1.26 dB (mean **+1.31 dB**).

**Verdict.**  The fixed-object shading improvement from the spatially varying
prototype **does** translate into a better material after only 24 updates:
the relight is +1.31 dB on all three environments, and the roughness error
against 0.2 falls from 0.364 to 0.239 (34% lower).  Both arms remain far from
the full 320-step NeRF baseline (29.10 dB / 0.244), as expected at this
budget.  The probe arm's wall (6.6 vs 12.5 min) reflects the cheaper light
query and is reported separately from the teacher cost.

**Caveats.**  One seed; 24 updates; the probe light is a distraction
diagnostic whose targets come from the frozen NeRF teacher (the teacher
acquisition is not in the 0.42 s); the arms share the 2000-step pretrain; the
highlight check on view 19 (independent seed / high-spp teacher image,
same-sample integration at the highlight hit points) is still to be run.

### 2.78 View-19 highlight check: same-path vs rendered

**Mask (fixed).**  The teacher rendered at 128 spp with seed 12345 selects the
brightest 1% of foreground pixels: 275 px, threshold 0.9455 (teacher mean
6.025).  Brightness is measured with another seed.

**Image domain (seed 6789, 32 spp).**  Teacher 6.030, K=12 probe 0.204,
**ratio 0.034** - the same ~30x gap as the 16-spp seed-0 render (6.04 vs
0.20), so the image-domain gap is seed-stable.

**Same-path integration.**  Two independent seeds; 48 surface hit points
(the pipeline's depth integrator; normals from the mesh, since the depth
integrator's normal channel is NaN in this build), 128 GGX directions each
(alpha = roughness^2 = 0.2436^2), the same directions, visibility (GT-mesh
ray cast) and cosine weights for both lights; only the incident-radiance
query changes.

| seed | teacher sum | probe sum | ratio |
|---|---|---|---|
| 11 | 1223.81 | 923.96 | **0.755** |
| 22 | 1239.59 | 934.14 | **0.754** |

**Interpretation.**  On the same light paths the K=12 representation is
**~25% dim** at the highlight points - systematic and seed-stable, but 22x
smaller than the 30x rendered gap.  The rendered highlight loss is therefore
**dominated by the render path** (the emitter's sampling / pdf / MIS on the
bright directions), not by the probe interpolation: the same-path deficit is
1.33x while the render deficit is 30x.  Per the pre-registered tree this
points at the emitter sampling and PDF next; the spatial interpolation is a
secondary 25% effect.  The same-path weights are cosine*visibility only (not
the full GGX BRDF), so the ratio is a cosine-weighted incident-light ratio.

**Deliverables.**  `results/teapot_highlight_v19/v19_teacher_vs_probe.png`
(2x crop, teacher | probe) and `results/teapot_highlight_v19/
highlight_check.json` (per-seed table).

### 2.79 Teapot: fixed evaluation sets, the far+window attempt, and what the teacher really is

**Evaluation sets (saved: `results/hl_sets.npz`, view 19, teacher contribution).**

| set | definition | n | sum-wL ratio | mean-Le ratio | mean per-path ratio |
|---|---|---|---|---|---|
| A | whole-image top 1% | 2658 | 0.0082 | 0.0082 | 0.0252 |
| B | A intersected with surface paths | **0** | - | - | - |
| C | surface-only top 1% | 360 | 0.4548 | 0.5098 | 0.4135 |
| D | surface paths inside the 275 highlight pixels | 23 | 1.958 | 0.0989 | 1.0886 |

A is entirely background (direct environment) paths: 2658 + 0 = 2658, which
reconciles the earlier "2299 + 360": those were two subsets' *own* top 1%,
not a partition of A.  The 0.455 quoted earlier is the sum-wL ratio; the
mean-Le ratio is 0.51 and the mean per-path ratio 0.41.  D has only 23 paths
and its three statistics disagree (1.96 / 0.099 / 1.09), so it stays a
per-path diagnostic, not a whole-highlight measure.

**The far+external-window model attempt.**  Windows were detected in the
training images (two bright blobs, ~740 px each, at the HDR map's az 53.5 /
36.6, el 30.9), but the image-based ray triangulation fails (RANSAC gives
9 / 8 inlier observations and a 200-280 px reprojection error on the
held-out frames).  The reason is structural: in this synthetic scene the
bright background is an **HDR environment at infinity**; there is no
parallax, so there is no 3D window position to triangulate.  The centre
origin never sees the windows (max 0.6 at the scene centre vs >80 at the
camera for the same physical direction).

**What the teacher's eval actually is.**  Querying the frozen NeRF emitter
for the same (p, wi) with a unit guiding weight gives 0.2-1.7, while the
renderer's per-path `emitter_val` for a background window path (same p/wi,
the path's guiding weight) is 112.8.  **Correction (§2.80):** the per-path
value is the network's raw output; the 0.2-1.7 came from querying the
emitter in its default *pose* - the environment is rotated per camera
(`Rotater.apply_sdf_scene`) and the ray bundle is additionally transformed
by `camera_idx` (`apply_frustums`).  Replaying with the view's rotation and
`camera_idx = 135` reproduces the render to relL1 2.7e-4, and the op dump's
network RGB equals the evaluator's `emitter_val` bit-for-bit.  There is no
guiding/compensation coupling (guiding weights in [0, 1.4e-4] and a weight of
1 give identical values).  The per-path values are therefore physical light
samples of the **scene** NeRF evaluated in the view's canonical pose, not
compensated quantities.

**Verdict.**  The planned "far environment + external emissive Gaussians"
model is not applicable to this scene as measured: the windows are at
infinity (no parallax) and the teacher's spatial variation is the scene
radiance/guiding compensation, not an occluded-window light field.  Before
further representation work the **emitter question must be settled**: is the
baseline emitter an environment-only light (as the method intends) or the
scene NeRF used as an environment?  The next step is to verify/fix the
emitter (e.g. an env-only NeRF, or the GT env map for both arms) and re-run
the paired comparison; the K=12 result (16.60 dB, roughness 0.239) and the
highlight diagnostics remain valid as image-domain measurements but must
carry the "NeRF teacher distillation" label.

### 2.80 The 112.8 localized: the per-path chain and the per-camera light pose

**Method.**  One view-19 render at spp 1, seed 0, with two dumps from the
unmodified code: the integrator's `evaluate_light` (world `p`, `wi`, the path
weight `w` before the light multiply, and `Le = scene.environment().eval(si)`)
and the NeRF op's `ns_render_ray` (canonical `guide_o`, `guide_v`, `near`, and
the RGB returned by `pipeline.model.get_rgb_for_camera_ray_bundle`).  The
render produced 265,787 integrator paths and 266,256 op rays (`near = 0`;
`outside_only = False`, `skip_distance = 0`).

**Matching.**  The evaluator's `(p, wi)` are *world* coordinates; the emitter
converts them with `world2cam` before the op.  Reconstructing that conversion
and applying the op's `(x*2-1)*scene_scale` + `mi2gl_left` permutation matches
every path: **265,787 / 265,787, median 1.3e-7**.  (With the identity
transform 0 paths match.)

**The 112.8-class values are the network's own output.**  For the brightest
paths the op's network RGB equals the integrator's `Le` bit-for-bit:

| path | p (world) | wi (world) | w before light | Le (evaluator) | network RGB |
|---|---|---|---|---|---|
| 130967 | 1.1161, 0.0999, 0.4105 | 0.6982, -0.5079, -0.5045 | 1.0 | 139.197 / 146.540 / 52.790 | 139.197 / 146.540 / 52.790 |
| 130966 | 1.1161, 0.0999, 0.4106 | 0.6973, -0.5074, -0.5062 | 1.0 | 137.341 / 146.204 / 52.901 | identical |
| 129423 | 1.1162, 0.1000, 0.4107 | 0.6868, -0.5142, -0.5137 | 1.0 | 138.829 / 144.981 / 51.224 | identical |

`m_scale = 1.0`, `near = 0`, and the path weight is a separate factor (1.0 for
these background paths).  Nothing downstream of the network modifies the
value, so these are raw network radiance, not a compensated or MIS-weighted
quantity.  (The 112.8 of §2.79 is one sample of the same family; the
brightest path of this dump is 146.5.)

**Guiding weight is not the cause.**  The op receives per-path guiding weights
in [0, 1.4e-4] here, not 1; replaying with the weight forced to 1 gives
identical values.  `PathGuiding.train_primal` is the base-class no-op
(`path_guiding.py:65`), the vMF class does not override it, `guiding_weight`
never appears in `mitsuba_sdf.py`, and its only consumer is `train_primal`, so
it cannot change the returned RGB.

**Why the offline query gave 0.2.**  The environment is posed per camera:
`Rotater.apply_sdf_scene` sets `to_world = translate(0.5) rotate(y, angle)
translate(-0.5)`; view 19 reports `rot-map ... rot 270 -> train idx 135`, and
the op dump confirms `camera_idx = 135`.  The rotater also transforms the ray
bundle inside the model (`apply_frustums`).  Replaying the same world
`(p, wi)` in-process:

| environment pose | camera_idx | returned RGB |
|---|---|---|
| identity | 0 (loaded default) | 0.246 / 0.197 / 0.086 |
| identity | 135 | 1.486 / 1.354 / 0.320 |
| rotated (270 deg about y at 0.5) | 0 | 0.318 / 0.257 / 0.050 |
| **rotated** | **135** | **139.255 / 146.530 / 52.791** (dump: 139.197 / 146.540 / 52.790) |

Over 20,000 random dumped paths the rotated replay matches the render with
relL1 2.7e-4 (max abs 0.22).  The earlier 0.2 was the same emitter queried in
its default (identity) pose with the default camera index - a different pose of
a scene-NeRF light, not an adapter bug.

**Correction to §2.79.**  The statement that the emitter's eval is "coupled to
the guidance/compensation state" is wrong: the value is the network's raw
output.  The light-decomposition results that used the identity pose (§2.75)
remain valid as canonical-pose queries, but they must be labeled as such, and
any offline comparison against render-time per-path values must reproduce both
`to_world` and `camera_idx`.

### 2.81 Same-map zero-training replacement: native envmap vs GS

**Conventions first.**  Three equirectangular lookups are in play and they do
not all agree.  Mitsuba's stock `envmap` plugin, the authors'
`MyEnvironmentMapEmitter.eval` (`u = atan2(v.x,-v.z)/2pi`, `v = acos(v.y)/pi`,
`v = world2cam(-si.wi)`), and the GS shell builder
(`u = atan2(d.y,-d.x)`, `v = acos(d.z)` in the GL frame).  The builder matches
the authors' lookup under the pipeline's mi2gl permutation (shell-vs-sampler
corr **0.973**, relL1 0.156 at the same directions); the stock plugin sees the
same EXR rotated/flipped (best of 24 rotations x vertical flip: corr 0.998;
no yaw-only candidate exceeds 0.02).  The authors' relight scenes use the
stock plugin, so the two conventions coexist in the codebase.  All ray-level
numbers below use the authors' lookup, which is the shell's frame.

**Same-ray error (view 19, spp 1, seed 0; the 265,787 teacher paths; canonical
pose for all arms).**

| rays | n | map mean | GS mean | relL1 | corr |
|---|---|---|---|---|---|
| all | 265,787 | 0.2763 | 0.2420 | 0.180 | 0.841 |
| surface (p in bbox) | 35,947 | 0.379 | 0.328 | 0.247 | 0.839 |
| background | 229,840 | 0.260 | 0.229 | 0.165 | 0.942 |

**Denominators.**  Every `relL1` in this section is
`mean|a - b| / mean|a|` over the rays of the row, where `a` is the reference
column named in the comparison (`map` for map-vs-GS and teacher-vs-map,
`teacher` for teacher-vs-GS), and the mean is over colour channels.  The
surface-row pair is therefore 0.247 / 0.850 = 3.4x when both are normalised by
the map - it is not a 76% vs 25% of two different denominators.

Top-1%-bright rays: relL1 0.276 (14.5% of the absolute error).  GS/map mean
ratio 0.876 (0.95 opacity and the SH decode); peak 96.1 vs 97.0.  On the same
rays the teacher light vs the map is relL1 **2.28** (corr 0.066; surface 0.850
with corr 0.115, background 2.604 with corr 0.396), and teacher vs GS is 0.769
(corr 0.081).  The teacher light is ~3x brighter than the native map in the
mean and largely uncorrelated with it on surface rays.

**Render-time paths (with the per-view rotation; spp 1 dumps, identical paths
and weights for both arms).**  map 3.357 vs GS 2.955, ratio **0.880**; relL1
0.343 (surface 0.256 with corr 0.923; background 0.390 with corr 0.782);
bright-1% relL1 0.209, dark 0.386.

**Image level (view 19, spp 32, seed 0, linear foreground, fixed checkpoint).**

| arm | fg mean | fg MAE vs obs | linear PSNR |
|---|---|---|---|
| observation | 0.274 | - | - |
| teacher (pipeline default) | 0.290 | 0.247 | 21.28 |
| map, authors' lookup | 0.448 | 0.420 | 15.57 |
| map, stock envmap | 0.434 | 0.405 | 15.78 |
| GS from the same EXR | 0.680 | 0.671 | 12.09 |

map-vs-GS image MAE 0.310, corr 0.704.  Pixelwise, the shell is **dimmer** in
98% of foreground pixels (gs/map p10/p50/p90 = 0.82 / 0.86 / 0.91, matching the
per-path 0.88).  The image mean is lifted by a 511-pixel halo (**1.86%** of the
foreground) where the shell is brighter than the map: group mean GS 17.49 vs
map 2.94, max 79.9, carrying **87.4%** of the image error and contributing
0.326 to the 0.680 foreground mean.  The group mean is far below its maximum -
if all 511 pixels sat at 79 the contribution would be 1.58, larger than the
reported mean, which they do not.  The ten largest-error pixels (GS 77.9 vs
map 1.26 on average, 9.0% of the error share) are **background paths**, and
the ten brightest (GS 79.1, map 47.6) sit inside the window; the per-sample
attribution is §2.83.

**The dB chain.**  Teacher 21.28 dB -> native map 15.57 dB is **5.71 dB**;
native map -> same-map GS 12.09 dB is **3.48 dB**.  Both replacements degrade
the foreground image, so this zero-training forward **does not apportion the
frozen arm's 13.94 dB**: it separates the light-source term (teacher vs map,
0.85 relL1 on surface rays) from the representation term (map vs GS, 0.25) but
the image is additionally moved by the material, which was fitted under the
teacher light.  Both map conventions land within 0.2 dB of each other; both
are 5.5 dB below the teacher.

**Reading.**  The map-to-GS conversion error is 18% relL1 overall and 25% on
surface rays (corr 0.84-0.92), while the teacher light differs from the native
map by relL1 0.85 on the same surface rays.  A shell sampled from the native
map therefore represents the true light much more closely than a shell sampled
from the teacher represents that map: the frozen arm's 13.94 dB inherits the
teacher light's own deviation from the GT map.  This does not yet prove that a
map-sampled frozen arm closes the gap - the material is entangled with the
light it was optimized under (the map arm's image is 5.5 dB off the
observation, i.e. the observed images are not reproduced by the readable EXR
under the fitted material) - but it identifies the light source, not the GS
representation, as the dominant term.  The shell query's oblique-direction
fireflies are a second, separate defect.

### 2.82 Light-source audit of the 13.94 dB frozen arm

**The run.**  `outputs/synthetic/teapot-unirough-0.2_bedroom_v2_gs_frozen/
sdf-nerfacto/v1/config.yml`: `gs_env_checkpoint =
results/teapot_env_gs3.pt`, `max_num_iterations 2320`, `no_update_nerf true`,
`save_only_latest_checkpoint false`; the training log prints
`GS environment: 24000 Gaussians from ...teapot_env_gs3.pt`.

**What gs3 is.**  sha256 `cb70b198...9953c`, 24,000 Gaussians, radius 10,
scale 0.12586, meta source `emitter.eval (learned NeRF field, scene frame)`;
the build log (`tools/build_gs3.log`) reports field mean [0.702, 0.626, 0.276]
and max [0.8, 0.7, 0.3] - the field is nearly flat because it was sampled at
one position.  This is the **NeRF centre-sampled shell**.

**What it is not.**  The GT-map shell `teapot_env_gs.pt` (sha256
`27629b5a...ed4d5`, 18,432 Gaussians, source `..._rotated/env.exr`, scale
0.14362) had **no training result before §2.84**; it appeared only in the
forward comparisons of §2.81 and in the firefly replay.  `teapot_env_gs2.pt`
(built from `eval_spectrum`, sha256 `8281ba3d...4b2e`) was also never trained
on.  **Retraction:** any earlier statement attributing the 13.94 dB frozen
result to a GT-map shell is withdrawn; the audit above (config + log) shows it
is the NeRF centre-sampled shell `gs3`.

**Pose handling.**  The GS branch of the emitter applies the per-view
`world_transform` (`VonMisesFisherEmitter.eval`: `p = w2c(si.p)`,
`d = w2c(-si.wi)`), i.e. exactly the transform the NeRF light received in the
same run (the rotater's 270-degree pose for view 19).  Both shells were built
in the canonical scene frame, so the pose treatment is identical across the
two light sources.

**Consequence.**  The 13.94 dB result is the **NeRF-sampled shell** arm.  A
frozen run with `teapot_env_gs.pt` is a *new* arm (map-sampled shell) and is
named separately (`..._mappair_map` / `..._mappair_gsmap` for the 24-update
pair); repeating the 2320-step frozen protocol with gs3 would be a duplicate.

**Pipeline support.**  The native-map arm is now a config option,
`--pipeline.env-map-path <env.exr>` (mutually exclusive with
`gs-env-checkpoint`; ignored when an `emitter-xml-path` relight scene is set).
It reads the EXR with the authors' lookup in the emitter's per-view canonical
frame and was verified against the validated map render (spp 8 foreground mean
0.4489 vs 0.4480; the class-level patch and an equivalent lambda differ by
2e-6).

### 2.83 The view-19 firefly halo, sample by sample

**Method.**  The per-sample dump was extended to record, for every sample
entering a pixel: the film position, the sampling strategy (1 emitter, 3 BSDF,
4 background/miss), the path weight `w` before the light multiply, and the light
value `Le`.  The strategy is carried on a side channel, not as a film AOV: an
extra AOV perturbs this integrator's film accumulation (the map arm rendered
0.157 instead of 0.448, a uniform 0.35x, with the image pattern preserved).  Both arms rendered view 19 at spp 32, seed 0, with the per-view
rotation, with the dump restricted to 40 target pixels (the ten largest
`|GS-map|` pixels, the ten brightest, and 20 random members of the halo).
Paths and path weights are sampler-driven, so the two arms see the same
samples.

**Representative pixels (32 samples each).**

| pixel | strategies | w (both arms) | map Le | GS Le | sum w*Le/32 (map / GS) | image (map / GS) |
|---|---|---|---|---|---|---|
| (150,265) | all 4 | 1.0 | 1.07-1.08 | 79.5-80.7 (per channel ~96/96/48) | 1.06 / 80.68 | 1.06 / 79.94 |
| (149,263) | all 4 | 1.0 | 1.13-1.17 | 76.8-77.7 | 1.12 / 77.73 | 1.19 / 77.59 |
| (151,254) window | all 4 | 1.0 | 96.04 | 94.5 (1.6% dim) | 80.03 / 79.18 | 80.03 / 78.94 |

**Where the difference appears.**  Not in the weights (identical in every
sample), not in the accumulation (`sum w*Le/32` reconstructs the image within
~1%; the small residuals are the film filter mixing neighbouring pixels), and
not in the sampling strategy (all 32 samples are background paths through the
same directions).  The difference is the **GS query itself**: at the halo
directions the map is ~1.1-1.4 while the shell returns ~80 - the full window
radiance.  The shell's angular footprint (Gaussian scale / radius ~ 0.013 rad
~ 0.7 deg, with the sigma3 support) smears the window across the map's sharp
edge; the halo pixels lie within roughly one footprint of the window border.
The window-centre pixels are reproduced to 1-2%.

**Statistics of the halo (same non-negative linear luminance).**  511 pixels
(1.86% of the foreground), group mean GS 17.49 vs map 2.94, max 79.9; the
group carries 87.4% of the total `|GS-map|` image error and 0.326 of the 0.680
foreground mean.  The ten largest-error pixels (map 1.26, GS 77.9) carry 9.0%;
the ten brightest (map 47.6, GS 79.1) 3.8%.  The earlier "~2% of pixels at
~79" would have contributed 1.58 to the mean; the actual group mean is 17.5,
so the group and the extreme pixels must be reported separately.

**Consequence for the frozen arm.**  The halo is a resolution/representation
defect of the shell query (kernel width vs a sharp map edge), separate from the
per-path light error of §2.81.  It inflates the same-map GS image by ~0.23 in
the foreground mean and is the main pixel-level difference in this forward
comparison; it does not appear on teacher-sampled paths away from the window
edge (relL1 0.34 there).  A finer shell (smaller scale / more Gaussians) or a
sharper angular support is the direct fix; it is independent of the 24-update
material question.

**Delivery condition.**  Every per-path dump now writes `<prefix>_meta.json`
with the light's `to_world` matrix, `camera_idx` and `m_scale` (and the
Gaussian count when a GS light is active), so offline queries can reproduce
the render pose (§2.80).

### 2.84 24-update pair: native GT map vs same-map GS

**Protocol.**  Object, optimiser, data, masks and update budget are shared;
the two arms differ only in the environment light:

* `map` - the dataset's `env.exr` through `--pipeline.env-map-path`
  (authors' lookup, per-view pose; the light does not depend on position);
* `gsmap` - `teapot_env_gs.pt`, the shell built from the **same** EXR
  (18,432 Gaussians, radius 10).

Each arm does 24 Mitsuba updates, then the three-environment relight
evaluation (external ballroom/cathedral/lythwood maps, 128 spp).

**Independent-pretrain pair (first attempt, not shared init).**

| arm | lythwood | ballroom | cathedral | mean | rough (GT 0.2) | train wall |
|---|---|---|---|---|---|---|
| map | 19.663 | 22.101 | 20.963 | **20.909** | 0.4585 | 465 s |
| gsmap | 19.504 | 22.063 | 20.721 | **20.762** | 0.4416 | 712 s |

Both arms were pretrained separately; the step-2000 checkpoints differ
(tCNN weights max abs diff 10.5), so this pair is a consistency estimate only,
not a shared-init comparison.

**Shared-init pair (primary).**  One 2000-step pretrain
(`..._mappair_init`, `step-000001999.ckpt`, sha256
`1a63f5c386610feadb2722fe8c26ccdbb6af622efd713f4752d38785662677f2`); both arms
resume from exactly that file (`--load-dir`/`--load-step 1999`, optimiser
state included) and then run the 24 updates.

**Corrected evaluation.**  The first relight of the gsmap arm loaded the
shared `step-1999` checkpoint (the saved config's root `load_dir` still pointed
at the init directory), so those numbers measured the pre-update object; the
table below re-evaluates every arm from its **own** final checkpoint with the
same procedure (the `eval_config.yml` route clears `load_dir`/`load_step`).

| arm (light) | lythwood | ballroom | cathedral | mean | rough | albedo band | train wall |
|---|---|---|---|---|---|---|---|
| map (native env.exr) | 19.418 | 21.795 | 20.463 | **20.559** | 0.4561 | 0.669/0.645/0.371 | 326 s |
| gsmap (same-map shell) | 19.411 | 21.789 | 20.437 | **20.546** | 0.4449 | 0.702/0.685/0.439 | 830 s |
| nerf (default NeRF light) | **21.499** | **23.545** | **22.389** | **22.478** | 0.4407 | 0.707/0.678/0.418 | ~2900 s |

With the same init and the same 24 updates the two far-field
representations are **indistinguishable** (20.559 vs 20.546, delta 0.013 dB),
and both sit **1.92 dB below the NeRF light**.  The earlier +0.28 dB was the
stale-checkpoint artifact described above, not a representation advantage.
The NeRF arm costs ~2900 s (24 updates at ~120 s each), the far-field arms
326 s (map) and 830 s (shell).
The GS arm costs **2.5x** the per-update wall clock (830 s vs 326 s for 24
updates, ~35 vs ~14 s/step).  Roughness ends at 0.456 / 0.445 (errors 0.256 /
0.245); neither arm approaches GT 0.2 at 24 updates.

**The light-source effect.**  Under the same 24-update protocol the earlier
teacher-sampled shell (`teapot_env_gs3.pt`) reached 15.28 dB mean, while the
same-map shell reaches 20.55 dB - a **~5.3 dB** difference attributable to the
light source, not to the representation (both are far shells queried the same
way).  This is the paired-training counterpart of the ray-level reading in
§2.81 and of the 1.92 dB far-field-vs-NeRF gap above.

**Caveats.**  24 updates is a short budget (roughness is far from converged);
the relight environments are external maps, so the metric measures light
transfer, not the native bedroom view; and with the map light the light's own
gradient w.r.t. the ray geometry is zero (far-field assumption), whereas the
NeRF light carries a position-dependent gradient.

**Next.**  The full-budget native-map baseline (`..._mapbase`, 2320 steps,
script `teapot_map_baseline.sh`) is running; it measures the far-field light
assumption itself against the NeRF baseline (relight 28.876 / 29.276 / 29.147,
mean 29.100).

### 2.85 Full-budget native-map baseline: the far-field light assumption

**Protocol.**  Same 2320-step budget, data, optconfig, masks and one-GPU setup
as the NeRF baseline, with the environment light replaced by the dataset's own
`env.exr` (`--pipeline.env-map-path`); 2000 pretrain steps + 320 Mitsuba
updates; relight on the three external environments; mesh export for Chamfer.

**Results.**

| quantity | NeRF environment (baseline) | native env.exr (far-field) | difference |
|---|---|---|---|
| relight lythwood / ballroom / cathedral | 28.876 / 29.276 / 29.147 | 22.163 / 23.303 / 22.343 | -6.71 / -5.97 / -6.80 dB |
| relight mean | **29.100** | **22.603** | **-6.50 dB** |
| Chamfer mean_sq | 1.581e-5 | 4.252e-5 (A->G 4.92e-5, G->A 3.58e-5) | 2.7x worse |
| roughness (GT 0.2) | 0.2436 (err 0.044) | 0.3604 (err 0.160) | +0.117 |
| albedo band | 0.738 / 0.712 / 0.424 | 0.684 / 0.655 / 0.388 | darker |
| training wall clock | 51444 s (14.29 h) | **9138 s (2.54 h)** | 5.6x faster |

The mesh export logged a Dr.Jit variable-leak message at exit but wrote the
ply (396,403 vertices); the Chamfer above uses that mesh.  Novel-view
metric for this arm on the same 20-frame test split: **20.949 / 0.9483 /
0.0498** (§2.89).

**Light-and-pose definition for the 6.50 dB.**  The dataset carries 200 frames
with per-frame `rotation` in {0, 90, 180, 270} (50 each) and four HDR files
`env{,_90,_180,_270}.exr`.  The four files are the **same map**: best
horizontal shift 0 px, corr 1.0000, max abs difference 1.36 at a peak of 97.4
(sub-percent noise).  The per-view rotation is therefore applied by the
rotater, not baked into the files: `to_world = translate(0.5) ·
rotate(y, rotation) · translate(-0.5)`, set per camera on the environment (and
the sensor) in both baselines.  The map arm loads `env.exr` (1024x512,
mean 0.807/0.757/0.371, peak 97.4/97.4/48.7) and rotates it with the same
transform; the relight evaluation uses the same external maps
(lythwood/ballroom/cathedral, `mock_zero_rotation`) for both arms.  The
6.50 dB is therefore a light-representation difference under an identical pose,
mask and optimisation protocol.

**Reading.**  Under identical optimisation, replacing the NeRF environment
with a far-field HDR map of the same scene costs **6.5 dB of relight PSNR**,
2.7x of Chamfer, and moves roughness from 0.044 to 0.160 off the GT - while
being **5.6x faster** per training run because the light lookup bypasses the
NeRF op.  The relight environments are external maps in both arms, so the gap
measures light transfer learned under each training light, not the bedroom
view.  This is the quantity the paper's environment representation buys: a
spatially varying scene-NeRF light, not a far-field map.  For §2.81 it is a
**measured reference, not a proven ceiling**: the map-sampled shell reproduces
the far-field light to 18-25% on the same rays, so 22.60 dB is the level that
far-field arm reached under this protocol; other far-field GS constructions
(finer shells, spatially varying probes, learned from images) are not bounded
by it.

### 2.86 What the surface query position buys (zero-training, same teacher)

**Design.**  Views 19, 89, 179; the renderer's own surface paths; the same
frozen teacher, per-view pose, `camera_idx`, world directions and path
weights.  Two queries per path: the actual surface point (the renderer's
default) and the object centre (0.5, 0.5, 0.5 in the per-view canonical
frame); background paths (p outside the bbox) are left unchanged.  Image
metrics: foreground MAE against the observation and a fixed highlight mask
(teacher at spp 64, independent seed); path metrics: the weighted surface
contribution from spp-1 dumps.

| view | fg MAE surface / centre | fg mean s/c | highlight px | obs | teacher | centre | hl MAE t / c | surface sum wL s / c | weighted gain | per-path relL1 | corr | surface mean Le s / c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 19 | **0.247** / 0.451 | 0.289/0.555 | 275 | 0.19 | 6.03 | 6.04 | 5.84 / 5.85 | 6712 / 16767 | +1.50 | 1.86 | -0.02 | 0.29 / 0.71 |
| 89 | **0.559** / 0.614 | 1.019/0.385 | 367 | 1.69 | 2.61 | 0.49 | 1.50 / 1.37 | 34685 / 13423 | -0.61 | 0.99 | 0.24 | 22.92 / 0.61 |
| 179 | **0.208** / 0.318 | 0.336/0.454 | 335 | 1.06 | 2.01 | 0.50 | 1.30 / 0.58 | 12597 / 14601 | +0.16 | 1.00 | -0.02 | 11.92 / 0.72 |

**Reading.**  The surface origin improves the foreground MAE in **3/3 views**
(by 0.055-0.204); collapsing the query to the centre changes the shading by
relL1 0.99-1.86 per surface path with correlation <=0.24, and the weighted
total moves by -0.61 to +1.50.  The teacher's light at the surface points is
strongly position-dependent (mean `Le` 0.29-22.9 across views vs 0.61-0.72 at
the centre), so the position is not a small correction.  The highlight result
is mixed and does not follow the foreground: view 19 is unchanged (both ~6.0,
far above the 0.19 observation), while views 89/179 put the centre closer to
the observation because the surface light over-brightens those highlights
(2.6/2.0 vs 1.7/1.1).  The centre is therefore better only at the highlights
it dims, not in the foreground.

**Decision.**  The pre-registered condition for the spatial-representation
branch - the surface origin stably improves shading on the views - is met
(foreground criterion, 3/3).  This is a diagnostic of the teacher, not proof
that an image-fitted 3DGS emitter recovers the same variation; the branch is
tested by the image-fitted light experiment (§2.87).

**Correction (Round 3): observations were mismatched.**  This experiment
rendered *train* cameras 19/89/179 but loaded the observations from
`files[19]/[89]/[179]`, which are the *test* images 0019/0089/0179 (the correct
train files are 0021/0099/0199; the train list skips every tenth file).
`get_mi_sensor(train_cams, j)` also applies the eval-split rotation via
`_rot_index`, so for j >= 5 the rendered pose can be rotated relative to the
observation.  The image-domain numbers and the highlight comparison in this
section are therefore **invalid as measurements against the observation**; the
path-based findings (per-path relL1, weighted totals, mean `Le`) are unaffected.
The table must be re-run with the train file mapping and the train rotation
table before it is quoted.  The direction of the correction is visible in the
same-protocol re-run of the §2.88 queries (which shared the observation bug):
against correct images the init shell's foreground MAE dropped from 0.51 to
0.37 and the gain control's ranking reversed.

### 2.87 First-round image-fitted near-field emitter (24 fit + 24 joint updates)

**Light model.**  A near shell at radius 1.5 GL (4,608 Gaussians, scale 0.043,
**initialised from the GT map** and then **supervised by the training images**
("GT-map-initialised, training-image-supervised fit" - to be distinguished from
a future light built from training images only), per-Gaussian relative radiance
`r = r0 * exp(g)`; the shell lives outside the object bbox and gives real
parallax from surface points (~12 deg between the surface and the centre).
The light is fitted **from the training images only** (no teacher): the object
is frozen at the shared step-1999 init, the photometric loss drives `g`
(`GS_FIT_LIGHT=1`, `MI_FREEZE_OBJECT=1`, lr 0.02), 24 training views.

**Wall clock.**  Fit: **4722 s** (24 steps, ~3.3 min/step).  Joint 24 updates
with the fitted light: **4692 s**.  From the end of the shared pretrain the
GS path costs **9414 s (2.62 h)**, i.e. **3.25x** the NeRF same-stage arm
(~2900 s, 48 min); the NeRF column's "0" means *no extra light-fitting time*
only.

**Same-stage comparison (shared init, 24 updates, corrected evaluation).**

| light | relight mean | rough (GT 0.2) | albedo band | cost of the light |
|---|---|---|---|---|
| NeRF (default) | **22.478** | 0.4407 | 0.707/0.678/0.418 | 0 (inside the pretrain) |
| native map (far-field) | 20.559 | 0.4561 | 0.669/0.645/0.371 | none |
| same-map shell (far-field) | 20.546 | 0.4449 | 0.702/0.685/0.439 | none |
| **image-fitted near field** | **21.397** | 0.4389 | 0.702/0.683/0.461 | 4722 s fit + 4692 s joint |

The fitted light closes **0.84 dB of the 1.92 dB far-field-vs-NeRF gap**
(44%) at this stage, with roughness 0.4389 (error 0.239, the smallest of the
four).  The fitted radiance has a **per-Gaussian** median ratio 1.311 of the map
shell (p10 0.961, p90 1.465, mean 0.637 -> 0.763); this is not yet the light
the object receives - that requires the surface-path weighted integral, which
is measured in §2.88.

**Held-out light check (object frozen at step-1999, 5 test views, spp 8,
foreground MAE against the test observations).**  teacher **0.5090**,
native map **0.5284**, fitted light **0.5553**.  With the object fixed, the
fitted light explains held-out images **worse** than the map, so the +0.84 dB
relight gain is *not* explained by a better light fit: with 24 images and the
object frozen the fit is underdetermined.

**What the relight metric can and cannot see.**  The official relight PSNR
compares sRGB predictions with the GT inside the foreground mask and applies
no per-image exposure fitting
(`nerfstudio/models/nerfacto.py`, L464-519 of the authors' repository), so a
brightness/material compensation is **not** removed by the metric; the
brightness explanation therefore stays open and is tested directly in §2.88.

**Spatial check of the fitted light (surface vs centre on the §2.86 paths,
20,000 sampled paths per view).**

| view | fitted gain | fitted relL1 | fitted corr | fitted means s/c | teacher gain | teacher relL1 | teacher corr | teacher means s/c |
|---|---|---|---|---|---|---|---|---|
| 19 | +0.076 | 0.400 | 0.661 | 0.417 / 0.325 | +1.50 | 1.86 | -0.02 | 0.29 / 0.71 |
| 89 | +0.018 | 0.223 | 0.870 | 0.238 / 0.248 | -0.61 | 0.99 | 0.24 | 22.92 / 0.61 |
| 179 | +0.445 | 0.809 | 0.387 | 7.254 / 3.857 | +0.16 | 1.00 | -0.02 | 11.92 / 0.72 |

The fitted light has some position dependence (relL1 0.22-0.81), but its
surface and centre values are **positively correlated** (0.66-0.87) - it is
still a shell - whereas the teacher's surface light is essentially
uncorrelated with the centre (-0.02-0.24).  Its gains (+0.08 / +0.02 / +0.45)
do not match the teacher's (+1.50 / -0.61 / +0.16), and at view 89 the fitted
surface light is ~100x dimmer than the teacher's (0.24 vs 22.9).  The fit did
**not** recover the teacher's positional structure.

**Verdict.**  The branch produces a light that improves the 24-update relight
by 0.84 dB, but the held-out image check shows the fitted light is not a
better explanation of the data than the map, so the improvement cannot yet be
attributed to recovered spatial variation.  A first round with 24 images and
a frozen object is underdetermined; before scaling the spatial model the fit
needs (a) many more views/steps, (b) a held-out light criterion that isolates
the light from the material, and (c) the positional check above - which this
round fails.  The cost (as measured) is 4722 s of fitting on top of the joint
optimisation, against zero extra fitting for the map/shell arms.  The branch
therefore stays open but is not promoted on this evidence.

### 2.88 Zero-training controls: what the 4,722 s fit actually learned

**Design.**  Object frozen at the shared `step-1999`; near shell radius 1.5 GL,
4,608 Gaussians; the five held-out views (test split 0180-0184); render seeds
0 and 12345; fixed highlight mask from the teacher at spp 64 (seed 999).  Four
light queries: q1 = pre-fit shell at the surface point; q2 = pre-fit shell
with one global brightness gain estimated from five **training** views
(least squares on linear foreground); q3 = fitted shell at the surface point;
q4 = fitted shell with the surface origin moved to the object centre.

**Global gain (definition corrected in §2.95).**  `g = 0.251812` is the
pooled least-squares scalar on the **per-pixel mean RGB** (five training views,
effective spp 8, initial shell, fixed step-1999 object).  It is the optimum for
that linear proxy and explains why the q2 arm reduced linear foreground MAE;
it is **not** a physical lamp-strength estimate and is not optimal for the
official sRGB PSNR (which is measured below).  The estimate is sampling-
sensitive: at spp 64 the same frozen setup gives pooled mean-RGB LS 0.322377.

**Foreground MAE (mean of 5 views; per-view in brackets, seed 0).**

| query | seed 0 | seed 12345 | highlight MAE (s0 / s1) | fg mean |
|---|---|---|---|---|
| q1 init, surface | 0.5109 | 0.5101 | 6.53 / 6.55 | 0.353 |
| **q2 init + global gain** | **0.4183** | **0.4182** | **1.53 / 1.54** | 0.089 |
| q3 fitted, surface | 0.5553 | 0.5540 | 8.62 / 8.66 | 0.428 |
| q4 fitted, centre | 0.5607 | 0.5657 | 8.56 / 8.60 | 0.435 |

Paired differences (seed 0, per view 0180-0184): q2-q1 -0.122 / +0.034 /
-0.056 / -0.176 / -0.142 (**mean -0.093**, better in 4/5); q3-q1 +0.069 /
+0.005 / +0.024 / +0.083 / +0.040 (**mean +0.044**, worse in 5/5); q4-q3
-0.011 / +0.009 / +0.016 / +0.003 / +0.010 (mean +0.005).  Seed 12345 gives
-0.092 / +0.044 / +0.012 - the same ordering and magnitudes.

**Light the object receives (surface-path weighted integral on the same
held-out paths).**  fit/init = 1.210 / 1.222 / 1.108 / 1.222 / 1.148 (mean
1.18), i.e. the fit raised the received light by ~18%, **not** the 31% of the
per-Gaussian median.  The gain shell scales it by exactly 0.252.  The fitted
shell's centre/surface integral ratio is 0.75-1.17, so the query position
moves the integral but not in a way that helps the images.

**Reading.**  A **single global gain** beats the fitted light by 0.137 MAE
(0.418 vs 0.555) and the init by 0.093, on both seeds, in 4/5 views, and on
the highlight mask (1.53 vs 8.6).  This q2 result is for **linear foreground
MAE**, with `g=0.251812` selected by the spp-8 per-pixel mean-RGB LS proxy; it
does not imply that the official sRGB PSNR prefers this gain.  The fitted
light is **worse than not fitting** in all five views and raised the
surface-path integral to 1.18x.  The sign is now explained by the fit loss
(`relative_max_l1`) in §2.93; no background-only cause or gradient-sign bug is
supported.

**Correction (Round 3): the observation indexing above was wrong.**  The
dataparser's test split is every tenth image (0009, 0019, ...), not the last
five; `teapot_near_controls.py` loaded the observations as `files[180:184]`
(verified: the eval batch masks match `0009/0019/...` with IoU 0.9999 and
`0180/0181/0182` only with 0.60-0.73).  The script has been fixed to read the
eval dataset's own `image_filenames`; the gain `g=0.251812` itself was fitted
on the *training* images and is unchanged.  Re-running the same four queries with
the same protocol (spp 8, five held-out views, seeds 0/12345, highlight mask
from the init shell at spp 64, seed 999) gives:

| query | fg MAE seed 0 / 12345 (old, invalid) | fg MAE seed 0 / 12345 (corrected) | hl MAE corrected | fg mean corrected |
|---|---|---|---:|---:|
| q1 init, surface | 0.5109 / 0.5101 | **0.3704 / 0.3693** | 4.67 / 4.68 | 0.326 / 0.324 |
| q2 init + gain | 0.4183 / 0.4182 | 0.4404 / 0.4407 | **2.95 / 2.96** | 0.082 / 0.081 |
| q3 fitted, surface | 0.5553 / 0.5540 | 0.3858 / 0.3842 | 5.53 / 5.55 | 0.388 / 0.385 |
| q4 fitted, centre | 0.5607 / 0.5657 | 0.3967 / 0.3995 | 5.59 / 5.61 | 0.398 / 0.405 |

The corrected ordering is **q1 < q3 < q4 < q2** on linear foreground MAE: the
initial shell is best; the fitted light is +0.015 worse on both seeds; the
global gain is +0.070 worse overall (it darkens the foreground to mean 0.082)
although it is best on the highlight mask (2.95 vs 4.67/5.53).  The earlier
claims that the gain "beats the fitted light by 0.137" and "the init by 0.093"
are withdrawn; the fitted light remains worse than not fitting, but by 0.015
rather than 0.044.  The surface-vs-centre sign is unchanged (q4-q3 =
+0.011/+0.015).  Path-based light integrals are unaffected.

**Decision (pre-registered).**  The surface query beats the centre query only
marginally (corrected q4-q3 = +0.011/+0.015 MAE) and the gain's foreground cost
shows it is not a free control, so the spatial effect is **not** demonstrated to
help held-out shading.  The fit is not scaled; **+0.84 dB remains the gain of
this training path**, with its source not apportioned by this control.  The
initial-shell gain is metric- and spp-dependent; §2.95 separates the spp-8
linear-MAE control from the official sRGB-PSNR optimum.  The official
novel-view metric of the existing full-budget GT-map checkpoint is completed in
§2.89.


### 2.89 Complete Teapot task table and the protocol of the novel-view metric

**Protocol correction.**  The previously reported `30.779 / 0.9783 / 0.0122`
came from an `eval.py` run with `--eval-mode all`, which puts **all 200
frames** (train and test) in the evaluation split (the log caches 200 images
and the run renders 200 frames).  It is a dataset average, not a held-out
novel-view metric, and is kept only as a separate record.  The table below
uses the default 0.1 fraction split (180 train / 20 test, the same split the
training used), `--load-mask True --eval-use-mask True`.  Note (Round 3): the
NeRF column's novel values now come from its saved 256 spp + denoise EXRs
(official metric); the map column's 20.949 is a 64 spp eval.py record, so the
two novel columns are not settings-matched and no novel gap is quoted.

**Complete task comparison (2320 steps, one GPU, same data/optconfig).**

| task | NeRF emitter (complete, step-2319) | native GT envmap (step-2319) | gap |
|---|---|---|---|
| novel view, 20 test frames: PSNR | **29.7005** | **21.4754** | **+8.225 dB** |
| SSIM | **0.9823** | 0.9640 | +0.018 |
| LPIPS | **0.0218** | 0.0390 | -0.017 |
| relight PSNR (lyth/ball/cath mean) | **29.100** | 22.603 | **6.50 dB** |
| Chamfer mean_sq | **1.581e-5** | 4.252e-5 | 2.7x |
| roughness (GT 0.2) | 0.2436 | 0.3604 | +0.117 |
| training wall clock | 14.29 h | **2.54 h** | 5.6x faster |

**Correction (Round 3): the 21.753 novel row was the wrong checkpoint.**  The
`novel_metric20.json` value 21.753 / 0.9654 / 0.0379 belongs to
**step-000002010** of a different run (the file overwritten on Nov 15), not to
the complete Nov-13 run.  The complete run's relight metrics, 200-frame novel
record and 20 held-out EXRs all reference **step-2319**.  Applying the official
metric offline to those 256 spp + denoise EXRs gives the complete model's
20-frame novel view: **PSNR 29.7005, SSIM 0.9823, LPIPS 0.0218** (per-frame
table in §3.7).  The previous "NeRF vs GT map novel gap 0.80 dB" is therefore
**withdrawn**: it subtracted the other run's 21.753 from the map's 20.949.
The map's 20.949 is step-2319 at 64 spp (official eval, verified); the NeRF
complete model's 64-spp value cannot be re-evaluated because its checkpoint is
gone, and the 256-spp EXRs are not comparable to the map's 64-spp record.  A
unified NeRF-map novel comparison needs the map re-rendered at 256 spp +
denoise (its checkpoint exists; the render is queued) or the NeRF checkpoint
recovered.  The relight row (29.100 vs 22.603, **6.50 dB**) is unaffected: both
arms are at the same eval.py defaults and the same step-2319 checkpoints.

**Settings-matched novel result (Round 3).**  The map baseline's final
step-2319 checkpoint was re-rendered with the same 256 spp + denoise protocol
and scored with the same official foreground metric on the same 20 frames:
**PSNR 21.4754, SSIM 0.9640, LPIPS 0.0390** (per-frame in
`results/teapot_metric_lock/mapbase_spp256denoise/official.json`).  Against the
complete NeRF's **29.7005 / 0.9823 / 0.0218**, the Teapot novel-view advantage
is **+8.225 dB** - the paper's four-scene mean advantage is +8.29 dB.  The
relight advantage is +6.497 dB (29.0995 vs 22.603) against the paper's +6.67 dB.
Both of the paper's main advantages therefore appear on Teapot at nearly their
reported sizes (single scene vs four-scene mean caveat).

**Reading.**  On Teapot, the NeRF emitter's PSNR advantage over the native GT
envmap is **+8.23 dB** on held-out novel views and **+6.50 dB** under the
three-environment relight; the paper's four-scene means are +8.29 / +6.67 dB.
NeRF also obtains the lower geometry error, the better SSIM/LPIPS and the
roughness closer to the GT.  The absolute Teapot score 29.7005 dB should not be
compared directly with the paper's 30.70 dB four-scene mean; the advantage
over the native map is the comparable quantity.

**Short-training table stays separate** (24 updates from the shared
step-1999): NeRF 22.478, native map 20.559, same-map shell 20.546, image-
fitted near-field 21.397 dB (§2.84, §2.87, §2.88).


### 2.90 Short-training table on held-out novel views (24 updates, 20 frames, effective 64 spp)

**Protocol.**  The four shared-init 24-update checkpoints (§2.84/§2.87) are
evaluated on the same 20 test frames with the same metric function and mask,
at **effective 64 spp** (`--spp 16` x `primal_spp_mult 4`; the full-budget
table in §2.89 stays at the 512 spp default and is a separate result).  Every
frame writes its own metric JSON and a linear float prediction
(`novel_perframe64.json`, `novel_float64/<idx>_rgb.npy`) before the uint8
conversion, so the run is resumable and the metrics do not depend on PNG
quantisation.

| arm (light) | PSNR | SSIM | LPIPS | eval wall (20 frames) | query fallback | train+fit wall |
|---|---|---|---|---|---|---|
| NeRF | **22.264** | **0.9549** | **0.0453** | 394 s | - | ~2900 s |
| image-fitted near field | **20.092** | 0.9352 | 0.0765 | 2579 s (413 s after the §2.91 fix) | 89.0% (0% after the fix) | 4722 + 4692 s (1663 s after the fix) |
| native map | 18.566 | 0.9260 | 0.0883 | 106 s | - | 326 s |
| same-map shell | 18.243 | 0.9245 | 0.0904 | 192 s | 0% | 830 s |

**Paired per-frame results.**  gsfit - gsmap **+1.849 dB mean** (min +0.725,
max +3.645), **20/20 frames**; gsfit - map **+1.526 dB**, 20/20; gsmap - map
**-0.323 dB**, 5/20 (the far shell is slightly worse than the map on novel
views); NeRF - gsfit **+2.171 dB**, 20/20.

**Second-seed check (frames 1, 10, 20; seed 1).**  gsfit - gsmap deltas:
+1.662 / +3.465 / +1.871 dB at seed 0 and +1.461 / +3.519 / +1.738 dB at
seed 1 - the ordering and magnitude are stable (<0.2 dB change).

**Reading.**  The near-field emitter's ~0.85 dB relight advantage over the
far-field shell is **also observed on independent novel views**, and is larger
there (+1.85 dB, 20/20 frames, seed-stable).  It stays **2.17 dB below the
NeRF light** at this budget.  The absolute 64-spp numbers are ~2.4 dB below
the 512-spp full-budget rows (map 18.57 vs 20.95), so only the same-spp
paired differences are used.  The cost is visible: the near-field shell is
outside the angular index's working regime (**89% of rays fall back to
brute force**, versus 0% for the far shell), which makes its 20-frame
evaluation take 2579 s against 192/106/394 s for the other arms - the "faster"
goal is currently defeated by the query, not only by the fitting time.


### 2.91 Near-field query acceleration: diagnosis, fix, verification

**Trigger.**  The angular index bounds a Gaussian's angular reach by
`theta_i = asin((b + s_i)/R)`.  For the near shell (R = 1.5, cull radius
s ~ 0.1, origin bound 0.6) this gives `theta_max = 0.5077 rad`; the per-ray
conservative candidate count is mean 188.8, p99 212, max 215.  With
`candidate_k = 64` (the far-shell setting) 89.4% of rays satisfy `cnt > k` and
fall back to brute force: surface rays 16.3%, **background rays 100%** (their
origins sit at |p| ~ 0.49).  The origin bound itself is never exceeded
(max |p| 0.493 < 0.6), so the fallback is purely the candidate-count rule.
Raising k to 128/192 leaves 87% fallback; at 256 the fallback is 0%.

**Fix.**  (1) `AngularIndex` now computes `k_req`, the candidate count needed
for zero fallback at the origin bound; the pipeline sets
`candidate_k = min(k_bin, max(user_k, k_req))` (near shell: 297; far shell:
53, so it keeps 64).  (2) A correctness bug in `_query_chunk_gathered`: masked
out candidates kept finite hit distances when `t_near` was absent and could
win the nearest-hit sort at larger k; they are now set to +inf.  Brute force
remains the fallback branch.

**Correctness (same rays, same pose).**

| check | result |
|---|---|
| RGB, indexed(297) vs brute | relL1 2.1e-16, max 2.3e-13 |
| grad dL/do | relL1 1.0e-15, max 7.6e-14 |
| grad dL/dd | relL1 1.1e-15, max 1.1e-13 |
| grad dL/dsh | relL1 6.5e-16, max 1.3e-17 |
| 20-frame mean PSNR, 64 spp | **20.0923** (old: 20.0923; per-frame max diff 5.2e-5) |
| fallback rate | 89.0% -> **0%** |

**End-to-end (same checkpoint, camera, seed, effective 64 spp).**

| measurement | before | after | speed-up |
|---|---|---|---|
| one eval frame | 129 s | **20.4 s** | 6.3x |
| 20-frame eval | 2579 s | **413 s** | 6.2x |
| one joint training step | 195 s | **34.5 s** | 5.7x |
| one light-fit step | 197 s | **36.1 s** | 5.5x |
| peak memory (joint / fit) | - | 2.28 / 4.87 GB | - |

**Speed conclusion.**  Eval speed is now close to the NeRF arm (413 s vs
394 s, 1.05x).  The training stage is expected to be faster (36.1x24 + 34.5x24
~ 1693 s vs ~2900 s), but the full wall clock is still to be verified by a
complete rerun; both numbers cover only the post-pretrain stage, and the
project's end-to-end speed must include the shared pretrain.
The fallback overhead caused by candidate overflow has been eliminated
(89% -> 0%); whether the query is the remaining bottleneck at other settings
is untested.

**Remaining.**  `candidate_k = 297` is specific to this shell (R = 1.5,
sigma3 support, bound 0.6); a different near-field geometry recomputes it from
`k_req`.  If k_req approaches k_bin the index degenerates to brute force by
construction, which is where a true 3D/BVH acceleration would be needed next.


### 2.92 Full near-field rerun with the accelerated query (speed verification)

**Protocol.**  From the shared `step-1999` and its optimiser state: 24 light-fit
steps (near shell, object frozen, `GS_FIT_LIGHT=1`), then 24 joint updates with
the newly fitted light; then three-environment relight and the 20-frame /
effective-64-spp novel view.  Fresh experiment names (old artifacts untouched).

**Wall clock (process level, including loading).**

| stage | old implementation | accelerated | speed-up |
|---|---|---|---|
| light fit, 24 steps | 4722 s | **897 s** | 5.3x |
| joint, 24 updates | 4692 s | **837 s** | 5.6x |
| training subtotal | 9414 s | **1734 s (28.9 min)** | 5.4x |
| relights + 20-frame novel | 2579 s (+3 relights) | 552 s (138 s relights + 413 s novel) | - |
| total | ~12,100 s | **2286 s** | ~5.3x |

The training subtotal is now **1734 s vs ~2900 s for the NeRF same-stage arm**
(1.67x faster), measured rather than extrapolated.

**Quality of the accelerated run.**

| metric | near-field old | near-field fast | NeRF same stage |
|---|---|---|---|
| relight mean (lyth/ball/cath) | 21.397 | **21.073** (19.782 / 22.463 / 20.975) | 22.478 |
| novel view, 20 frames, 64 spp | 20.092 | **19.886** (ssim 0.9342, lpips 0.0780) | 22.264 |
| roughness (GT 0.2) | 0.4389 | 0.4409 | 0.4407 |
| albedo band | 0.702/0.683/0.461 | 0.702/0.684/0.461 | 0.707/0.678/0.418 |

The rerun reproduces the old path within 0.21-0.32 dB.  The fixed-ray RGB and
gradients agree to numerical precision and the fixed-checkpoint per-frame PSNR
differs by at most 5.2e-5 dB, so the retrained difference is consistent with
training variability; one rerun is not enough to attribute all of it to
nondeterminism.

**Statement.**  After the shared init, the near-field GS path is **faster than
the NeRF path** at this stage (28.9 min vs 48 min training; 38.1 min total
including the 20-frame eval and three relights) and its quality is still
**behind**: -1.41 dB on the three-environment relight and -2.38 dB on the
held-out novel view, with essentially equal roughness (0.441 vs 0.441).
Together with §2.91 this closes the speed verification; the remaining gap is
quality, and its first lever is the fit direction identified in §2.88 (the
per-Gaussian fit raises the object-received light to 1.18x while the
training-view global gain is 0.252 and the held-out error rises).


### 2.93 Brightness-gradient check at a=0 (why the fit brightened)

**Setup.**  Object frozen at the shared step-1999; light = the pre-fit near
shell (`teapot_env_gs_near4k.pt`); every Gaussian's radiance scaled by e^a.
Five training views, the authors' `relative_max_l1` (the fit's loss:
`l1(img*s, ref*s)` with `s = 1/(1e-3 + max(detach(img), ref))`), no foreground
mask (`--load-mask False`).  A positive dL/da means the loss wants the light
darker.

**Autodiff at a = 0** (per view; total = fg + bg exactly):

| view | total | fg | bg |
|---|---|---|---|
| 0 | -0.3749 | -0.0533 | -0.3216 |
| 1 | -0.3730 | -0.0414 | -0.3317 |
| 2 | -0.1488 | -0.0478 | -0.1010 |
| 3 | -0.2619 | -0.0616 | -0.2003 |
| 4 | -0.3256 | -0.0537 | -0.2719 |
| mean | **-0.2968** | **-0.0515** | -0.2453 |

**Sign check.**  Central difference with the weights frozen at a = 0:
-0.351 / -0.361 / -0.139 / -0.225 / -0.304, same sign as the autodiff in every
view; the rendered image is linear in e^a (max relative deviation 3e-7).  The
same-run magnitudes differ by 0.0-0.1% between the central difference and the
*image-linear* per-pixel derivative, but by **3-14%** between the central
difference and the op's accumulated autodiff total (the autodiff is larger in
magnitude).  The sign is established; the magnitude bias is not explained by
the kink and is left open.

**Which pixel weighting flips the direction (same pixels, same render).**

| group | relative_max_l1 (mean over views) | linear least squares (mean) |
|---|---|---|
| fg, under-predicted (P<GT) | -0.05998 (wants brighter) | -0.02985 |
| fg, over-predicted | +0.02896 | +0.26961 |
| fg total (sum of the two rows) | **-0.03102** | **+0.23976** |
| bg total (under + over) | -0.24519 | +26.85 (outlier-dominated) |

Recomputed from the same renders with the same elements, mask and full-image
denominator: the per-view sums average to the rows above (fg rm -0.03103,
LS +0.23976), so the two rows add exactly to the totals (the earlier
-0.033/+0.222 came from rounding large per-view LS values).  78-83% of
foreground elements are under-predicted.  The least-squares
weight |P-GT| is largest at the bright over-predicted pixels (the window and
highlight outliers), so LS wants the foreground darker; `relative_max_l1`'s
weight 1/max(P,GT) suppresses exactly those pixels and emphasises the dark
under-predicted ones, so the fit's loss wants the foreground **brighter**.
**The background is not the sole cause** - the foreground votes the same way
as the total under the fit's loss; a foreground mask alone would not flip the
direction.

**Reading.**  The fit did what its loss asked: at a = 0 the loss gradient is
negative for the foreground and the background alike, so it brightened the
light (the §2.88 fit raised the object-received light to 1.18x; the training
views' LS gain is 0.252).  The direction disagreement with the evaluation
criterion is a **pixel-weighting** effect of `relative_max_l1` vs the sRGB
foreground metric, not a background takeover and not a sign bug.  Consequences
for the next quality change: (a) a foreground mask in the fit is not the
lever; (b) the fit loss should be matched to the evaluation (fg sRGB L1/L2),
or the brightness scale should be fixed by the LS gain and only the angular
distribution fitted; (c) the frozen step-1999 material remains a confound in
any light fit.

**Open point.**  The autodiff foreground split (-0.052) is ~1.7x the analytic
per-pixel split (-0.031) on the same renders while the background parts agree;
both are negative and the autodiff split sums to the total exactly.  The
magnitude gap is not yet explained and would need a per-path comparison before
using the absolute value.


### 2.94 Zero-training gain sweep with the official sRGB PSNR

**Metric identity.**  For each prediction `P`, gain `g` is applied in linear
space, then the exact `NerfactoModel.get_image_metrics_and_images` path is used:
linear-to-sRGB, clamp prediction and GT to [0,1], apply the official foreground
mask, compute PSNR per frame, then average the 5 training-frame PSNRs (gain
selection) or the 20 held-out frame PSNRs.  The saved 64-spp linear floats are
used on the held-out side.  This is a zero-training evaluation, not an exposure
fit inside eval.

| gain | 5 train frames (official PSNR) | 20 held-out frames (official PSNR) |
|---:|---:|---:|
| 0.252 (linear-LS gain from §2.88) | 10.831 | 10.828 |
| 1.000 (unmodified fitted light) | 20.752 | **19.886** |
| **1.060 (training-selected)** | **20.823** | 19.881 |
| 1.020 (held-out oracle, reference only) | - | **19.902** |

The gain selected on the five training views (**1.06**) generalises: held-out
PSNR is **19.881**, only 0.005 dB below g=1 (19.886); the held-out sweep's
oracle maximum is g=1.02 / 19.902.  Thus the earlier linear-LS gain g=0.252
is not the official sRGB-PSNR optimum - it loses ~9.1 dB on the same frozen
checkpoint - and it is not the right intervention for the image-fitted light.
The fitted light is already near the optimal global brightness for this
checkpoint; its held-out deficit cannot be fixed by a global rescale.

**Per-frame paired differences (20 held-out frames, official PSNR).**

| test image_idx | g=1.06 minus g=1.00 | g=0.252 minus g=1.00 |
|---:|---:|---:|
| 0 | +0.101 | -9.982 |
| 1 | -0.323 | -8.194 |
| 2 | +0.004 | -6.177 |
| 3 | +0.227 | -11.758 |
| 4 | +0.084 | -7.481 |
| 5 | +0.177 | -8.146 |
| 6 | +0.030 | -8.896 |
| 7 | -0.249 | -11.129 |
| 8 | +0.229 | -8.623 |
| 9 | -0.439 | -12.952 |
| 10 | +0.082 | -7.498 |
| 11 | +0.276 | -8.862 |
| 12 | -0.335 | -9.253 |
| 13 | +0.090 | -9.121 |
| 14 | -0.017 | -9.124 |
| 15 | +0.027 | -8.138 |
| 16 | +0.179 | -7.381 |
| 17 | -0.155 | -8.936 |
| 18 | -0.089 | -11.176 |
| 19 | +0.006 | -8.079 |

The training-selected g improves **12/20** test frames and worsens 8/20; the
per-frame changes range -0.439 to +0.276 dB.  The 0.252 gain worsens all 20
frames.  The held-out oracle g=1.02 improves mean PSNR by just +0.016 dB over
g=1.00, so the fitted checkpoint's official-metric brightness is effectively
already optimal; the strong g=0.252 preference was specific to linear least
squares, not the official PSNR.

**Consequence.**  The table in §2.88 remains valid: a single gain did improve
the *pre-fit map shell* against the frozen object (that arm's initial shell was
~4x too bright for that object), while g=0.252 was the linear-MSE optimum.
For the *fitted shell*, however, g=1 is already correct under the official
metric.  The fitted-light failure is therefore in its per-Gaussian angular /
spatial updates, not a global brightness level.  A next run should hold the
global scale near 1 and change the fit objective/weights or add an explicit
gain prior, rather than applying 0.252 to the fitted shell.


### 2.95 Initial near shell: Q1 gain sweep at the frozen step-1999 object

**Protocol.**  This is the Q1 arm of the requested follow-up: the same frozen
step-1999 object/material and the initial near shell (4,608 Gaussians,
R=1.5, GT-map initialisation), rendered at effective **8 spp** (spp=8,
primal_spp_mult=1), seed 0, on the same five training and twenty held-out
views.  The original §2.88 scalar uses exactly this state, five views, mask,
and seed.  The separate Q1 performance table in §2.90 uses effective **64 spp**
(spp=16 x primal_spp_mult=4); do not mix gains across those sampling budgets.
The official PSNR uses `NerfactoModel.get_image_metrics_and_images` (HDR
linear-to-sRGB, clamp prediction/GT, foreground mask, per-frame PSNR averaged).
Gains are applied linearly to every Gaussian's emitted radiance.

**Gain definitions and results at both sampling budgets.**  `g_q288` is the
pooled per-pixel mean-RGB LS scalar used by §2.88; `g_RGB-LS` is pooled least
squares over all RGB components; `g_sRGB` is the official PSNR-maximising gain
on the five training frames.  The test-set maximiser is shown only as an oracle
reference.

| effective spp | g_q288 (mean-RGB LS) | pooled RGB LS | official g_sRGB train | train PSNR at g_sRGB | test oracle g | test PSNR at g_sRGB | test PSNR at g=1 | test PSNR at g=0.252 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | **0.251812** | 0.260259 | **1.700** | 17.296 | 1.770 | 16.322 | 14.043 | 8.446 |
| 64 | 0.322377 | **0.333093** | **1.555** | 18.939 | 1.550 | 17.935 | 16.039 | 9.133 |

At spp 8, g_q288 reproduces §2.88's `0.2518` exactly (within 1e-5); at spp
64 the same frozen setup gives 0.3224.  This is **sampling sensitivity of the
high-variance linear LS statistic**, not a checkpoint/mask change: training
view 2's share of the LS denominator rises from 63% at spp8 to 79% at spp64
because the shell produces a large bright outlier there.  Both g_q288 and the
RGB LS estimates are far from the official sRGB-PSNR optimum (~1.55-1.70).

**Held-out paired view results (official per-frame PSNR).**

| effective spp | gain vs g=1 | mean delta | views improved |
|---:|---:|---:|---:|
| 8 | g=1.700 | **+2.279 dB** | **20/20** |
| 8 | g=0.2518 | -5.597 dB | 0/20 |
| 64 | g=1.555 | **+1.896 dB** | **20/20** |
| 64 | g=0.252 | -6.906 dB | 0/20 |

The official-PSNR gain selected from training transfers to all 20 test frames
at both spp.  The held-out oracle peaks at g=1.77 (spp8) and g=1.55 (spp64),
so the training-selected scale is close to the test optimum.  The linear-MSE
scalar from §2.88 is **not** the right scale for official PSNR; its q2
improvement was on linear foreground MAE under a different measurement.

**Decision.**  The remaining zero-training gap is closed: for the initial
shell, brightness calibration alone improves held-out official PSNR by
1.90-2.28 dB, with a training-selected gain that generalises to all 20 views.
The fitted shell (§2.94) is a distinct checkpoint/state: its official optimum
is g≈1.06 and nearly flat around one; do not transfer gains between initial
and fitted shells.  A future angular-distribution fit should either freeze its
global scale near the official optimum or include a gain prior, and report the
linear-MAE and official-sRGB criteria separately.


### 2.96 Frozen brightness calibration: g=1 vs g=1.555, each 24 joint updates

**Protocol.**  Same `step-1999` object and optimizer state; identical initial
near shell geometry (centres/scales/quats/opacities bit-identical, same 4,608
Gaussians and radius 1.5); only the shell's initial emitted radiance differs:
`g=1` versus a uniform per-Gaussian radiance multiplier `g=1.555` (min/max
actual ratio 1.5543/1.5594, mean 1.5550).  Both brightnesses are frozen during
training; each arm receives the same 24 Mitsuba updates, same seed/protocol,
then official three-map relighting and 20-frame effective-64-spp novel eval.
The selected g=1.555 was the training-view official-PSNR optimum for the
initial shell in §2.95.

| metric | g=1 | g=1.555 | paired difference |
|---|---:|---:|---:|
| relight lythwood | 19.521 | 19.619 | +0.098 |
| relight ballroom | 21.683 | 20.408 | -1.275 |
| relight cathedral | 20.348 | 20.025 | -0.324 |
| **relight mean** | **20.518** | **20.017** | **-0.500 dB** |
| novel view PSNR (20 frames, 64 spp) | 19.668 | **20.427** | **+0.760 dB** |
| SSIM | 0.9338 | **0.9351** | +0.0013 |
| LPIPS (lower better) | 0.0759 | **0.0736** | -0.0024 |
| roughness (GT 0.2) | 0.4376 | 0.4516 | +0.0140 |
| albedo band | 0.747/0.738/0.481 | 0.579/0.561/0.319 | darker |
| full train + all eval wall | 1409 s | 1411 s | +2 s |

**Reading.**  The training-selected frozen global scale **does improve the
held-out novel views** (+0.76 dB PSNR, 18/20 frames better; SSIM and LPIPS also
move in the good direction) but **reduces mean relighting by 0.50 dB**
(ballroom -1.28 dB, cathedral -0.32 dB, lythwood +0.10 dB).  It therefore
recovers some captured-light appearance, but does not improve transfer to
new illumination.  The material shifts darker to compensate for the brighter
fixed shell.  This separates the effects: global brightness accounts for a
large part of the novel-view gain, while the spatially varying light is still
needed for relighting; this two-arm check does not yet quantify how much of
the remaining +0.84 dB near-field relight gain is angular/spatial structure.

**Decision.**  Keep `g=1` for the relighting path.  For the captured-light
novel-view task, brightness calibration is a useful, fast control (+0.76 dB
with no extra fitting cost, and this checkpoint's total wall is unchanged to
within 2 s); do not present it as a cross-lighting improvement.  The next
separating test, if needed, is to compare the g=1.555 shell against the
per-Gaussian fitted shell at matched received-light scale before attributing
the latter's relight advantage to spatial structure.


### 2.97 Brightness-matched fitted shell: does the per-Gaussian fit's relight gain survive?

**Calibration.**  Frozen `step-1999` object; the five **training** views; the
renderer's own surface paths (177,702 paths, path weights carry visibility and
the material/BSDF factor).  Weighted mean incident RGB:

| light | R | G | B |
|---|---:|---:|---:|
| per-Gaussian fitted shell (pre-joint `teapot_gs_light_fit_fast.pt`) | 0.72170 | 0.67154 | 0.24154 |
| g=1.555 control shell | 0.91439 | 0.85097 | 0.40315 |
| per-channel scale (g1555 / fit) | **1.26700** | **1.26718** | **1.66907** |

The unweighted means give the same ratios (1.250 / 1.249 / 1.646).  The
fitted shell is dimmer than the g=1.555 control by ~21% in R/G and ~40% in B,
consistent with the fit having raised the initial shell's received light to
1.18x while g=1.555 is 1.555x (1.555/1.267 ~ 1.23).  The fitted shell is
scaled per channel (`teapot_gs_light_fit_fast_scaled.pt`), frozen, and trained
for 24 joint updates from the same `step-1999` init and protocol as the other
arms.

**Common-relight result (three environments, primary criterion).**

| arm | lythwood | ballroom | cathedral | **relight mean** | novel PSNR (64 spp) | roughness |
|---|---:|---:|---:|---:|---:|---:|
| initial shell, g=1 | 19.521 | 21.683 | 20.348 | **20.518** | 19.668 | 0.4376 |
| initial shell, g=1.555 | 19.619 | 20.408 | 20.025 | 20.017 | **20.427** | 0.4516 |
| fitted shell, uncalibrated (§2.92 accelerated rerun) | 19.782 | 22.463 | 20.975 | **21.073** | 19.886 | 0.4409 |
| **fitted shell, matched to g=1.555 mean incident RGB** | 18.808 | 19.780 | 19.428 | **19.339** | 20.111 | 0.5063 |

The brightness-matched fitted shell is **0.678 dB below** the g=1.555 control
on the common relight (-0.81 / -0.63 / -0.60 dB per environment) and
**1.734 dB below its own uncalibrated version** (21.073 -> 19.339), while its
novel view (20.111) sits between the two initial-shell arms.  Its material is
the darkest of the four (albedo 0.572 / 0.554 / 0.303), consistent with the
strongest bright/blue training light.  Note the scope of the match: the
calibrated fitted shell and the g=1.555 control share the same weighted mean
incident RGB only on the five training views and their 177,702 surface paths;
their angular/positional distributions still differ.  The scaling raised the
fitted shell's blue channel relative to its own uncalibrated version, but it
is still dimmer than g=1.555 in blue at the uncalibrated point and is matched
to it after scaling.

**Reading.**  (The uncalibrated fitted row above uses the §2.92 accelerated
rerun checkpoint and metrics, 19.782/22.463/20.975, mean 21.073; §2.87's
earlier run of the same protocol reported 20.229/22.619/21.342, mean 21.397.
Both are the same fitted-shell path at different training nondeterminism; the
matched comparison below uses the accelerated rerun.)  Once the fitted shell
is forced to deliver the same average incident RGB as the g=1.555 control on
the training surfaces, its relight advantage disappears and reverses.  The earlier +1.056 dB over g=1.555 was
therefore **not** angular or positional structure; it was tied to the fitted
light's dimmer (and much less blue) global level, which the material
compensated for.  The fit's directional distribution, equalised on average
brightness, is 0.6-0.8 dB worse than the map shell's on the common relight.
The official relight metric has no exposure normalisation, so an arm can
benefit from a fortuitous global scale; this result is the clearest
demonstration of that sensitivity in the Teapot series.

**Decision.**  Downgrade the attribution of the per-Gaussian fit's relight
gain: the measured benefit in this protocol is a global brightness/colour
calibration effect, not evidence for useful spatial/directional light
structure.  Future quality work should not assume the fit learned spatial
structure; if spatial modelling is pursued, its evaluation must equalise the
average incident light (as done here) or normalise exposure in the metric.


### 2.98 Completing the scale x distribution grid (2 x 2, common relight)

**Design.**  All four arms start from the same `step-1999` object/optimizer,
have identical shell geometry (4,608 Gaussians, R=1.5), and differ only in the
frozen light's (i) per-channel overall scale and (ii) angular/positional
distribution.  Two scales: the fitted shell's native weighted-mean incident
RGB (R/G/B 0.7217/0.6715/0.2415) and the g=1.555 control's
(0.9144/0.8510/0.4031).  Two distributions: the initial map shell and the
per-Gaussian fitted shell.  Each arm runs 24 joint updates then the official
three-environment relight and the 20-frame, effective-64-spp novel view.
The missing cell is the initial shell scaled per channel by
**1.227308 / 1.227137 / 0.931658** (= 1.555 divided by the fitted-to-g1555
ratios); its weighted mean incident RGB on the same 177,702 training paths is
exactly the fitted shell's (verified to <1e-6, linearity).

| training-start mean incident RGB | initial-shell distribution | fitted distribution |
|---|---:|---:|
| fitted-shell native scale | **20.611 dB** (this arm) | **21.073 dB** (§2.92) |
| g=1.555 control scale | **20.017 dB** (§2.96) | **19.339 dB** (§2.97) |

**Two orderings (both exact, both sum to 1.056 dB).**  Changing the mean
incident RGB flips the sign of the distribution effect, so a percentage
attribution is only meaningful for a stated order:

| route from the g=1.555 initial shell to the fitted shell at its native scale | step 1 | step 2 | total |
|---|---:|---:|---:|
| scale first, then distribution | +0.594 (20.017 -> 20.611) | +0.462 (20.611 -> 21.073) | +1.056 |
| distribution first, then scale | **-0.678** (20.017 -> 19.339) | +1.734 (19.339 -> 21.073) | +1.056 |

The stable statement is therefore per scale: **at the fitted native scale the
fitted distribution adds +0.462 dB; at the g=1.555 scale it subtracts 0.678
dB** - a 1.140 dB swing.  Any future study of the distribution must state the
scale at which the comparison is made.

**Engineering reference points.**  Relative to the g=1 initial shell, the
three per-channel gains raise the held-out novel view by **+0.803 dB**
(19.668 -> 20.471) and the common relight by only **+0.093 dB**
(20.518 -> 20.611); relative to the scalar g=1.555 control they add only
**+0.044 dB** on the novel view (20.427 -> 20.471).  The 20.471 dB novel result
is the highest measured among the four GS arms, but three-channel calibration
does not yet show a meaningful advantage over a single scalar for that task.
The NeRF same-stage novel view remains **22.264 dB**.

**Novel views (20 frames, 64 spp).**

| training-start mean incident RGB | initial-shell distribution | fitted distribution |
|---|---:|---:|
| fitted-shell native scale | **20.471 dB** (ssim 0.9366, lpips 0.0722, rough 0.4329) | 19.886 dB |
| g=1.555 control scale | 20.427 dB | 20.111 dB |

**Reading.**  In the scale-then-distribution order the three global
per-channel gains absorb 0.594 of the 1.056 dB; the remainder (0.462 dB) needs
the fitted angular/positional distribution *at that scale*.  In the reverse
order the distribution first costs 0.678 dB and the scale change then adds
1.734 dB.  Neither order assigns a scale-free share to the distribution.
The effect of the distribution is not scale-invariant: at the g=1.555 scale
the fitted distribution is 0.678 dB **worse** than the initial distribution,
while at the fitted scale it is 0.462 dB **better**.  That sign flip is the
clearest evidence that, in this protocol, the light's distribution and its
overall level interact through the material compensation; a one-number
brightness calibration is therefore not sufficient to reproduce the fitted
result, and the fitted advantage cannot be assigned to distribution alone.
For the captured-light novel view the initial distribution at the fitted
scale is the best measured configuration (20.471 dB, above both the fitted
arm and the g=1.555 control), so the fitted distribution is not needed there.

**Decision.**  The fitted shell's native-scale relight (21.073 dB) remains the
best relight result, but 0.594 dB of its lead over the g=1.555 control is
global-scale, and its distribution contributes only at its own scale.  If the
distribution is pursued further, the next measurement should locate *where* it
helps (surface positions / incident directions) at the fitted scale, and any
evaluation must equalise the mean incident light.  The three gains used here
were derived by inverting the fitted shell; estimating them directly from the
training images remains untested.


### 2.99 Independently estimated three-channel gains: a cheap baseline, and its limit

**Estimation (training images only, no per-Gaussian fit).**  Frozen step-1999
object, pre-fit near shell (GT-map initialised), five training views at
effective 64 spp; three positive per-channel gains maximise the official
foreground sRGB PSNR (`NerfactoModel.get_image_metrics_and_images`) by
coordinate descent from the scalar optimum.  Cost: **prediction renders 98.9 s
+ solve 12.1 s = 110.9 s** (against 897 s for the per-Gaussian fit).

| gain set | zero-training official PSNR, 5 train | 20 held-out |
|---|---:|---:|
| g=1 | 16.680 | 16.039 |
| scalar 1.555 (best scalar) | 18.939 | 17.935 |
| inverted fit-matched [1.227, 1.227, 0.932] | 18.293 | 17.473 |
| **independently solved [1.825, 1.765, 0.960]** | **20.323** | **19.189** |

The solved gains lift the held-out image fit of the frozen step-1999 object by
**+1.25 dB** over the best scalar.  Their path-weighted mean incident RGB on
the training surfaces is **[1.073, 0.966, 0.249]** - the brightest R/G and the
dimmest B of all arms (fitted [0.722, 0.672, 0.242], g=1.555 [0.914, 0.851,
0.403]).

**Joint 24-update arm (frozen light).**

| arm | light cost | relight lyth/ball/cath | relight mean | novel PSNR (64 spp) | roughness | albedo band |
|---|---:|---|---:|---:|---:|---|
| g=1 initial shell | 0 | 19.521 / 21.683 / 20.348 | 20.518 | 19.668 | 0.4376 | 0.747/0.738/0.481 |
| scalar g=1.555 | selection | 19.619 / 20.408 / 20.025 | 20.017 | 20.427 | 0.4516 | 0.579/0.561/0.319 |
| per-Gaussian fit | 897 s | 19.782 / 22.463 / 20.975 | **21.073** | 19.886 | 0.4409 | 0.702/0.683/0.461 |
| initial shell at fit scale (inverted gains) | requires the fit | 19.506 / 21.713 / 20.615 | 20.611 | **20.471** | 0.4329 | 0.708/0.690/0.517 |
| **independent 3-channel gains** | **111 s** | 17.606 / 18.212 / 18.302 | **18.040** | 20.147 | 0.4390 | 0.492/0.493/0.507 |

**Reading.**  The independent gain solve improves the frozen object's image
fit but **does not transfer to the joint path**: after the 24 object updates
the arm is the **worst relight of all measured** (18.040 dB; -2.57 vs the
inverted-gain arm, -1.977 (~1.98) vs the scalar) and its novel view (20.147)
falls below both the scalar (20.427) and the inverted-gain arm (20.471).  The
reason is visible in the light itself: maximising the frozen-object PSNR
pushes the gains to a very R/G-bright, relatively B-dim light - versus the
fitted shell its path-weighted mean incident R/G are about **49% / 44%
higher** and B about **3% higher**, so R/G are enhanced much more than B and
B's share of the total falls (mean incident RGB 1.073/0.966/0.249 versus
0.722/0.672/0.242).  The jointly trained material compensates with lower R/G
albedo and a relatively higher B share (albedo 0.492/0.493/0.507, the only arm
with B above R/G), which the external relight maps penalise heavily.

**Conclusion for the cheap baseline.**  Replacing the 897 s per-Gaussian fit
with a 111 s gain solve does not, at this protocol, reproduce the fitted
light's performance: the fitted arm retains +3.033 dB relight over the cheap
baseline.  Of that gap, only the part attributable to the distribution is
bounded by the equal-scale comparison of §2.98: at the fitted shell's native
scale, the measured distribution advantage is **0.462 dB**, so at most that
much of the 3.033 dB can be assigned to direction/position structure; the
remainder is light level and material interaction.  The inverted (fit-derived) three-channel gains work much better than
the independent ones (20.611 relight, 20.471 novel), but they are derived from
the fit and are not an independent baseline.  A gain target estimated on the
*frozen* object is the wrong target once the material adapts; closing this
would require iterating the gain estimate with a few joint updates (material
feedback), which is a new experiment rather than a calibration detail.


### 2.100 Second training seed: the distribution effect at the fitted scale

**Design.**  Fixed lights, both at the fitted shell's native weighted-mean
incident RGB (initial distribution `teapot_env_gs_near4k_fitscale.pt` vs the
per-Gaussian fitted shell `teapot_gs_light_fit_fast.pt`), same `step-1999`
object/optimizer, second training seed (`--machine.seed 43`, experiment suffix
`_s43`), 24 joint updates, same relight and novel evaluation.  The seed-42
pair is §2.98.

| pair | arm | relight lyth/ball/cath | relight mean | novel PSNR |
|---|---|---|---:|---:|
| seed 42 | initial distribution | 19.506 / 21.713 / 20.615 | 20.611 | 20.471 |
| seed 42 | fitted distribution | 19.782 / 22.463 / 20.975 | 21.073 | 19.886 |
| **seed 42 delta (initial - fitted)** | | | **-0.462** | +0.585 |
| seed 43 | initial distribution | 19.215 / 21.646 / 20.792 | 20.551 | 20.082 |
| seed 43 | fitted distribution | 19.858 / 22.588 / 21.408 | 21.285 | 20.052 |
| **seed 43 delta (initial - fitted)** | | | **-0.734** | +0.030 |

**Reproducibility.**  Across the two seeds each arm moves by at most 0.21 dB
(fitted 21.073 -> 21.285; initial 20.611 -> 20.551), while the paired
distribution effect is -0.462 and -0.734 dB: the same sign, both larger than
the observed run spread, mean **-0.598 dB**.  The common-relight advantage of
the fitted distribution at its native scale **replicates**.  The novel-view
difference does not: +0.585 dB (18/20 frames) in seed 42 versus +0.030 dB
(12/20) in seed 43.

**Decision.**  Per the pre-registered rule, the relight effect reproduced, so
localising *where* the fitted distribution helps (surface positions, incident
directions) is warranted; it should use these equal-scale lights and the
three-environment relight as endpoint.  The effect is modest (~0.6 dB, two
seeds) and the material-compensation confound is not removed, so the
localisation should report per-surface/per-direction contributions rather than
assume a cause.  For the captured-light novel view the two distributions are
not separated (seed 43 +0.03 dB, 12/20), so no novel-view claim follows.

## Round 3 — §3.1 depth-localised background light

### 3.1 Depth check: can background emitters be placed at measured depths?

**Question (pre-registered).**  Build light A at a fixed radius and light B by
moving only those Gaussians that training images localise with multi-view
parallax support and a held-out-view reprojection check.  Record the
localisable count, depth range, reprojection error and build wall clock; if no
reliable depth exists, record that.  Then compare A and B forward with the
frozen step-1999 object, two render seeds and effective 64 spp, raw and with
B's training-surface-path mean incident RGB matched to A's.

**Image bookkeeping (fixed this round).**  The dataparser's test split is
every tenth image (0009, 0019, ... 0199), so the training file list skips those
files; frame `j` must be read from
`train_dataset._dataparser_outputs.image_filenames[j]`, not from the sorted
directory listing.  Earlier custom scripts that read `files[180:]` or
`files[v]` with v ≥ 9 compared renders against the wrong images (the official
`eval.py` numbers are unaffected because they go through the eval dataloader).
All §3.1 numbers below use the corrected mapping and were re-derived from it.
The affected §2 scripts have been re-run or marked: the §2.88 near-control
table is corrected in place (the gain's apparent 0.137-MAE advantage reverses:
with correct observations the init shell is best at 0.370, the fitted light
0.386, the gain 0.440 on linear foreground MAE, while the gain remains best on
the highlight mask at 2.95), and §2.86 is marked as requiring the same re-run.
The path-based and official-metric tables are unaffected.

**The background is not at infinity.**  Photometric plane sweep on same-rotation
training pairs (every background pixel of the reference projected along its ray
into the second view; Pearson correlation of log luminance versus depth):

| pair | rot | best z along ray (GL) | corr at best | corr at 0.3/0.5/0.8/1.2/2.0/4.0 | same-direction (infinity) |
|---|---|---:|---:|---|---:|
| 0-4 | 0 | 0.85 | 0.893 | 0.07 / 0.20 / 0.83 / 0.46 / 0.19 / 0.28 | 0.161 |
| 14-24 | 0 | 1.43 | 0.899 | -0.01 / 0.19 / 0.69 / 0.71 / - / - | - |
| 24-34 | 0 | 1.00 | 0.930 | 0.51 / 0.13 / 0.48 / - / - / - | - |
| 14-34 | 0 | 1.12 | 0.969 | 0.01 / 0.44 / 0.69 / 0.93 / 0.87 / 0.72 | 0.470 |
| 50-80 | 90 | 1.00 | 0.984 | 0.11 / 0.51 / 0.54 / 0.75 / 0.28 / 0.37 | 0.472 |
| 90-120 | 180 | 0.80 | 0.551 | - / -0.40 / 0.55 / - / - / - | - |
| 140-170 | 270 | 1.75 | 0.865 | -0.11 / 0.10 / 0.53 / 0.76 / 0.83 / 0.67 | 0.462 |

Every usable pair peaks at a finite depth with correlation 0.55-0.98, while the
same-direction (infinite-depth) hypothesis gives 0.16-0.47.  The background
therefore carries real parallax.

**Emitter localisation with held-out reprojection validation.**  Bright
background components (>60, peak >= 75, not touching the frame edge) are the
ceiling lamp: 261 components over 80 of the 180 training frames.  All cross-view
ray pairs within a light-rotation group are intersected; intersections with a
ray miss < 0.03 GL are clustered (radius 0.06).  A cluster is accepted only if
it reprojects on held-out frames of the same group to within 15 px of a detected
bright component on at least 4 frames and at least 30% of the frames in which it
is visible (not occluded by the teapot).

| rotation group | frames | components | tight pairs (miss<0.03) | clusters | accepted |
|---|---:|---:|---:|---:|---:|
| 0 | 45 | 56 | 378 | 33 | 11 |
| 90 | 45 | 60 | 480 | 44 | 19 |
| 180 | 45 | 81 | 798 | 44 | 17 |
| 270 | 45 | 64 | 525 | 48 | 21 |
| **total** | 180 | 261 | 2,181 | 169 | **68** |

After merging centres within 0.05 GL across groups, 39 distinct emitters
remain.  Requiring support >= 8 frames, median reprojection <= 8 px and
presence in >= 2 rotation groups leaves **7 validated emitters**, independently
recovered in the different groups' frame sets:

| P (GL) | depth from teapot | support | median reprojection (px) | groups |
|---|---:|---:|---:|---|
| (0.433, 0.319, 0.347) | 0.640 | 19 | 0.7 | 0/90/180/270 |
| (0.312, 0.435, 0.343) | 0.636 | 18 | 1.7 | 0/90/180/270 |
| (0.546, 0.431, 0.348) | 0.778 | 16 | 3.5 | 0/90/180/270 |
| (0.434, 0.558, 0.355) | 0.791 | 15 | 6.5 | 0/90/180/270 |
| (0.374, 0.487, 0.355) | 0.709 | 12 | 4.2 | 0/90/270 |
| (0.609, 0.475, 0.391) | 0.866 | 12 | 5.3 | 0/90/180/270 |
| (0.687, 0.453, 0.404) | 0.917 | 9 | 6.5 | 90/270 |

The seven points lie close to a horizontal plane (z = 0.347-0.404) at 0.64-0.92
GL from the teapot centre - the ceiling lamp fixture.  The full accepted set
(68 localisations, including weaker clusters) spans 0.48-2.22 GL (median 0.85),
with median reprojection 12.5 px; it is recorded in
`results/background_depth/depth_check.json` but only the 7 strict emitters are
used.

**Light B construction.**  A = the fixed-radius near shell (r = 1.5 GL, 4,608
Gaussians, GT-map radiance, no per-Gaussian fit).  B keeps all 4,608 Gaussians,
their radiance, opacity and orientations, and moves only the lamp Gaussians
(radiance luminance > 20: **16 Gaussians**, 41.5% of the shell's summed DC
radiance) to the measured depths along their own directions; each scale is
multiplied by d/1.5 so the initial angular size from the reference point is
identical to A's.  Depth assignment is frame-robust: the shell lamp patch and
the validated emitters are standardised in their own tangent-plane principal
axes, and each moved Gaussian takes the depth of the nearest validated emitter
(mean assignment distance 0.038 in those units).  Moved depths: 0.636-0.917,
median 0.778.  Build wall clock **17.6 s** (shell edit + training-path incident
RGB matching); the depth detection and localisation itself took 0.6 s and 4.3 s.
Matching B's per-channel radiance to A's training surface-path weighted mean
incident RGB (177,702 paths, five training views) gives scales
**[0.9967, 0.9962, 0.9958]** - B is already within 0.4% of A, because the
angular-size matching deliberately preserves the lamp's solid angle from the
reference point.  Weighted mean incident RGB A = [0.5880, 0.5472, 0.2593],
B = [0.5900, 0.5493, 0.2604].



### 3.1 Correction: the first B build moved the wrong Gaussians

The first build wrote the 16 moved centres and scales to rows 0-15 instead of
the lamp rows (`c2[i]`/`s2[i]` instead of `c2[k]`/`s2[k]`).  The first A/B table
of this section was therefore computed with a light whose first 16 (ordinary,
dim) Gaussians had been moved to the lamp depths, i.e. effectively unchanged;
those numbers are withdrawn.  The **0019 check below exposed the bug** (the A
and B projected centres were identical).  B was rebuilt
(`results/teapot_gs_near4k_depthB.pt`, verified: exactly the 16 lamp rows
differ, norms 0.636-0.917, scales 0.0183-0.0263) and all numbers below are
from the corrected B.  The depth table itself is unaffected.

### 3.1 Low-cost check on view 0019: does B line up with the lamp?

View 0019 (eval file 0019.exr, eval-local index 1) has 2,930 observed bright
lamp pixels.  Quantities below are on the lamp-region background direct paths
(strategy 4, one path per pixel, 240,625 total; 2,930 in the lamp region).

| quantity | A | B |
|---|---:|---:|
| fraction of lamp-region paths hitting the 16 Gaussians | 0.640 | **0.991** |
| share of lamp-region background radiance carried by the 16 | 0.9699 | 0.9917 |
| projected centres inside the image | 8 / 16 | **16 / 16** |
| projected centres on the observed lamp | 2 / 16 | **9 / 16** |
| median distance of a centre to the observed lamp | 6.5 px | **0.0 px** |
| mean distance | 9.7 px | 8.7 px |

The seven validated emitter points project 7/7 (5 on the lamp, median distance
0 px, mean 4.8 px).  On the same paths, moving the 16 Gaussians changes the
lamp-region total radiance by **+92.1%**.  The full-shell marginal contribution
`L_full - L_zero` (the 16 opacities set to zero) rises by **+96.4%**
(ratio 1.9641), exactly equal to `1.921 x 0.9917 / 0.9699`.  The previously
reported **+29.4%** is a different quantity and its denominator is now explicit:
it is `sum_p w_p L_subset_B / sum_p w_p L_subset_A - 1` on the **same 2,930
paths** with the A dump's weights (w = 1), where `L_subset` is the query of the
16 Gaussians **alone** and non-hit paths contribute zero.  It is not a mean over
each arm's hit paths: restricted to each arm's own hits the per-path weighted
mean is A 37.40, B 31.21 (**-16.6%**) because B's footprint covers 99.1% of the
paths (A 64.0%) at a lower per-path radiance.  The lamp-region background HDR MAE
drops from 57.83 to 41.79 at 0019 (observation mean 75.6; rendered lamp mean
18.5 -> 35.5) and from 72.70 to 22.62 at 0039 (observation 73.7; 1.04 -> 54.2).
The overlay is `results/teapot_0019_lamp/overlay_0019.png` (observed lamp
orange, 7 emitters green, A centres blue, B centres red with footprint
circles).  So the depth correction **does** improve the lamp's geometric
localisation; the rendered lamp is still under-bright (35.5 and 54.2 vs 75.6
and 73.7), but much closer.

### 3.1 A/B forward table (frozen step-1999 object, corrected B)

Protocol: five held-out views (test files 0009/0019/0029/0039/0049), render
seeds 0 and 12345, effective 64 spp, masks and the official sRGB PSNR
(`NerfactoModel.get_image_metrics_and_images`, `eval_use_mask=True`) as usual;
the highlight mask is fixed from the A arm at spp 64, seed 999 (99th percentile
of the foreground luminance).  B/raw carries the measured depths and the A
radiance; B/matched multiplies B's per-channel radiance by
[0.9967, 0.9962, 0.9958] so its training surface-path weighted mean incident
RGB equals A's.

**Per-view table (seed 0 / seed 12345; bg = background HDR MAE, fg = official
sRGB PSNR, hl = highlight MAE, fgMAE = linear foreground MAE).**

| view | arm | bg 0 / 12345 | fg PSNR 0 / 12345 | hl 0 / 12345 | fgMAE 0 / 12345 |
|---|---|---:|---:|---:|---:|
| 0009 | A | 0.0861 / 0.0861 | 14.489 / 14.427 | 1.136 / 1.127 | 0.4370 / 0.4420 |
| 0009 | B | 0.0861 / 0.0861 | 15.424 / 15.328 | 0.963 / 0.966 | 0.3855 / 0.3887 |
| 0009 | Bm | 0.0866 / 0.0866 | 15.406 / 15.311 | 0.965 / 0.968 | 0.3862 / 0.3894 |
| 0019 | A | 1.4033 / 1.4034 | 18.751 / 18.726 | 3.897 / 3.858 | 0.1465 / 0.1463 |
| 0019 | B | 1.6124 / 1.6125 | 18.822 / 18.792 | 3.727 / 3.586 | 0.1431 / 0.1420 |
| 0019 | Bm | 1.6108 / 1.6109 | 18.799 / 18.769 | 3.731 / 3.590 | 0.1433 / 0.1423 |
| 0029 | A | 0.0657 / 0.0657 | 14.500 / 14.469 | 1.630 / 1.650 | 0.2730 / 0.2746 |
| 0029 | B | 0.0657 / 0.0657 | 14.614 / 14.614 | 1.541 / 1.546 | 0.2641 / 0.2639 |
| 0029 | Bm | 0.0660 / 0.0659 | 14.599 / 14.599 | 1.544 / 1.549 | 0.2647 / 0.2645 |
| 0039 | A | 0.7337 / 0.7335 | 17.554 / 17.560 | 13.929 / 13.898 | 0.2783 / 0.2778 |
| 0039 | B | 0.2215 / 0.2214 | 17.571 / 17.572 | 4.544 / 4.530 | 0.1893 / 0.1893 |
| 0039 | Bm | 0.2210 / 0.2209 | 17.539 / 17.540 | 4.523 / 4.510 | 0.1893 / 0.1893 |
| 0049 | A | 0.0642 / 0.0642 | 15.025 / 15.050 | 1.559 / 1.532 | 0.3158 / 0.3144 |
| 0049 | B | 0.0642 / 0.0642 | 15.225 / 15.184 | 1.530 / 1.439 | 0.3070 / 0.3062 |
| 0049 | Bm | 0.0644 / 0.0644 | 15.203 / 15.162 | 1.532 / 1.442 | 0.3077 / 0.3069 |
| **mean** | **A** | **0.4706 / 0.4706** | **16.064 / 16.046** | **4.430 / 4.413** | **0.2901 / 0.2910** |
| **mean** | **B** | **0.4100 / 0.4100** | **16.331 / 16.298** | **2.461 / 2.413** | **0.2578 / 0.2580** |
| **mean** | **Bm** | **0.4098 / 0.4098** | **16.309 / 16.276** | **2.459 / 2.412** | **0.2582 / 0.2585** |

**Paired differences (mean over the five views).**  B-A: bg MAE
**-0.0606/-0.0606**, fg PSNR **+0.2676/+0.2516 dB**, highlight MAE
**-1.9692/-1.9994**, fg MAE -0.0323/-0.0330.  Bm-A: bg -0.0609/-0.0608,
fg PSNR **+0.2456/+0.2297 dB**, highlight MAE -1.9711/-2.0011, fg MAE
-0.0319/-0.0326.  Raw B improves the foreground PSNR in **5/5 views on both
seeds** (+0.93/+0.90 at 0009, +0.07/+0.07 at 0019, +0.11/+0.14 at 0029,
+0.02/+0.01 at 0039, +0.20/+0.13 at 0049).  The matched arm Bm improves
**4/5**: it drops by -0.015/-0.020 dB at 0039 (otherwise +0.92/+0.88,
+0.05/+0.04, +0.10/+0.13, +0.18/+0.11).  Background: 0039 improves
(-0.512), 0019 worsens (+0.209), 0009/0029/0049 unchanged, mean **-0.061**.

**What the moved Gaussians contribute to the teapot shading.**  On the 177,702
training surface paths the 16 moved Gaussians account for **27.8% / 29.9% /
31.5% of the path-weighted incident RGB**; moving them to the measured depths
raises that incident RGB by **+0.33% / +0.38% / +0.43%** (A =
[0.5880, 0.5472, 0.2593], B = [0.5900, 0.5493, 0.2604]).  The held-out image change is
concentrated on the teapot (per-pixel |A-B| at 0009: mean 0.019, max 2.26,
19,981 px above 0.01) and at the lamp (0019: mean 1.494, max 80.3, 16,612 px
above 0.01); the highlight MAE roughly halves.

**Decision (pre-registered, re-evaluated with the corrected B).**  The
pre-registered condition **is met**: the background error drops on average
(-0.061, 4/5 views neutral or better), and the matched foreground PSNR improves
on **both seeds in 4/5 views** (+0.246/+0.230 dB mean; 0039 -0.015/-0.020 dB),
with the highlight MAE down ~2.0.  The raw-B row is 5/5; the matched arm's one
regression is smaller than the seed spread, and the stated criterion (multiple
views) still holds.  The 24-update paired training (A = fixed-radius shell, B =
depth-localised shell, same frozen step-1999 object and protocol) is therefore
the indicated next step.  It was not started in this round because the user's
instruction to skip it was based on the withdrawn (wrong-B) numbers.

**Artefacts.**  `experiments/background_depth_localize.py` ->
`results/background_depth/depth_check.json` (plane sweep + localisation table);
`experiments/teapot_depth_build.py` -> `results/teapot_depth_build/build.json`,
`results/teapot_gs_near4k_depthB.pt`, `results/teapot_gs_near4k_depthB_matched.pt`;
`experiments/teapot_depth_forward.py` ->
`results/teapot_depth_forward/depth_forward.json` (per-view floats saved);
`experiments/teapot_depth_contribution.py` ->
`results/teapot_depth_contribution/contribution.json`.

### 3.2 Ballroom dual-seed paired error maps (initial vs fitted distribution)

**Why ballroom.**  The fitted distribution leads the equal-scale initial
distribution on the ballroom relight by +0.750 dB (seed 42) and +0.942 dB
(seed 43), the largest and most reproducible of the three environments.

**Float groups.**  The four ballroom predictions were re-rendered with the same
evaluation protocol (20 relight frames, effective 64 spp, official mask and
sRGB PSNR).  They reproduce the §2.100 values exactly:

| arm | experiment | ballroom PSNR |
|---|---|---:|
| initial, seed 42 | `brightcal_initscale` | 21.7126 |
| fitted, seed 42 | `mappair_shared_gsfit_fast` | 22.4628 |
| initial, seed 43 | `brightcal_initscale_s43` | 21.6457 |
| fitted, seed 43 | `brightcal_fitraw_s43` | 22.5881 |
| **fitted − initial** | | **+0.7502 / +0.9425** |

Official per-frame PSNRs (fit − init): seed 42 +1.639 / +1.489 / -0.142 /
+0.543 / +0.348 / +0.680 / -0.735 / -0.202 / +1.523 / +1.545 / +0.700 /
+1.202 / +1.113 / +1.169 / +0.550 / -0.105 / -0.304 / +0.707 / +1.328 /
+1.957 (15/20 positive); seed 43 +1.981 / +1.155 / +0.368 / +1.089 / +0.326
/ +1.546 / +0.126 / +0.451 / +1.787 / +0.742 / +1.234 / +0.609 / +1.102 /
+1.481 / +1.174 / +0.187 / +0.098 / +0.797 / +1.934 / +0.663 (20/20
positive).  A sRGB per-pixel recomputation reproduces the mean deltas to
0.008 / 0.025 dB (absolute PSNR 0.1 dB lower because the recomputation reads
the EXR rather than the dataloader tensor).

**Paired error maps.**  For every foreground pixel the script computes the
sRGB squared error of both arms (the official `linear_to_srgb` and GT clamp)
and the difference `init − fitted`; one shared colour scale is used for all
views and both seeds (`|diff|` p99 = 0.0546).  Outputs in
`results/ballroom_maps/maps/`: `pair_0000..0019.png` (seed 42 | seed 43 per
view), `mean_diff_42.png`, `mean_diff_43.png`, `agreement.png` (red = both
seeds improve, blue = both degrade).

**Do the two seeds point to the same region?**  Mostly no:

| statistic | value |
|---|---:|
| per-frame pixel correlation of the two diff maps | 0.09-0.45, mean **0.112** |
| mean-map correlation across seeds | **0.194** |
| both-improved pixels | 49.3% of foreground |
| both-degraded pixels | 13.0% |
| both-improved, above the joint 75th percentile | 5.4% (6,650 px), 414 components, largest 734 px |
| largest strong component | bbox (221,285,45,34), centroid (240,297) |
| both-degraded, above the joint 10th percentile | 1.25%, 173 components |

The improvement is **broad and diffuse** - almost half the foreground improves
under both seeds - but its *magnitude* is not spatially reproducible
(correlation 0.19), and the strongly improved pixels fragment into hundreds of
components.  The seeds do not identify a common teapot region.  Per the
pre-registered rule, the incident-direction follow-up (lythwood/cathedral
cross-check and the captured-light path decomposition) is therefore **not
triggered**; the ~0.60 dB overall relight benefit stands, and the local
attribution is closed.

**Artefacts.**  `experiments/ballroom_error_maps.py` ->
`results/ballroom_maps/maps/summary.json`, `pair_*.png`, `mean_diff_*.png`,
`agreement.png`, `agreement_stats.json`; float predictions in
`results/ballroom_maps/{init,fit}_s{42,43}/float/`.



### 3.3 Paired 24-update training: fixed-radius shell (A) vs depth-localised matched shell (Bm)

**Question.**  With the object's mean incident RGB matched at the start, does
moving the lamp Gaussians to their measured depths make the learned teapot
relight better under the three held-out environment maps?

**Inputs (locked before launch, `results/teapot_depth_pair/input_lock.json`).**
A = `teapot_env_gs_near4k_g1.pt` (fixed radius 1.5, g = 1; tensor-identical to
`teapot_env_gs_near4k.pt` within float32).  Bm =
`teapot_gs_near4k_depthB_matched.pt` (corrected depth shell, whole-shell
radiance scaled by [0.9967, 0.9962, 0.9958]).  Assertions pass: centres and
scales differ **exactly** at the 16 lamp rows (973, 981, 1015, 1028, 1036, 1062,
1070, 1083, 1117, 1125, 1172, 1214, 1261, 1303, 1316, 1358), quaternions and
opacities are equal, and the median radiance ratio equals the coefficients.
SHA256: A_g1 `ab3feb46...`, Bm `d2667b36...`, step-1999
`1a63f5c3...` (180,149,287 B).  Provenance kept on both arms: **radiance from
the captured GT map (no per-Gaussian fit); Bm's depths alone from the training
images** (7 validated emitters, 0.636-0.917 GL).

**Protocol.**  Same step-1999 object and optimizer state, seed 42, 24 updates,
lights frozen, SDF + base colour + roughness updated as in the original
protocol (opt config `principled-12-relativemaxl1-hqq-unirough`, camera order,
sampling and loss unchanged).  The A arm is the §2.96 `brightcal_g1` run; its
config was re-checked (seed 42, load step 1999, same opt config, 24 updates,
final checkpoint step-2023 sha `8a21e7f5...`), and its g = 1 shell is identical
to A, so its metrics are reused.  Depth localisation/build cost (separate):
detection 0.6 s, localisation 4.3 s, shell B + matching 17.6 s.

**Main table (seed 42, official relight PSNR).**

| environment | A | Bm | **Bm - A** |
|---|---:|---:|---:|
| lythwood | 19.521 | 20.981 | **+1.460** |
| ballroom | 21.683 | 22.348 | **+0.664** |
| cathedral_prerotate | 20.348 | 21.249 | **+0.900** |
| **three-environment mean** | **20.518** | **21.526** | **+1.008** |

**Secondary (seed 42).**

| metric | A | Bm | delta |
|---|---:|---:|---:|
| novel, 20 frames, effective 64 spp | 19.668 | 21.056 | +1.389 |
| roughness (GT 0.2) | 0.4376 | 0.4348 | -0.0028 |
| base-colour band mean (R/G/B) | 0.7471 / 0.7377 / 0.4812 | 0.7531 / 0.7439 / 0.4673 | +0.0060 / +0.0062 / -0.0139 |
| train wall clock | - | 849 s | |
| total wall clock (train + 3 relight + novel) | - | 1,401 s | |

NeRF same-stage references must be read per task (§2.89): the three-environment
relight mean is **22.478 dB** and the 20-frame novel view at 64 spp is
**22.264 dB**.

| same-stage task | seed | A | Bm | Bm - A | NeRF | Bm - NeRF |
|---|---|---:|---:|---:|---:|---:|
| three-environment relight mean | 42 | 20.518 | 21.526 | +1.008 | 22.478 | **0.952** |
| three-environment relight mean | 43 | 20.894 | 21.478 | +0.584 | 22.478 | **1.000** |
| 20-frame novel view, 64 spp | 42 | 19.668 | 21.056 | +1.389 | 22.264 | **1.208** |
| 20-frame novel view, 64 spp | 43 | 20.307 | 20.865 | +0.557 | 22.264 | **1.399** |

The depth correction closes 51% / 37% of the A-to-NeRF relight gap and
53% / 29% of the novel-view gap (seeds 42 / 43).  (An earlier sentence attached
22.478 to the novel view; that was a column mix-up.)

**Seed 43 replication (both arms re-run in the same session, same protocol).**

| environment | A | Bm | **Bm - A** |
|---|---:|---:|---:|
| lythwood | 19.842 | 20.336 | **+0.493** |
| ballroom | 21.928 | 22.440 | **+0.512** |
| cathedral_prerotate | 20.912 | 21.658 | **+0.746** |
| **three-environment mean** | **20.894** | **21.478** | **+0.584** |

Secondary (seed 43): novel 20 frames at 64 spp 20.307 -> 20.865 (+0.557);
roughness 0.4365 -> 0.4316 (-0.0049); base-colour band mean
0.7454/0.7353/0.4808 -> 0.7516/0.7412/0.4715 (+0.0062/+0.0059/-0.0093); wall
clock A 1,399 s total, Bm 836 s train / 1,390 s total.

**Outcome (pre-registered).**  The seed-43 relight mean is positive (+0.584) and
all three environments improve, so the condition is met on both seeds.  **Bm is
the Teapot short-training baseline; the depth-localisation benefit reproduces
on two training seeds** (relight means +1.008 and +0.584 dB; all three
environments positive on both; novel view +1.389 and +0.557 dB).  The size of
the effect is seed-dependent (the two seeds' A arms differ by 0.38 dB); the sign
and the environment ordering are stable.  Roughness moves by <0.005 in both
seeds, so the gain is not attributable to a single material parameter at this
budget.

**Artefacts.**  `experiments/teapot_depth_pair_lock.py` ->
`results/teapot_depth_pair/input_lock.json`; `experiments/teapot_depth_pair_report.py`
-> `results/teapot_depth_pair/pair_report.json` and `pair_report_s43.json`; arms
`outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_{g1,depthBm}`
(with `_s43` for the replication); run logs
`tools/brightcal_depthBm_run.log`, `tools/brightcal_seed43_pair_run.log`.

### 3.4 Light radiance from the training images alone (fixed Bm geometry)

**What is and is not still GT.**  The Bm *geometry* (including which 16
Gaussians sit at measured depths) was derived with GT-map luminance > 20 for the
lamp selection and depth localisation; Bm's matching coefficients also used GT
radiance.  This arm reuses that geometry and replaces the **radiance** entirely
by a fit to the training images' background pixels.  Its exact name is "fixed
Bm geometry, training-background estimated radiance".  A fully observation-only
geometry (image-detected lamp points plus a predetermined shell grid) is a
further step and is not claimed here.

**Linear model and validation.**  For every training background direct path the
renderer's query is linear in the per-Gaussian DC emission:
`L_r = sum_j W_rj e_j`, `W_rj = beta_j alpha_j` (actual angular-index candidate
set, hit ordering, transmittance, opacity, max_depth = 2) and
`e_j = 0.5 + C0 sh_j`, clamped at 0.  Before solving, a known non-negative DC
vector was fed through the same rays: the linear prediction reproduced
`query_indexed` (i.e. `emitter.eval`) with **0.0 relative error** on three
views.  The initial 1% discrepancy was exactly the emission clamp
`max(0.5 + C0 sh, 0)`, which is inactive for the estimated `e >= 0`.

**Data and observations.**  All 180 training views, **40,988,704** background
rays (every background pixel; foreground mask excluded), training rotations
from the train table.  **All 4,608 Gaussians are observed**; per-Gaussian
observed-view counts: median 73, p10 55, p90 90; unobserved 0 (the
pre-registered rule would have set unobserved Gaussians to zero).

**Solve.**  Non-negative least squares per channel, FISTA, 20,000 iterations,
ridge 4.4e-5, Lipschitz 9.27e3.  Emission statistics: median
[0.413, 0.360, 0.175], p90 [1.07, 1.01, 0.51], max [153.6, 153.6, 76.8] (RGB).

**Timing (light acquisition).**  Dump + observations 120 s, weight construction
74 s, solve 72 s -> **266 s** for the radiance estimate.  Geometry is reused
(historical construction 22.5 s: detection 0.6 + localisation 4.3 + shell build
and matching 17.6).  The estimator never reads `env.exr`; the GT map enters only
through the reused geometry.

**Held-out background check (5 test views, spp 64, seed 0; frozen step-1999
object, background HDR MAE).**

| view | lamp pixels | lamp GT-Bm / estimated | rest GT-Bm / estimated | all GT-Bm / estimated |
|---|---:|---|---|---|
| 0009 | 0 | - | 0.087 / 0.065 | 0.087 / 0.065 |
| 0019 | 2,930 | 41.90 / 41.14 | 1.102 / **0.543** | 1.611 / **1.050** |
| 0029 | 0 | - | 0.066 / 0.069 | 0.066 / 0.069 |
| 0039 | 348 | 22.78 / 23.42 | 0.186 / 0.371 | 0.221 / 0.406 |
| 0049 | 0 | - | 0.064 / 0.068 | 0.064 / 0.068 |

The image-estimated light reproduces the camera-visible background better than
the GT pano on the view with the largest lamp region (0019, rest 1.10 -> 0.54;
lamp 41.9 -> 41.1) and about equally on the small regions; at 0039 the GT
background is closer (rest 0.19 vs 0.37).  The lamp region itself is similarly
under-rendered by both lights.

**Training and three-way comparison (seed 42, 24 updates from step-1999,
official protocol, absolute exposure kept).**

| arm | lythwood | ballroom | cathedral | relight mean | novel 64 spp | light acquisition | train wall | train+eval | with geometry |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GT-radiance Bm | 20.981 | 22.348 | 21.249 | 21.526 | 21.056 | 22.5 s (geometry) | 849 s | 1,401 s | ~1,424 s |
| **estimated Bm** | **21.590** | **23.070** | **22.181** | **22.280** | **21.772** | **265.8 s** | **840 s** | **1,392 s** | **~1,680 s** |
| NeRF (same stage) | 21.499 | 23.545 | 22.389 | 22.478 | 22.264 | - | ~2,900 s | - | - |

Wall-clock convention (as agreed): the 1,392 s row is training + all evaluation
and does **not** include the radiance estimate.  Adding the estimate and the
24-update training gives **1,106 s** from the common checkpoint
(265.8 + 840); adding the historical geometry build (22.5 s) gives **~1,128 s**;
adding all evaluation gives **~1,680 s** (1,392 + 265.8 + 22.5).  Against NeRF's
~2,900 s training the like-for-like figure is **~1,128 s, i.e. ~2.57x faster**
after the common pretraining.  The GT-radiance Bm row with geometry is
~1,424 s (1,401 + 22.5).

Estimated minus GT-radiance Bm: **+0.609 / +0.722 / +0.932 dB** per
environment, **+0.754 dB** relight mean, **+0.716 dB** novel view.  Estimated
Bm is now 0.198 dB (relight) and 0.492 dB (novel) short of same-stage NeRF,
closing 90% / 81% of the A-to-NeRF gaps (A seed-42: 20.518 / 19.668).  Roughness 0.4487 (GT-radiance Bm
0.4348; both far from the 0.2 GT at this 24-update budget); novel SSIM 0.9484.

**Speed accounting.**  Light estimation is 120 s (dump + observations) + 74 s
(weights) + 72 s (solve) = **266 s**; geometry is reused (22.5 s historical).
Against NeRF's ~2,900 s and the Bm 24-update 840 s, the light acquisition uses
266 s of the ~2,060 s margin (13%), so the stage's speed advantage is preserved:
training + estimation ≈ 1,106 s (1,128 s with the historical geometry) versus
2,900 s, i.e. ~2.57x after the common pretraining.

**Reading.**  Removing the GT radiance as an input **does not lose quality on
this stage - it improves both endpoint metrics** (+0.75 dB relight, +0.72 dB
novel over the GT-radiance arm) at a 266 s light-acquisition cost.  Caveats:
(a) the geometry still embeds GT-derived information through the GT-luminance
lamp selection; a fully observation-only geometry (image-detected lamp points +
predetermined shell grid) is the next step; (b) one training seed; (c) the
estimated light fits the camera-visible background better on 0019 but worse at
0039, so the background match is not uniformly better.

**Artefacts.**  `experiments/gs_light_estimate.py` ->
`results/teapot_light_estimate/estimate.json`, `run.log`,
`results/teapot_gs_near4k_depthB_imgest.pt`;
`experiments/teapot_light_estimate_report.py` ->
`results/teapot_light_estimate/report.json`; training arm
`outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_imgest`, run log
`tools/brightcal_imgest_run.log`.

### 3.5 Geometry and radiance entirely from the training images

**Goal.**  Remove the last GT-environment-map dependency: build the lamp
geometry from the training observations only, then compare, on the *same*
geometry, the training-background estimated radiance against GT-map radiance.

**Geometry construction (no env.exr, no previous Bm, no old indices or
coefficients).**  Start from the predetermined grid `fib_sphere(4608) x 1.5 GL`
(base angular scale 0.04309).  For each grid direction, place a candidate at the
nearest validated lamp point's direction and depth, project it into all 180
training views, and count the views in which the projected pixel is an observed
bright background lamp pixel (>20, outside the mask).  A Gaussian is moved if
the count is >= 3.  Result: **51 Gaussians moved** (the count follows from the
observations; hit histogram 3..76, with 4,544 grid directions at 0, 8 at 1 and
5 at 2 hits).  Depths are the seven measured depths, 0.636-0.917 GL.  Held-out
reprojection of the selected set: median **2.2 px**, p90 30.2 px, 61.6% within
5 px.  Build wall clock **20.5 s** (images 7.5 + projection 0.3 + shell/GT
sampling and hashing).  Geometry sha256 `8278f82be2a341e7...`.

**Radiance estimation on this geometry (main arm).**  The §3.4 NNLS is rerun
on the image-only geometry: 40,988,704 background rays, all 4,608 Gaussians
observed; dump + observations 113 s, weights 74 s, solve 71 s = **258 s**.
Emission statistics: median [0.412, 0.359, 0.175], p90 [0.98, 0.92, 0.47],
max [197.5, 197.5, 98.8] (RGB).

**Two arms on this geometry.**  Main: the estimated radiance above.  Control:
the same geometry with GT-map radiance sampled at the Gaussian directions (the
only GT input, control only).  Both from step-1999, seed 42, 24 updates, frozen
lights.

**Seed-42 result (official relight / 20-frame novel at 64 spp).**

| arm | lythwood | ballroom | cathedral | relight mean | novel 64 spp | roughness | train | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bm (GT radiance, §3.4) | 20.981 | 22.348 | 21.249 | 21.526 | 21.056 | 0.4348 | - | - |
| **image-only geometry + estimated radiance (main)** | **21.528** | **23.342** | **22.172** | **22.347** | **22.285** | 0.4423 | 836 s | 1,388 s |
| same geometry + GT radiance (control) | 19.960 | 21.591 | 20.371 | 20.640 | 21.327 | 0.4370 | 837 s | 1,389 s |
| NeRF (same stage) | 21.499 | 23.545 | 22.389 | 22.478 | 22.264 | - | ~2,900 s | - |

Main arm versus the §3.4 reference (22.280 / 21.772): **+0.067 dB relight,
+0.513 dB novel**.  Versus same-stage NeRF (22.478 / 22.264): **-0.131 dB
relight, +0.021 dB novel**.  On the same geometry, replacing the estimated
radiance by GT-map radiance costs **-1.707 dB relight** (-0.958 novel), so the
image-based estimate is essential here; the GT control's 51 moved Gaussians
carry the map lamp over a broader footprint without the fit's compensation.

**Wall clock, corrected to the same-protocol comparison.**  Light acquisition:
geometry 20.5 s + radiance estimation 258 s (113 dump + 74 weights + 71 solve) =
**278.5 s**.  GS 24-update training: 836-846 s.  The same-protocol NeRF arm
(`mappair_shared_nerf`, 24 updates from step-1999) costs **866 s** in a clean
session (34.9 s/update, `Trainer.train_iteration`); the earlier seed-42
measurement of 1,974 s was taken under contention (checkpoint intervals
42-160 s/update versus 35 s/update in the clean run), and the older "~2,900 s
(24 updates at ~120 s each)" record in §2.96 is likewise a slow measurement,
not a clean same-protocol baseline.  At the 24-update stage
the GS path therefore costs ~1,115-1,125 s versus NeRF's 866 s, i.e.
**~1.29x slower**; the previous "2.60x faster" compared 1,115 s against the
*full* ~2,900 s NeRF training, which is a different budget (the full run trains
the NeRF light and the object from scratch).  The light-acquisition saving can
only pay off on the full 320-update task, where the NeRF light training is part
of the baseline.

**Reading.**  The fully training-observation path - geometry from image-detected
lamp blobs and the seven localised points, radiance from the background pixels,
no GT environment map at any stage of the main arm - matches same-stage NeRF at
**seed 42** (within 0.13 dB relight, +0.02 dB novel).  The seed-43 replication
below shows that this match is seed-dependent.

**Seed-43 GS pair (same geometry and radiance, only the object-training seed
changes; both arms ran in the same session).**

| arm | seed | lythwood | ballroom | cathedral | relight mean | novel 64 spp | roughness | train | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| geom_est, main | 42 | 21.528 | 23.342 | 22.172 | 22.347 | 22.285 | 0.4423 | 836 s | 1,388 s |
| geom_gt, control | 42 | 19.960 | 21.591 | 20.371 | 20.640 | 21.327 | 0.4370 | 837 s | 1,389 s |
| **difference** | 42 | +1.568 | +1.751 | +1.801 | **+1.707** | **+0.958** | | | |
| geom_est, main | 43 | 21.272 | 23.115 | 22.178 | 22.188 | 22.032 | 0.4438 | 846 s | 1,398 s |
| geom_gt, control | 43 | 20.016 | 21.628 | 20.690 | 20.778 | 21.581 | 0.4356 | 838 s | 1,391 s |
| **difference** | 43 | +1.256 | +1.487 | +1.488 | **+1.410** | **+0.451** | | | |

Comparison (1) - estimated vs same-geometry GT radiance - **reproduces**: the
relight mean advantage is +1.707 dB (seed 42) and +1.410 dB (seed 43), positive
in all three environments on both seeds; the novel-view advantage is +0.958 and
+0.451 dB.  The main arm itself varies by -0.159 dB relight and -0.253 dB novel
between seeds, less than the estimated-vs-GT effect.

**Comparison (2) - GS vs NeRF, two seeds.**  The NeRF reference rows are
same-protocol 24-update runs from step-1999 (`mappair_shared_nerf`; verified:
no env map, no GS light, max 2024, checkpoint step-2023).  The seed-43 arm was
run from the same step-1999 (train 866 s, total 1,404 s).

| arm | seed | lythwood | ballroom | cathedral | relight mean | novel 64 spp | roughness | train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GS main (geom_est) | 42 | 21.528 | 23.342 | 22.172 | 22.347 | 22.285 | 0.4423 | 836 s |
| NeRF | 42 | 21.499 | 23.545 | 22.389 | 22.477 | 22.264 | 0.4294 | (1,974 s contended) |
| **GS - NeRF** | 42 | +0.028 | -0.202 | -0.217 | **-0.130** | **+0.021** | | |
| GS main (geom_est) | 43 | 21.272 | 23.115 | 22.178 | 22.188 | 22.032 | 0.4438 | 846 s |
| NeRF | 43 | 22.194 | 23.709 | 22.670 | 22.858 | 22.653 | 0.4302 | 866 s |
| **GS - NeRF** | 43 | -0.922 | -0.593 | -0.493 | **-0.669** | **-0.621** | | |

The seed-42 "match" (within 0.13 dB / +0.02 dB) does **not** reproduce: at seed
43 the GS main arm is 0.669 dB (relight) and 0.621 dB (novel) behind NeRF.  The
NeRF arm itself moves +0.381 dB relight / +0.389 dB novel between seeds, while
the GS arm moves -0.159 / -0.253 dB, so the two-seed mean difference is
**-0.400 dB relight and -0.300 dB novel** (GS behind).  The short-stage
"quality comparable to NeRF" claim is therefore seed-dependent and not
established on two seeds.  Comparison (1) - the estimated-vs-same-geometry-GT
advantage - does reproduce (+1.707/+1.410 relight, +0.958/+0.451 novel).  The
"51-Gaussian footprint enlarges the GT-radiance penalty" statement remains a
mechanism hypothesis, not a measured decomposition.

**Decision (pre-registered).**  The condition for the full 320-update Teapot
main arm was that the second paired seed still show the two quality metrics
close to NeRF; it does not (0.67 / 0.62 dB behind).  The full arm is therefore
not launched under that rule.  The evidence supports: the image-only light path
(geometry + radiance) is robust against GT radiance, but at the 24-update stage
it is not yet NeRF-comparable on two seeds, and the same-protocol stage is
~1.29x slower than the NeRF continuation (not 2.6x faster; that figure compared
against the full NeRF training budget).  Whether the full 320-update task
amortises the 278.5 s light acquisition and closes the quality gap is an open
question to be decided before spending the next GPU budget.

### 3.5 Four-seed GS–NeRF audit

Pre-registered comparison: GS main arm (image-only geometry + estimated
radiance) vs the same-protocol 24-update NeRF arm, both from step-1999, for
training seeds 42-45.  Seed 44 runs GS then NeRF; seed 45 runs NeRF then GS;
single card, exclusive.  Only the two arms are run (the same-geometry GT
radiance control is not repeated; its advantage already reproduced on two
seeds).  Evaluation: three-environment relight and the 20-frame novel view at
64 spp.  One number per training run; four independent training repeats.

| seed | GS relight | NeRF relight | GS - NeRF | GS novel | NeRF novel | GS - NeRF |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 22.347 | 22.477 | -0.130 | 22.285 | 22.264 | +0.021 |
| 43 | 22.188 | 22.858 | -0.669 | 22.032 | 22.653 | -0.621 |
| 44 | 22.150 | 22.831 | -0.681 | 21.991 | 22.595 | -0.604 |
| 45 | 21.974 | 22.729 | -0.755 | 21.539 | 22.256 | -0.718 |
| **mean (4 pairs)** | | | **-0.559** (range -0.755..-0.130) | | | **-0.480** (range -0.718..+0.021) |

The seed-42 near-zero difference is an outlier: seeds 43-45 are consistently
0.67-0.76 dB behind on relight and 0.60-0.72 dB behind on novel view, so the
mean is **-0.559 dB relight / -0.480 dB novel** (GS behind NeRF).  The GS arm
itself declines with seed (relight 22.347 -> 21.974), while the NeRF arm varies
22.477-22.858; the NeRF arm is better on every seed.  The four-pair range
includes zero only through seed 42.

**Step times and wall clocks (single card, exclusive).**

| seed | arm | per-update mean / median | training wall | train + light | with evaluation |
|---|---|---:|---:|---:|---:|
| 44 | GS | 33.90 / 34.0 s | 860 s | 1,138.6 s | 1,415 s |
| 44 | NeRF | 34.19 / 34.0 s | 849 s | 849 s | 1,391 s |
| 45 | GS | 33.86 / 34.0 s | 840 s | 1,118.6 s | 1,394 s |
| 45 | NeRF | 34.14 / 34.0 s | 856 s | 856 s | 1,394 s |

The per-update cost is the same (33.9 vs 34.2 s), so the GS path saves only
~0.28 s/update; over 320 updates that is ~90 s against a one-time light cost of
278.6 s.  Amortising the light at 320 updates would need 0.87 s/update, so at
the current cost the GS stage remains ~190 s slower on the full task even
before any quality consideration.  The largest measured components are the
24-update training (~840-860 s, shared with NeRF) and the radiance estimation
(258 s: dump 113 + weights 74 + solve 71); the estimation is the GS-specific
target if the stage time is to be reduced.

**Conclusion (pre-registered).**  On Teapot, the light built only from training
observations is **stably better than the same-geometry GT-map radiance** (two
seeds, six environment pairs: +1.707/+1.410 dB relight, +0.958/+0.451 dB novel),
but it remains **behind NeRF in both quality (-0.559 / -0.480 dB, four training
seeds) and same-stage time (~30% longer with light acquisition)**.  The full
320-update Teapot run is therefore not justified on a "quality comparable and
faster" premise; the next step is to reduce the 258 s radiance estimation (or
the update cost) before deciding whether the full run is worth its GPU budget.

### 3.7 Novel-view metric lock and checkpoint reconciliation

**Question.**  Why does the complete NeRF Teapot model report 29.10 dB relight
but 21.753 dB novel view?

**Protocol verification.**  The 20 held-out frames are the eval split
`0009, 0019, ..., 0189, 0198` (the dataparser's list; the last index is 0198,
not 0199).  The filenames, GT EXRs (`images/<idx>.exr`), masks
(`masks/<idx>.png`, 25k-40k foreground pixels each) and rotations
([0,0,0,0,0, 90,..., 180,..., 270,...]) all match the eval dataloader; the
official metric (`get_image_metrics_and_images`, foreground sRGB PSNR) is used
with a fixed render seed (0).  The four-scene paper reference 30.70 dB is kept
separately.

**The 21.753 record is not the complete model.**  `novel_metric20.json` states
checkpoint **step-000002010** (the file currently in the base output dir, mtime
Nov 15), not step-2319.  Re-evaluating that checkpoint at effective 64 spp,
seed 0, reproduces it: mean **21.4583 dB** (per-frame below; the 0.29 dB
difference from 21.7526 is consistent with render-seed/protocol noise).  The
Nov-13 run's records (relight metric.json 28.876/29.276/29.147, mean 29.0995;
novel_metric.json 30.7795 over 200 mixed frames) all reference **step-2319**,
and the same run's 20 held-out renders are saved in `novel_view/` (EXRs,
spp 256, denoise=True, per the baseline script).  Applying the official metric
offline to those EXRs gives a 20-frame mean of **29.7005 dB** (per-frame
below).  The complete run's step-2319 and step-2023 checkpoint files no longer
exist; only the different run's step-2010 survives, so the requested
same-trajectory u24/u320 pairing cannot be run.

**The gap is not a rendering-protocol artifact.**  Rendering the surviving
step-2010 checkpoint at the same 256 spp with denoise gives 21.24 / 22.88 dB on
the first two frames - essentially its 64-spp values, not the complete model's
30.74 / 31.52.  The 8 dB difference therefore comes from the model/checkpoint,
not from spp or denoising.

**Per-frame table (20 held-out frames, official foreground sRGB PSNR).**  The
two columns are different checkpoints from different runs (the complete model's
column is its saved 256-spp denoised renders; the step-2010 column is the 64-spp
official eval); the difference is not a within-trajectory u320-u24.

| frame | complete model (step-2319, 256 spp denoise) | step-2010 (64 spp) | difference |
|---|---:|---:|---:|
| 0009 | 30.739 | 21.087 | +9.652 |
| 0019 | 31.515 | 22.665 | +8.850 |
| 0029 | 26.024 | 16.696 | +9.328 |
| 0039 | 31.174 | 22.143 | +9.031 |
| 0049 | 26.176 | 16.876 | +9.300 |
| 0059 | 27.065 | 18.686 | +8.379 |
| 0069 | 30.578 | 22.969 | +7.609 |
| 0079 | 30.194 | 23.018 | +7.176 |
| 0089 | 30.996 | 23.273 | +7.723 |
| 0099 | 32.607 | 24.913 | +7.694 |
| 0109 | 25.727 | 17.700 | +8.027 |
| 0119 | 29.690 | 20.508 | +9.182 |
| 0129 | 32.664 | 24.538 | +8.126 |
| 0139 | 30.423 | 23.294 | +7.129 |
| 0149 | 28.357 | 20.540 | +7.817 |
| 0159 | 28.253 | 20.214 | +8.039 |
| 0169 | 25.131 | 18.907 | +6.224 |
| 0179 | 31.399 | 23.414 | +7.985 |
| 0189 | 34.000 | 24.207 | +9.793 |
| 0198 | 31.298 | 23.519 | +7.779 |
| **mean** | **29.7005** | **21.4583** | **+8.242** |

**Reading.**  The apparent "relight 29.10 vs novel 21.75" anomaly is a
checkpoint mismatch: the 21.75 belongs to a different run's step-2010 model,
while the complete model's novel view on the same 20 held-out frames is
**29.70 dB** (saved renders, official metric).  Both tasks of the complete
model are therefore ~29-30 dB, and there is no evidence of a late-training
novel-view collapse.  With the complete trajectory's checkpoints deleted, no
within-trajectory u24/u320 statement can be made; any future pairing is a
two-run same-metric comparison.  The 512-spp evaluation of the surviving
step-2010 checkpoint is complete: **21.7526 dB**, exactly reproducing the
`novel_metric20.json` record.  That record was therefore the step-2010 model at
effective 512 spp (seed 0), not the complete model.  The same checkpoint at
64 spp gives 21.4583.  Provenance for the 512 run is in
`results/teapot_metric_lock/nerf2010_spp128x4/provenance.json` (sha256
`7b4e4285...`, frames 0009-0198, effective 512 spp, no denoise).

### 3.6 Cheap radiance estimation: stratified 1/16 sampling, with a same-ray entry check

**Design.**  Geometry (hash `8278f82be2a341e7`), the 4,608 RGB DC, cameras and
solve objective are unchanged from §3.5.  All 180 training views are kept; all
detected lamp-region background pixels (observation luminance > 20) are kept
with weight 1; the remaining background is sampled at 1/16 per 64x64 image
block (stratified), with inverse-probability weight 16, so the weighted normal
equations target the same full-background least squares.  Rays are generated
directly from the training sensors (no full-image render or dump); the ridge is
rescaled with the diagonal mean.

**Correction: the first sampled run had the ray-direction sign flipped.**  The
sampled estimator originally reused the dump pipeline's `inv(-wi)` while
feeding the sensor's `d`, which is already the camera ray direction; the rays
were negated.  The same-ray check below caught it (direction dot -1.0).  The
first run's 93.5 s / 2.76x / convergence / "8 dB forward" numbers are
**withdrawn**.  The full-estimator baseline remains **258 s**; the four §3.5
GS-NeRF pairs used the full estimator and stand.

**Same-ray reconciliation (dump entry vs sensor entry).**  For one view per
rotation group (0/90/180/270), lamp and ordinary background pixels were
processed through both entries and transformed by each pipeline.  Across the 18
compared pixels: GL origin gap <= 1.7e-5, direction dot in
[+0.999998, +1.000000], and the same known light queried at both rays agrees
typically within 0.1-2% (worst 10%, only at the lamp's steep edges where the
sub-pixel jitter between the dumped sample and the pixel-centre sensor ray
dominates).  No sign or rotation error remains.

**Cost (cold start, corrected).**

| stage | full (§3.5) | 1/16, 20k | 1/16, 2k (early stop) |
|---|---:|---:|---:|
| rays | 40,988,704 | 2,758,373 (208,164 lamp at w=1) | same |
| observations | 113 s | 13 s | 13 s |
| weight construction | 74 s | 6.5 s | 6.5 s |
| solve (FISTA) | 71 s | 73.7 s | **7.0 s** |
| **total** | **258 s** | **93.2 s** | **26.5 s** |

Observed Gaussians with the corrected hit statistics: **4,608 / 4,608 (0
unobserved)**; the earlier "7 unobserved" belonged to the sign-flipped run, and
the `full_minus_unobs` arm is identical to the full light by construction.

**Solver convergence on the same sampled objective (reference = its 20k
solution).**

| iterations | objective diff | relative solution distance | projected-gradient residual | cumulative time |
|---:|---:|---:|---:|---:|
| 1,000 | +1.19e-7 | 9.83e-12 | 2.21e-10 | 3.3 s |
| 2,000 | 0 | 4.42e-16 | 3.64e-16 | 7.0 s |
| 5,000 | 0 | 3.1e-19 | 3.63e-16 | 18.2 s |
| 10,000 | 0 | 2.8e-19 | 3.62e-16 | 36.7 s |
| 12,000 | 0 | 2.7e-19 | 3.66e-16 | 44.2 s |
| 20,000 | 0 | 0 | 3.62e-16 | 73.7 s |

With the corrected system FISTA is at machine precision by **2k iterations (7
s)** and already at 1e-11 relative distance at 1k (3.3 s); the 2k, 5k, 12k and
20k solutions are numerically identical shells.  The candidate early stop is
2k.

**Fixed-object forward accuracy (5 held-out views, spp 64, seed 0; common
training surface paths).**

| arm | lamp MAE | rest MAE | bg MAE | fg PSNR | incident RGB (R/G/B) |
|---|---:|---:|---:|---:|---|
| full, 20k | 37.376 | 0.2011 | 0.2848 | **17.9665** | 0.7756 / 0.7294 / 0.3620 |
| sampled, 20k | 37.450 | 0.2006 | 0.2846 | 17.9634 | 0.7742 / 0.7279 / 0.3612 |
| sampled, 2k | 37.450 | 0.2006 | 0.2846 | 17.9634 | 0.7742 / 0.7279 / 0.3612 |
| full minus unobserved | identical to full (0 unobserved) | | | | |

The sampled light is **indistinguishable from the full light** on the held-out
forward: foreground PSNR -0.003 dB, rest MAE -0.0005, lamp MAE +0.074, incident
RGB within 0.18%.  Cold start drops from 258 s to **26.5 s (9.7x)** at the 2k
stop.

**Seed-43 24-update check with the sampled light.**  The same protocol as
§3.5 (step-1999, seed 43, 24 updates, frozen light) with the sampled 2k shell:

| light | lythwood | ballroom | cathedral | relight mean | novel 64 spp | light cost |
|---|---:|---:|---:|---:|---:|---:|
| full estimator (258 s) | 21.272 | 23.115 | 22.178 | **22.188** | 22.032 | 258 s |
| sampled 1/16, 2k (26.5 s) | 21.340 | 23.271 | 22.387 | **22.333** | 22.017 | 26.5 s |
| difference | +0.068 | +0.156 | +0.209 | **+0.145** | -0.015 | 231.5 s saved |

The sampled early-stop light is **equivalent within run/seed noise** to the
full estimator in the trained reconstruction (relight mean +0.145 dB, novel
view -0.015 dB), while the light acquisition drops from 258 s to 26.5 s.  The
saved build time therefore costs no measurable reconstruction quality on this
pair.  **§3.6 closes with the sampled 2k fit as the default**: radiance
estimation 26.5 s, light construction including the geometry 20.5 s = **~47 s**,
and the seed-43 paired check supports it.  Caveat: one seed per light; the +0.145 dB relight difference is within
the seed spread seen in §3.5 (A arm 0.38 dB), and the paired-difference sign is
consistent across the three environments.

**Artefacts.**  `experiments/gs_light_estimate_sampled.py`,
`experiments/gs_light_converge.py`,
`experiments/gs_light_forward_compare36.py`,
`experiments/gs_light_extra_snaps.py`, `experiments/gs_ray_reconcile.py`;
`results/teapot_light_estimate_s16/` (estimate, convergence, forward tables,
snapshots), `results/teapot_ray_reconcile/`; training arm
`outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43`.

### 3.8 NeRF baseline reproduction: three public scenes (closed)

**Why.**  The paper's 30.70 dB is the mean over four synthetic scenes; it is not
a Teapot number.  The comparable Teapot quantity is the advantage over the
native envmap (+8.225 dB novel, +6.497 dB relight; paper four-scene means
+8.29 / +6.67).  To answer the absolute-level question we are rebuilding the
four-scene table under one protocol: default 0.1 test split, 20 held-out
frames, 256 spp + denoise novel renders scored with the official foreground
metric, and the three-environment relight at the eval.py defaults.

**Head (complete).**  The authors' complete Head run
(`outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3`, step-2319) is present.
Its parameter set is **diffuse** (`diffuse-bsdf.reflectance`), not principled.
The authors' script specifies `diffuse-12-relativel1-hqq`; our eval config was
**reconstructed from the source** with `diffuse-12-relativemaxl1-hqq`, which
inherits the former and (in the pinned code) overrides only the training-loss
`loss` entry - the material type and parameter keys are identical.  For a
frozen checkpoint the forward rendering, PSNR/SSIM/LPIPS do not depend on that
training-loss difference, so no rerun is required; the loss actually used in
the original training remains to be confirmed from the training log.

| scene | novel PSNR | novel SSIM | novel LPIPS | relight mean (lyth/ball/cath) |
|---|---:|---:|---:|---:|
| Teapot | 29.7005 | 0.9823 | 0.0218 | 29.0995 (28.876/29.276/29.147) |
| Head | 34.9472 | 0.9799 | 0.0330 | 29.7124 (29.1895/30.5836/29.3639) |
| Hotdog | 33.1258 | 0.9893 | 0.0126 | 31.1489 (31.0636/31.1168/31.2664) |
| three-scene mean | **32.591** | 0.9838 | 0.0225 | **29.987** |

Hotdog uses its own trained checkpoint (step-2319, sha256
`a7aec3bc...c5ad9`; config sha256 `9c974170...4840c`), the default 0.1 test
split (20 held-out frames), the same 256 spp + denoise EXRs scored by the
official foreground metric (the scoring script was validated by reproducing
Head's 34.9472 exactly), and eval.py relight at effective 512 spp with
`mock_zero_rotation True`, `load_mask True`, `eval_use_mask True` - the same
settings as the Head row.

**Boar.**  The authors' Hotdog dataset is now in place and trained (above);
Boar's dataset and scene assets are still not available locally.  It is the
remaining blocker for the four-scene mean.

**Reading.**  Three of the four scenes now use the authors' per-scene protocol
(the Head and Hotdog checkpoints are the authors'/our complete runs, Teapot's
is the complete run): the three-scene novel-view mean is **32.591 dB** and the
relight mean **29.987 dB**.  If the four scenes are equally weighted, reaching
the paper's 30.70 dB novel mean would require Boar at about **25.03 dB**
(4 x 30.70 - 97.7735) - an arithmetic condition, not a measurement.  The
stronger Teapot evidence remains the same-setting advantage over the native
envmap (+8.225 dB novel, +6.497 dB relight; paper +8.29 / +6.67).  No change to
the Teapot value is warranted from this comparison.

**Hotdog (training complete).**  The official `hotdog-diffuse.zip` (751,237,524
bytes, sha256 `aa08f2e8d6da02db846bd5e9b59042aa636e0f44856f89f49a74b9a32349e2ef`)
downloaded completely and passed `zipfile.testzip()` (558 entries).  The
archive's `scenes/emitters/{ballroom,lythwood,cathedral_prerotate}` assets are
byte-identical (CRC32) to the copies already on disk, so extraction only adds
the Hotdog-specific files: the 200-frame training set
(`data/instant-ngp/hotdog-diffuse_in_bedroom_v2_rotated`: 200 EXRs + 200
masks, 512x512, 90 deg x_fov, rotations 0/90/180/270 in blocks of 50, default
0.1 test split = the usual 20 held-out frames), the initial SDF
(`scenes/init_voxels/hotdog-diffuse/sdf-data-.vol`), and the three relight
sets (`data/instant-ngp/relight_evaluate/hotdog-diffuse_in_<env>`: 20 images +
masks + `env.exr` + `transforms.json` each).

Training was launched on one GPU with the authors' `run_hotdog.sh`
configuration (`hotdog-diffuse / bedroom_v2 / diffuse-12-relativel1-hqq`,
`instant-ngp-data`, `--load-mask False`, 2320 iterations = 2000 pretrain + 320
SDF updates).  The original `config.yml` is preserved with its sha256
`9c9741704f739896b4b43621aff0782a1a585fc72b54466f7124bda21ba4840c` at
`results/hotdog_train/config.yml`.  The run finished with `Training Finished`
at 06:53:02 (16:36 start, 14 h 17 min wall; pretrain done 16:49): the final
checkpoint is `nerfstudio_models/step-000002319.ckpt` (444,391,395 bytes,
sha256 `a7aec3bc99cf9ccd953a2d55ce530c51b377ebbb4ce21c358cd87066359c5ad9`),
preserved with the dataset and config hashes under `results/hotdog_train/`.
Per-update cost grew with the scene: about 38 s at the start, about 150 s once
the active voxel set jumped to ~460k (step 257, GPU memory 6.9 -> 11.3 GB),
then about 6-8 min for the last 60 updates; no OOM, no divergence.  Novel views
(20 held-out frames, 256 spp + denoise, official foreground metric) score
**33.1258 / 0.9893 / 0.0126**; the three relight environments (eval.py,
effective 512 spp) score 31.0636 / 31.1168 / 31.2664, mean **31.1489**.  Boar
remains a public-data gap until the authors' asset is available.

### 3.9 Teapot GS long trajectory (seed 43): u24 -> u320

**Question.** The paired four-seed audit measured the GS-NeRF gap at 24 joint
updates (mean -0.559 relight / -0.480 novel). Does the gap narrow or widen
with training? The authors' complete NeRF run is reused as the endpoint
reference (29.7005 novel / 29.0995 relight); the GS side is a single
full-schedule trajectory, so the endpoint comparison is across runs, not a
same-seed pair.

**Chain.** Every u number is a joint update on top of one shared 2000-step
NeRF pretrain (2320 = 2000 + 320; u = trainer step - 2000). The GS arm
(`brightcal_s16est_s43`: 1/16 sampled background rays + 2k FISTA light,
`snap_2000.pt`, sha256 `bc3ee142...dc876`) was resumed checkpoint by
checkpoint, keeping model, optimizer and scheduler state:

| stage | source checkpoint | trainer steps | final checkpoint | sha256 |
|---|---|---|---:|---|
| u0-u23 | mappair_init step-1999 | 2024..2023 | `step-000002023` | `68ad8c75...b23cf0a` |
| u24-u63 | s16est step-2023 | 2024..2063 | `step-000002063` | `3b1ddf53...1c70403` |
| u64-u159 | cont64 step-2063 | 2064..2159 | `step-000002159` | `d96406a0...35b1c1f` |
| u160-u319 | u160 step-2159 | 2160..2319 | `step-000002319` | `8e4eb8f7...6d25d6` |

**Results** (three-environment relight at eval.py defaults, effective 512
spp; novel = 20 held-out frames at effective 64 spp):

| update | lythwood | ballroom | cathedral | relight mean | novel 64 spp | novel SSIM / LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| u24 | 21.3404 | 23.2709 | 22.3865 | 22.3326 | 22.0165 | 0.9508 / 0.0505 |
| u64 | 22.4201 | 23.8660 | 22.7453 | 23.0105 | 22.3221 | 0.9502 / 0.0504 |
| u160 | 23.8270 | 24.7589 | 24.2763 | 24.2874 | 23.7946 | 0.9507 / 0.0472 |
| **u320** | **27.1927** | **27.3826** | **27.4278** | **27.3344** | **26.2365** | 0.9581 / 0.0381 |
| u320-u24 | +5.8523 | +4.1117 | +5.0413 | **+5.0018** | **+4.2200** | |
| u320-u160 | +3.3657 | +2.6237 | +3.1515 | **+3.0470** | **+2.4419** | |

Quality rises monotonically through the whole schedule and every environment
improves; no plateau, no divergence.

**Endpoint acceptance** (`experiments/teapot_acceptance.py s16est_u320`; GT
mesh `shape_data/teapot-unirough-0.2/gt_face.ply`; the pymeshlab post-process
of the exporter fails because pymeshlab is absent, the raw marching-cubes ply
is complete and is the one used):

| item | complete NeRF | GS u320 | difference |
|---|---:|---:|---:|
| relight mean | 29.0995 | 27.3344 | **-1.765** |
| novel, 20 frames, 256 spp + denoise | 29.7005 / 0.9823 / 0.0218 | **27.7021 / 0.9815 / 0.0240** | **-1.998** |
| Chamfer mean_abs / mean_sq | 2.967e-3 / 1.581e-5 | 3.116e-3 / 1.693e-5 | +5.0% / +7.1% |
| roughness (GT 0.2) | 0.2436 | 0.3097 | +0.066 |
| albedo band mean (std) | 0.738/0.712/0.424 (0.111/0.099/0.127) | 0.664/0.634/0.371 (0.107/0.099/0.111) | darker |
| training wall (total, incl. shared pretrain) | 51,444 s = 14.29 h | 125 s pretrain + 44,831 s segments + 47 s light = 45,003 s = 12.50 h | -12.5% (-1 h 47 min) |

The u320 novel-256 EXRs were rendered with the same GS query settings as
training (`max_depth 2`, chunk 8192; `candidate_k` is index-driven, 297).
The first render attempt silently used the code defaults (`max_depth 8`,
chunk 128) and was ~50x slower; its six frames are kept under
`novel256/stale/` and are not scored.

**Reading.** The 24-update gap (-0.52 relight / -0.64 novel in this pair) does
not close with training: at the full 320 updates the current GS arm is
**1.77 dB behind in relight and 2.00 dB behind in novel** view versus the
complete NeRF, while geometry (Chamfer +7% mean squared) is close and the
material (roughness 0.31 vs 0.24) and colour are worse. GS is about 12.5%
faster end to end when the light construction is counted, but that is a
different-run comparison against a single GS seed, so the speed and
same-budget claims remain provisional.

**Cost and schedule.** The reconstruction follows the original schedule: SDF
grid 64^3 -> 128^3 at u127 and 128^3 -> 256^3 at u255 (off-by-one from the
`upsample_iter=[128,256]` list, which triggers when `i+1` hits the list).
Measured on this run: u64-u127 33.6 s/update, u128-u159 111.6 s/update, each
matching the complete-run profile (39.8 / 126.7 / 467.9 s for the three
phases, total 14.19 h vs the recorded 14.29 h). Stage walls: u0-u24 850 s,
u24-u64 1,464 s, u64-u160 5,762 s, u160-u320 36,755 s (evals excluded except
where noted). The 10-update save grid stores step-2280 and step-2290, not
step-2288 (2287 under the completed-update count); under the completed-update
convention used in the tables (u24 = step-2023), step-2290 is **u291**. That
checkpoint (sha256 `2882d9ff...8b6b0e`) is the nearest archive of the intended
u288 point.

**Scope change.** The paired NeRF continuation (which had started from the
same step-2023) was stopped after update 30 and its partial run deleted; the
NeRF side is the existing complete run. The u160 evaluation is a budget
pause, not a substitute for the endpoint: an intermediate stop can only
support "best quality within the budget spent", while u320 is the first
complete-protocol GS result on Teapot.

### 4.1 Teapot full-budget conclusion: one complete GS emitter run (closed)

**What was run.** A single 3DGS-emitter reconstruction (seed 43) built only
from training observations - the near-field light geometry comes from the
training images (20.5 s) and the radiance from 1/16 stratified background rays
with a 2k FISTA solve (26.5 s), about **47 s** of light construction - followed
by the full 320-update object schedule (2000-step shared NeRF pretrain, then
64^3 -> 128^3 -> 256^3 at u127/u255). The complete NeRF baseline (same
protocol, 2000 + 320) is the reference; the comparison is between two
independent complete runs, one seed each.

**Endpoint (same frames, masks, spp and denoise).**

| quantity | complete NeRF | GS (seed 43) | difference |
|---|---:|---:|---:|
| relight, lythwood | 28.876 | 27.1927 | -1.683 |
| relight, ballroom | 29.276 | 27.3826 | -1.893 |
| relight, cathedral | 29.147 | 27.4278 | -1.719 |
| **relight mean** | **29.0995** | **27.3344** | **-1.765** |
| **novel, 20 frames, 256 spp + denoise** | **29.7005 / 0.9823 / 0.0218** | **27.7021 / 0.9815 / 0.0240** | **-1.998** |
| Chamfer mean_abs / mean_sq | 2.967e-3 / 1.581e-5 | 3.116e-3 / 1.693e-5 | +5.0% / +7.1% |
| roughness, error vs GT 0.2 | 0.2436 (0.0436) | 0.3097 (0.1097) | error +0.066 |
| albedo band mean | 0.738 / 0.712 / 0.424 | 0.664 / 0.634 / 0.371 | darker |

**Time (total training wall clock, shared pretrain included).** GS
`125 s pretrain + 44,831 s segments + 47 s light = 45,003 s = 12.50 h`;
complete NeRF `51,444 s = 14.29 h`. The saving is **1 h 47 min (12.5%)**,
measured as two independent complete runs.

**What the trajectory says.** From u160 to u320 the same run gains +3.047 dB
relight and +2.442 dB novel at 64 spp; a stop at u160 would clearly
underestimate the endpoint. In this single pair the short-run gap (u24:
-0.53 relight / -0.64 novel at 64 spp) grows rather than closes: the complete
endpoint gap is -1.77 relight and -2.00 novel. Short runs can screen designs,
but here they underestimated the final gap. In figures, the u24 novel number
is 64 spp while the endpoint is 256 spp + denoise - the two must be plotted
or labelled separately.

**Diagnosis.** The relight deficit is spread across all three environments
(-1.68 / -1.89 / -1.72), not concentrated in one light. Material is the first
suspect: roughness is 0.11 from GT (NeRF 0.04), and the base colour is darker
in all three channels. Chamfer differs by only 7.1% mean squared, but a global
geometry distance cannot separate local normals, silhouette and material. The
paired figures (`results/teapot_prediff_compare/figure_psnr_frames.png`,
`figure_zoom.png`) show the GS error concentrated on the specular highlight
and rim (worst frame 0129: an extra/stronger highlight lobe on the shoulder;
median 0139: broader, dimmer highlight), which points to roughness and the
incident light distribution before local geometry.

**Decision.** This is the §4.1 Teapot full-budget result. Expansion
(cross-seed, cross-scene, or "faster and better") is paused: only the speed
observation is supported so far, the quality target is not reached.

**Archive note.** step-2290 corresponds to **291 completed updates** under the
table convention; the intended u288 checkpoint (step-2287) is not on the
10-update save grid.

### 4.2 Zero-training roughness sweep on the fixed u320 checkpoint

**Question.** The u320 endpoint recovers roughness 0.3097 (GT 0.2; complete
NeRF 0.2436) and the base colour is darker than NeRF's.  How much of the
-1.765 dB relight deficit is explained by this single global material
parameter?  The `unirough-0.2` scene optimises one roughness value, so it can
be replaced without training.

**Setup.** Copies of the step-2319 checkpoint with only
`principled-bsdf.roughness.volume.data` replaced (0.3097 unchanged, 0.2436,
0.2000); SDF, base colour, cameras, sampling and evaluation fixed.  Checkpoint
hashes are in `outputs/synthetic/.../roughness_variants.json`.  Main criterion:
the three-environment relight at the eval.py defaults (effective 512 spp).

| roughness | lythwood | ballroom | cathedral | mean | delta vs trained |
|---|---:|---:|---:|---:|---:|
| **0.3097 (trained)** | **27.1927** | **27.3826** | **27.4278** | **27.3343** | - |
| 0.2436 (NeRF value) | 26.9750 | 27.3232 | 27.2366 | 27.1782 | **-0.1561** |
| 0.2000 (dataset GT) | 26.7515 | 27.0773 | 26.9730 | 26.9339 | **-0.4004** |

Per environment, 0.2436: -0.218 / -0.059 / -0.191; 0.2000: -0.441 / -0.305 /
-0.455.  SSIM and LPIPS worsen in the same direction (mean SSIM 0.9663 ->
0.9655 -> 0.9646; mean LPIPS 0.0580 -> 0.0589 -> 0.0603).

**Visual check** (`figure_crops.png`, `figure_relight.png`).  On the fixed
0129 crops the extra shoulder highlight of the GS arm is present at all three
roughness values; lowering roughness only sharpens it slightly, and the error
maps are nearly unchanged.  In the common-environment relight images the lower
roughness values develop a granular/speckled highlight (clearest in lythwood
and ballroom).  This granularity is **not** the learned GS shell: the relight
emitter is the environment XML and the GS light contributes nothing to the
relight radiance (§4.3, identical render with `gs_env_checkpoint = None`,
max abs difference 4.8e-7).  It is sampling variance of the environment light,
which a sharper material amplifies; the trained 0.3097 smooths it and
therefore scores best.

**Reading.** Lowering roughness toward the NeRF value and then to GT
monotonically *reduces* relight quality in all three environments.  The
trained 0.3097 is therefore compensating for other errors rather than being a
free material error: a sharper highlight exposes the mismatch in incident
light and base colour.  The next budget should go to the incident light
distribution and the base colour (and only then to local normals), not to
tuning global roughness.

### 4.3 Provenance of the relight granularity and of the 0129 extra highlight

Two phenomena were separated without training: the granularity seen in the
common-environment relight and the extra shoulder highlight seen on frame 0129
under the original capture light.

**1. Which emitter supplies the relight radiance.**  With the eval.py
protocol (`--emitter-xml-path scenes/emitters/ballroom/scene.xml`,
relight test data), `init_mitsuba` forces `guiding_type = emitter_xml`; the
Mitsuba integrator loads the emitter scene from that XML
(`reparam_split_light.py:get_emitter_scene`).  Rendering the same frame with
`gs_env_checkpoint = None` and with the trained GS light gives the **same
image within floating-point precision**: max abs difference 4.8e-7, PSNR
145.7 dB, mean abs 3.1e-8 (effective 64 spp, seed 0).  The learned GS light
therefore does **not** provide any relight radiance; the ballroom/lythwood/
cathedral HDR environment does.  Any
influence of the GS light on the relight images can only be indirect, through
the geometry and material learned during training.

**2. Is the granularity sampling noise?**  Ballroom relight frame 0, pre-denoise
linear images, effective 64 spp, roughness 0.3097 and 0.2000, seeds 0..7.
Seed-to-seed mean abs difference inside the object mask: 0.0395 (both arms) —
the granularity moves with the seed.  Averaging 8 independent seeds (effective
512 spp) reduces the Laplacian high-frequency std in the strongest-difference
crop from 0.168 to 0.072 (0.3097) and from 0.181 to 0.095 (0.2000).  The
granularity is therefore dominated by Monte-Carlo sampling variance of the
environment light; the 0.2000 arm has more of it because a sharper reflection
increases variance, and a residual fixed structure remains (the roughness
effect after averaging is 0.0141 mean abs).

**3. Where does the 0129 extra highlight come from?**  Under the original
capture light (GS environment), emitter samples were dumped for two pixel sets
in the 120x120 window around the error peak (284,167): "lobe" (error >= 80th
percentile, 1,191 px) and "control" (error <= 40th percentile, 2,381 px), at
64 spp, same seed.

| statistic | lobe | control | ratio |
|---|---:|---:|---:|
| paths per pixel | 63.8 | 63.8 | 1.00 |
| radiance/pixel (R/G/B) | 46.46 / 42.80 / 15.53 | 38.06 / 35.09 / 14.08 | 1.22 / 1.22 / 1.10 |
| mean GS radiance `Le` along sampled directions | 29.18 / 29.14 / 14.56 | 28.83 / 28.80 / 14.39 | 1.012 / 1.012 / 1.012 |
| mean path weight `w` | 0.642 | 0.584 | 1.10 |
| direction resultant length | 0.672 | 0.421 | - |
| mean incident direction | (0.370, -0.421, 0.371) | (0.183, -0.325, 0.195) | - |
| background/miss paths per pixel | 1.8 | 0.5 | 3.6 |

The GS radiance along the directions the lobe actually samples is only **1.2%**
brighter than in the control region, while the path weight is **10%** higher
and the incoming directions are much more concentrated and point differently.
The extra highlight is therefore produced by the surface's geometry/material
response (normal orientation and specular lobe), not by a brighter light
direction.  Background/miss paths are 3.6x more frequent in the lobe but carry
little radiance (0.55 vs 0.16 per pixel) and have nearly equal `Le`, so they
do not explain it either.

**Consequence.**  For the relight, do not change the number or angular
resolution of the Gaussians to fix the granularity: the relight does not use
the GS light.  The 0129 lobe was the next suspect at local normals on the
shoulder; §4.4 tests that directly and does **not** confirm it (correcting the
shading normals to GT leaves the over-bright lobe unchanged).  The remaining
targets are the base colour and which incident directions carry the largest
`w*Le`.  The roughness scalar can stay frozen (and should be allowed to
re-learn only if the light representation changes).

### 4.4 Zero-training normal replacement on the 0129 lobe

**Method.**  The true shading normal is captured at render time from `si.n`
(diagnostic AOV) at 64 spp, and compared with the GT mesh normal at the same
surface point (nearest vertex, reliable distance < 0.01).  For the replacement
the integrator's `ray_intersect` hook (`HL_NORMAL_OVERRIDE`) bins surface
points into 2e-3 cells and substitutes `si.n` and the shading frame for hits
in filled cells; the tangent frame is the original `s` projected onto the new
normal, so the identity substitution is neutral (fraction of pixels differing
by more than 0.01: 0.29%; lobe signed-residual change 0.00037, lobe MAE
change 0.00034).  Only the lobe cells (1,191 pixels, 71,491 paths, 3,616
cells) are replaced; control cells are untouched.

**Normal agreement (shading vs GT mesh).**

| set | median | p90 | over 10 deg | over 20 deg |
|---|---:|---:|---:|---:|
| lobe | 4.43 deg | 12.57 deg | 15.9% | 2.4% |
| control | 5.19 deg | 10.47 deg | 11.1% | 1.2% |

The lobe's normals are not worse than the control region (slightly better at
the median, slightly worse at the tail).

**Replacement result** (frame 0129, 64 spp, seed 0, no denoise; luminance in
sRGB, lobe/control pixel sets unchanged):

| arm | lobe signed residual | lobe MAE | control signed residual | control MAE |
|---|---:|---:|---:|---:|
| original | 0.09242 | 0.11591 | 0.00659 | 0.02158 |
| identity override (neutral control) | 0.09279 | 0.11625 | 0.00672 | 0.02167 |
| GT normals | 0.09461 | 0.11630 | 0.00673 | 0.02180 |
| GT minus original | **+0.00220** | **+0.00038** | +0.00014 | +0.00022 |

Replacing the lobe shading normals with the GT mesh normals leaves the extra
highlight essentially intact: the over-bright signed residual does not drop
(it rises by 0.0022) and the MAE does not improve (it rises by 0.0004).  The
local-normal explanation is therefore **not supported**.  Per the
pre-registered decision rule, the next check is the base colour and the
incident directions that carry the largest `w*Le`; no further normal work on
this lobe is warranted.

### 4.5 How much is the 0129 lobe worth, and where does its radiance come from?

**1. Value of the lobe (official metric, archived 256 spp + denoise).**
Replacing only the 1,191 lobe pixels of frame 0129 with the GT linear values
raises that frame from 27.4537 to 29.4931 dB (+2.039).  With the other 19
frames unchanged, the 20-frame mean goes from 27.7021 to 27.8041 dB:
**+0.102 dB upper bound** - about 5% of the 1.998 dB novel-view gap to the
complete NeRF and far below the 1.765 dB relight gap.

**2. Directional contributions** (same §4.3 paths, 24 x 48 equal-angle bins of
the incident direction, luminance of `w*Le` summed per bin and divided by the
pixel count).  Validation: the binned sums reproduce the archived render,
lobe 0.6525 vs 0.6593 and control 0.5362 vs 0.5177 per-pixel luminance (64 vs
256 spp).  The lobe receives 0.1163 more luminance per pixel than the control
on average.  Background/miss paths contribute 0.0071 (lobe) vs 0.0021
(control) per pixel and do not explain it.  The positive difference is
**dispersed**: the best bin carries 4.3%, the top 5 bins 18.8%, the top 10
34.3%, the top 15 44.9%; the strongest bins lie around theta 41-56 deg, phi
-72 to -34 deg.  There is no small set of directions that explains the lobe.

**3. Cross-view recurrence.**  Sampling the sRGB residual on the top-5% GT
luminance pixels of every held-out frame gives a median signed residual of
-0.0013 with 8/20 frames positive; the strong over-bright highlights are
concentrated in 0129 (+0.051), 0079 (+0.044), 0099 (+0.033), 0019 (+0.029)
and 0189 (+0.028).  In the GT-highlight regions of the 20 frames there is no
consistent over-brightness.  Whether the same right-shoulder surface point is
over-bright from other views is **not yet verified**: the GT top-5% mask can
miss a wrong highlight that GS creates where the GT is darker, and the
projection attempt did not validate (38 px median reprojection error), so it
cannot track the same point.

**Decision.**  The upper bound is small (+0.102 dB on the 20-frame novel mean),
the extra radiance has no concentrated direction, and the 20-frame GT
highlight regions show no consistent over-brightness.  The 0129 line is
closed; local base-colour replacement is not worth a run.  This bound applies
to the novel view only and does not constrain the 1.765 dB relight gap; the
remaining budget should go to that gap.

### 4.6 Where the 1.765 dB relight gap lives (pixel classes)

**Data.**  Both arms' official relight renders survive as
`<env>/<idx>-masked-img.png` (GT | prediction, sRGB).  The complete NeRF
checkpoint is gone (only step-2010 remains), and a fresh GS float render did
not reproduce the official images exactly (systematic MC offset), so the
analysis uses the official 8-bit predictions for both arms; the GT halves are
identical between arms, and the 8-bit PSNRs reproduce the official metric to
0.03 dB (GS 27.166 vs 27.193, NeRF 28.851 vs 28.876 for lythwood, etc.).  The
official metric stays the main number; this table is an 8-bit diagnostic.

**Regions** per frame: contour ring (foreground minus its 5-px inner erosion),
then the interior split by GT sRGB luminance into low 20%, mid 60%, high 20%.
All shares below are of the total (GS-NeRF) squared-error difference.
Validation: the four exclusive regions sum back to the full foreground by
construction; the per-arm PSNR gap is reproduced to 0.01 dB.

| env | contour share | low20 | mid60 | **high20** | GS signed lum (contour/low/mid/high) | NeRF signed lum (same order) |
|---|---:|---:|---:|---:|---|---|
| lythwood | 28.1% | 1.0% | **54.7%** | 16.3% | -0.014 / -0.012 / -0.015 / -0.008 | +0.005 / +0.013 / +0.008 / +0.002 |
| ballroom | 17.8% | 0.5% | 39.4% | **42.3%** | -0.026 / -0.008 / -0.025 / -0.035 | +0.007 / +0.016 / +0.017 / +0.018 |
| cathedral | 24.9% | -3.0% | **43.3%** | 34.8% | -0.023 / -0.009 / -0.024 / -0.028 | +0.005 / +0.011 / +0.015 / +0.017 |

Reproduced PSNR gaps: -1.686 / -1.886 / -1.713 dB versus official
-1.683 / -1.893 / -1.719.

**Reading.**  The gap is not in the darkest interior (low20 ~0) and only
18-28% sits on the contour.  The bulk is in the interior mid-bright band
(largest single share in all three envs, 39-55%) plus the bright 20%
(16-42%).  GS is **darker than GT in every region and every environment**,
while NeRF is slightly brighter, so the next zero-training intervention should
be a **full-object base-colour correction** (scale/offset on the learned base
colour), as pre-registered for this pattern.  The bright-band share in
ballroom and cathedral is large enough that the correction must be checked
per environment, not only on the mid band.

### 4.7 Zero-training base-colour x1.10 intervention

**Setup.**  From the GS step-2319 checkpoint, the linear
`principled-bsdf.base_color.volume.data` three channels are multiplied by
**1.10** and clamped to the parameter's valid range [1e-5, 1.0]; channel
ratios, SDF, roughness 0.3097 and the light are unchanged.  Surface-band
(|sdf| < 0.02) mean goes 0.664/0.634/0.371 -> 0.730/0.697/0.408; 0.26% of
band channel values hit the upper clamp and 0.64% of band voxels have any
channel clamped.  The gain is a diagnostic amplitude (the GS-NeRF band-mean
difference is of this order), not a material scale estimate.  Variant
checkpoint sha256 `17adf8ee...41873`, metadata in `bc110_meta.json`.

**Baseline alignment.**  The fresh g=1 evaluation through the original entry
point (`eval.py`, same config, frames, seed and 512 spp) reproduces the
official endpoint exactly: 27.1927 / 27.3826 / 27.4278.

**Result** (three-environment relight, official metric):

| env | g=1.00 | g=1.10 | delta |
|---|---:|---:|---:|
| lythwood | 27.1927 | 28.4277 | **+1.2350** |
| ballroom | 27.3826 | 28.7636 | **+1.3810** |
| cathedral | 27.4278 | 28.7286 | **+1.3008** |
| **mean** | **27.3344** | **28.6400** | **+1.3056** |

(The deltas are column differences of the two endpoints from the same
metric.json files; the per-frame region analysis below uses its own mean of
per-frame PSNRs and differs by about 0.004 dB.)

**Region changes** (contour ring and interior low/mid/high as in §4.6;
signed luminance residual per region, and the squared-error change of g=1.10
relative to g=1.00):

| env | region (share) | signed lum g=1 | signed lum g=1.10 | SSE change |
|---|---|---:|---:|---:|
| lythwood | contour (13.2%) | -0.0138 | +0.0004 | -5.9% |
| | low20 (17.6%) | -0.0124 | +0.0101 | -12.5% |
| | mid60 (55.9%) | -0.0154 | +0.0015 | **-38.2%** |
| | high20 (13.3%) | -0.0082 | -0.0026 | **-38.3%** |
| ballroom | contour (13.2%) | -0.0258 | -0.0063 | -16.5% |
| | low20 (17.4%) | -0.0078 | +0.0130 | +7.9% |
| | mid60 (52.1%) | -0.0249 | +0.0010 | **-41.0%** |
| | high20 (17.3%) | -0.0348 | -0.0083 | **-30.6%** |
| cathedral | contour (13.2%) | -0.0226 | -0.0042 | -12.5% |
| | low20 (17.5%) | -0.0092 | +0.0069 | -6.0% |
| | mid60 (52.0%) | -0.0238 | -0.0003 | **-37.7%** |
| | high20 (17.3%) | -0.0283 | -0.0034 | **-30.6%** |

**Decision.**  All three environments improve (+1.24 / +1.38 / +1.30 dB), the
mid-bright negative residual is essentially removed (about -0.02 -> 0.00), and
the bright band that carries 16-42% of the gap improves in every environment
(SSE -30.6% in both ballroom and cathedral, -38.3% in lythwood); only the
ballroom low20 region gets slightly worse (+7.9% SSE, 0.5% of the gap, and the
environment still gains +1.38 dB).  With geometry, roughness and light fixed,
a uniform 10% brightening recovers **+1.3056 dB**, reducing the relight gap to
the complete NeRF from 1.765 to **0.4595 dB**.  The next question is therefore
not another gain sweep: it is why the joint training settled on a base colour
roughly 10% too dark (light-scale/material optimisation), rather than the
same material's response to different light directions.  The 1.10 amplitude
was chosen from the GS-NeRF material means, so **28.6400 is an endpoint
diagnostic**, not a training-observations-only score; the original GS result
remains **27.3344**.

### 4.8 Does the training objective want the base colour brighter or darker?

Two checks on the existing checkpoint, no training.

**1. The x1.10 variant on the original capture light (novel views).**  Same 20
held-out frames, 256 spp + denoise, same scoring.  The original is 27.7021 dB
(§3.9); the x1.10 variant gives **26.4885 dB, -1.2136 dB**.  19 of 20 frames
get worse (only 0169 improves, +0.25 dB), per-frame differences -0.07 to
-2.39 dB.  The brightening that recovers +1.3056 dB on the relight
environments therefore **degrades the capture-light novel views**.

**2. Direction of the training loss at a=0.**  Under the original capture
light (GS environment), `base_color(a) = clip(exp(a) * base_color)`; the
training loss is `relative_max_l1` (no mask, the MI-phase view loss) on four
training frames per rotation group, same render seed for the two sides of a
central difference at a=+-0.05.  This measures the endpoint (parameter-averaged)
state.  `dL/da < 0` means the loss wants a brighter base colour.

| rotation group | mean dL/da | median | signs (4 frames) |
|---|---:|---:|---|
| 0 deg | -0.0056 | +0.0033 | -, +, +, - |
| 90 deg | +0.0040 | +0.0098 | +, -, +, + |
| 180 deg | **-0.0247** | -0.0286 | -, -, -, + |
| 270 deg | -0.0085 | -0.0022 | -, +, +, - |
| all 16 | -0.0087 | +0.0008 | 8 negative, 8 positive |

The direction is **not consistent**: the 180 deg group wants brighter, the
90 deg group wants darker, the 0/270 deg groups are split, and the overall
median is essentially zero.  The magnitudes are small (a few percent of the
loss per unit `a`).

**Caveat and follow-up.**  `relative_max_l1` detaches the predicted image in
its denominator, so the optimizer's gradient at a=0 uses a fixed per-pixel
scale s0 = 1/(1e-3 + max(pred0, ref)).  The table above is a central
difference with the denominator recomputed at each a; §4.9 re-measures the 16
frames with s0 fixed at a=0 (and attempts a direct autograd cross-check) before
the pose dependence is treated as a mechanism.

**Reading.**  The joint fit sits in a light-material compensation that is
pose-dependent: a single global brightening helps the external relight
environments but breaks the capture-light fit, and the training loss itself
does not ask for one global direction across light poses.  This rules out
"training simply stopped at a globally dark solution"; per the pre-registered
rule for opposite group signs, the grouped result is kept and the next step is
to examine the capture-light pose/intensity and its compensation with the
base colour, not material-update mechanics or another gain sweep.  The
x1.10 relight number (28.6400) remains an endpoint diagnostic; the
training-observations-only GS score is 27.3344.

### 4.9 Verifying the pose-dependent gradient and checking the light on the background

**1. Gradient with the denominator frozen at a=0.**  `relative_max_l1` detaches
the predicted image in its denominator, so the optimizer's gradient at a=0
uses s0 = 1/(1e-3 + max(pred0, ref)).  Re-measuring the same 16 frames with s0
fixed on both sides (64 spp, same render seed), and cross-checking with direct
autograd (`params` bound in `mi.render`, gradient read from the base-colour
tensor) on one 90-degree and one 180-degree frame:

| rotate | shared-denominator mean | median | signs | autograd spot check |
|---|---:|---:|---|---|
| 0 | -0.0038 | +0.0032 | -, +, +, - | |
| 90 | +0.0076 | +0.0120 | +, -, +, + | frame 55: **-0.0233** |
| 180 | -0.0156 | -0.0183 | -, -, -, + | frame 100: **-0.0488** |
| 270 | -0.0031 | +0.0015 | -, +, +, - | |
| all | -0.0038 | +0.0032 | 8 negative / 8 positive | |

The sign pattern is the same as the self-denominator version; the 16-frame
group trend therefore survives freezing the denominator.  Direct autograd
checks now cover both signs: frame 55 (90 deg) -0.0233, frame 65 (90 deg,
positive finite difference) **+0.0108**, frame 100 (180 deg) -0.0488.  The
group dependence is real, not an artefact of the detached denominator, and the
90-degree group's positive majority also has a direct gradient check.

**2. The capture light on the background** (frozen GS queried along the
actual camera rays, all lamp pixels plus an 8-pixel background grid; training
frames use the validated rotation path): predicted/observed integral ratio,
by rotation group:

| group | lamp ratio | ordinary-background ratio | background residual | lamp centroid offset |
|---|---:|---:|---:|---:|
| 0 (train) | 0.168 | 1.116 | +0.016 | - |
| 90 (train) | 0.313 | 1.187 | +0.161 | 14.8 px |
| 180 (train) | 0.448 | 1.495 | +0.289 | - |
| 270 (train) | 0.313 | 1.138 | +0.075 | 3.2 px |
| 0019 (held out, 0 deg) | 0.707 (2,930 lamp px) | 1.404 | +0.265 | - |
| 0039 (held out, 0 deg) | 0.396 (348 lamp px) | 1.506 | +0.209 | - |

The fitted light **under-predicts the observed lamp region** by factors 1.4-6
and **over-predicts the ordinary background** by 12-51%, with a clear group
ordering (180 deg least lamp underfit, largest background over-prediction).
The numbers are predicted/observed ratios **within the observed lamp region**;
the lamp position and width change the ratio, so they do not directly quantify
peak or total lamp intensity.  The magnitude is also consistent with the known
representation limit of the 4,608-Gaussian sheet (the light-only forward test
had a lamp MAE of 37.4), so the absolute ratios are not a clean
light-intensity measurement.  The two held-out rotation-0 frames that have
lamp pixels (0019/0039) show the same direction (lamp underfit, background
over-predicted); the other sampled held-out views have no background pixels
above the lamp threshold, so their lamp ratio is undefined.

**Reading.**  The gradient direction is verified but remains pose-dependent,
and the background bias is also pose-dependent; however the two do **not**
align in a simple compensation picture - the 180-degree group wants a brighter
material while its light under-fits the lamp the least, so "the fitted light is
globally too dark/bright" does not explain the pattern.  Per the
pre-registered rule this is the case to compare the visible material regions
and highlight composition per rotation group before changing the emitter.
The global x1.10 base-colour correction remains a diagnostic, not a model fix.

### 4.10 Do the 90- and 180-degree groups look at different surfaces, or disagree on the same ones?

**Method.**  For the eight frames of the 90 and 180 degree groups, at a=0 with
the frozen denominator s0, the per-pixel signed contribution to dL/da is
`mean_ch[s0*sign(pred0-ref)*dpred/da]` with `dpred/da` from a same-seed central
difference (64 spp).  Hit points come from a 1-spp path dump; eight coarse
surface regions are k-means clusters of the object coordinates, shared across
frames.  Validation: the per-pixel contributions sum to each frame's
finite-difference dL/da (e.g. 45: 0.00704 vs 0.00750; 100: -0.04233 vs
-0.04109); group sums 90 **+0.0291** (FD +0.0303), 180 **-0.0654** (FD -0.0625).

| group | foreground pixels | background contribution | contour contribution |
|---|---:|---:|---:|
| 90 | 8 frames | -1.5e-5 | -0.0010 |
| 180 | 8 frames | +1.9e-4 | -0.0068 |

**Common surfaces.**  Six of the eight clusters are visible in both groups
(regions 0,1,2,3,5,7), covering **100%** of the 90-degree foreground and
**82.8%** of the 180-degree foreground.  The two groups therefore do see
largely the same surfaces.  Weighting each group by its own visible-region
shares gives per-pixel contributions +1.96e-7 (90) and -4.73e-7 (180);
reweighting both groups to the same region shares gives +2.00e-7 and
-1.12e-7.  The group difference drops from 6.69e-7 to 3.12e-7 (**a 53%
reduction under this coarse partition and this reweighting rule**; it is not
an estimate that the remaining 47% is caused by light pose, and 17.2% of the
180-degree foreground lies outside the common regions).

**Highlight split** (top 10% observed luminance inside the foreground, fixed
rule): highlight pixels carry -0.0067 of the 90-degree group's total +0.0291
(and the rest +0.0358); for 180 degrees the highlight contribution is -0.0120
of -0.0654 (rest -0.0536).  On the raw (unreweighted) totals, the ordinary
pixels account for 0.0358 - (-0.0536) = 0.0894 of the 0.0947 group difference,
i.e. **about 94% of the raw group difference comes from pixels outside the top
10% highlights**.  The highlight split and the common-region reweighting are
two separate tables; applying both conditions at once is the first task of
§4.11.

**Reading.**  About half of the apparent pose dependence is explained by which
surfaces each view sees; §4.11 refines this on point-matched surfaces: the
sign flip disappears over the whole matched set, remains in the two dominant
common regions (2 and 5), and the four-cell forward there attributes the
residual to the light pose rather than the view response.

### 4.11 Matched surfaces and the light-pose vs view-response split

**1. Matching the same surface points.**  From the per-frame arrays of §4.10
(hit points, contributions, masks) the 90- and 180-degree observations are
matched in 3D: nearest partner within 0.01, GT vertex normals within 20
degrees.  Of 148,072 (90 deg) and 140,696 (180 deg) foreground observations,
**48,961 pairs** match (coverage 33.1% / 34.8%; median partner distance
0.00072 scene units, median normal angle 0.0 deg).

On all matched ordinary pixels (42,163 pairs, no top-10% highlight) the mean
contributions are +6.9e-7 (90 deg) and +1.3e-7 (180 deg) - both positive, i.e.
on the whole matched set the sign flip disappears.  But in the two dominant
common regions the means stay opposite:

| matched ordinary region | pairs | mean 90 deg | mean 180 deg | opposite-sign pairs |
|---|---:|---:|---:|---:|
| region 2 | 9,232 | -1.0e-7 | +7.5e-7 | 50.6% |
| region 5 | 3,709 | +3.6e-7 | -1.1e-6 | 53.0% |

So the global sign flip is mostly surface composition, but on the shared
regions 2 and 5 a residual opposite update remains, which is why the four-cell
forward was run.

**2. Four-cell forward** (150 matched ordinary points per region, 256
cosine-weighted directions, same directions for both light poses; fixed hit
point, GT normal, base colour and roughness; stock-principled proxy):

| region | E(90)/E(180) | light effect @wo90 | light effect @wo180 | view effect @90 light | view effect @180 light | pred>obs (90/180 real) |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1.67 | +9.6% | +21.6% | +0.1% | -3.4% | 8% / 24% |
| 5 | 1.05 | 0.0% | +7.5% | -0.1% | -2.4% | 0% / 6% |

The **light pose dominates**: at fixed view, switching the light changes the
outgoing radiance by up to 22% (region 2), while at fixed light, switching the
view changes it by at most 3.4%.  The view-independent irradiance ratio is
1.67 in region 2 and 1.05 in region 5.  The real-cell Monte-Carlo prediction
is below the observation at 76-100% of the sampled points in both poses
(pred>obs in only 0-24%), consistent with these surfaces being too dark under
the fitted capture light, though the proxy BSDF, GT normals and the omission
of visibility make the absolute values approximate.

**Reading.**  The residual opposite base-colour update on the shared surfaces
is tied to the **incident light distribution of the two poses** (region 2 in
particular), not to the material's view response.  The next check is the
emitter's incident light at these points - the same pattern seen in the
background check (lamp underfit, ordinary background over-predicted) - before
any per-pose gain or emitter change.  No new training.

### 4.12 Near lamp vs the rest of the shell in region 2

**Real-cell alignment.**  The per-pixel contributions of §4.10 already come
from the real renderer (SDF shading normals, principled BSDF, visibility, MIS)
with the actual 90/180 camera and light combinations, not from the §4.11
proxy.  On the matched ordinary points they reproduce the opposite signs:
region 2 -1.0e-7 (90 deg) vs +7.5e-7 (180 deg); region 5 +3.6e-7 vs -1.1e-6.

**Emission split.**  The image-only light has 4,608 Gaussians on the
fib_sphere(4608) x 1.5 grid; the 51 moved lamp rows are recovered by
comparing the stored centres with the analytic base grid.  The split keeps the
full geometry, ordering, opacity and index and only zeroes the SH of the other
group (emission clamp -> 0).  Path-sum estimates from 1-spp dumps were too
noisy and did not reproduce the rendered increment in image units, so their
shares are discarded; both methods agree on the direction (180 degrees
brighter).  The split below re-renders the eight frames with full / near-only /
far-only emission at 64 spp; closure `P_near + P_far = P_full` holds to
1.000000 for both observations.

| region | P90 = near+far | P180 = near+far | change 90->180 | near share | far share |
|---|---:|---:|---:|---:|---:|
| 2 | 0.006 + 0.247 | 0.111 + 0.233 | -0.0915 | **115.6%** | -15.6% |
| 5 | 0.037 + 0.306 | 0.517 + 0.332 | -0.5059 | **94.8%** | 5.2% |

The near lamp accounts for the whole pose difference in region 2 (the far
shell slightly opposes it) and 95% in region 5.  Careful wording: the near
lamp dominates **the predicted brightness increment between these two real
camera-light combinations**, not the base-colour gradient itself.

**Direction check.**  The extra light at 180 degrees is consistent with the
region-2 real gradient wanting the material darker at the 180-degree
observations (+7.5e-7) and brighter at the 90-degree ones (-1.0e-7).

**Conclusion.**  The near lamp dominates the predicted brightness increment
between the two poses.  Whether that increment is itself an error is a
separate question, answered in §4.13: the observed pose difference already
accounts for most of it, so this does not by itself justify redistributing the
near lamp.

### 4.13 Model pose difference vs the observed pose difference

**Same units.**  The eight 90/180 frames are rendered at 64 spp; for the
matched ordinary points of regions 2 and 5, the model prediction P (linear
luminance) and the observed image Y are compared per pixel.  No path sums are
used, so P and Y share the image units.

| region | P90 | P180 | Y90 | Y180 | predicted increment P180-P90 | observed increment Y180-Y90 | excess | pairs with excess > 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.2528 | 0.3443 | 0.2563 | 0.3384 | **+0.0915** | **+0.0821** | **+0.0093** | 59.6% |
| 5 | 0.3428 | 0.8488 | 0.3307 | 0.9809 | **+0.5059** | **+0.6503** | **-0.1443** | 31.8% |

(The increments are 180-90 throughout; the earlier draft used 90-180 and its
excess signs and per-pixel fractions are flipped here.)

**Reading.**  In region 2 the observation reproduces about 90% of the model's
pose increment; the model over-predicts it by 0.0093 (11% of the observed
increment) and the per-pixel excess is mixed (59.6% positive).  In region 5 the
model's increment is 22% *smaller* than observed (the model under-predicts the
brightening at 180 degrees).  Neither region shows the over-bright
pose-increment that a near-lamp core-to-ring redistribution would correct;
region 5 points the other way.  Per the pre-registered rule, the observed pose
difference already explains most of the model's increment, so the local
0129/region-2 line is closed here: no near-lamp redistribution, no per-pose
gain, and no new training on this basis.

### 4.14 Coupling base colour x1.10 with the capture light x0.9091

**Setup.**  From the u320 endpoint: the light's 4,608 Gaussians have their
actual linear emission multiplied by 0.9091 (`light_09091.pt`; mean emission
0.9348 -> 0.8498, max 177.1, sha256 `a7af5250...df64d`).  Two arms render the
20 held-out novel frames only (256 spp + denoise):
  C = original object + dimmed light;
  D = x1.10 base-colour object + dimmed light.
The relight environments use the external env maps (§4.3), so C reuses A's
27.3344 and D reuses B's 28.6400.

| arm | base colour | light | novel PSNR | relight PSNR |
|---|---:|---:|---:|---:|
| A original endpoint | 1.00 | 1.00 | 27.7021 | 27.3344 |
| B base colour only | 1.10 | 1.00 | 26.4885 | 28.6400 |
| C light only | 1.00 | 0.9091 | 27.2566 | 27.3344 |
| **D both** | **1.10** | **0.9091** | **27.8138** | **28.6400** |

Per-frame novel differences: C-A **-0.4455** (5/20 positive); D-A
**+0.1117** (14/20 positive, range -0.15 to +0.60); D-B **+1.3253**
(18/20 positive); (C-A) minus (D-B) is negative on all 20 frames
(-0.89 to -2.73): dimming the light alone hurts, but with the brighter base
colour it does not.

**Background cost** (same rendered frames, GT split at luminance 20):
dimming changes the lamp region from MAE 43.16 / ratio 0.567 to **44.97 /
0.515** (worse) and the ordinary background from 0.2463 / 1.247 to **0.2332 /
1.133** (better).  The two move in opposite directions, as expected, and this
is invisible to the foreground PSNR.

**Decision.**  The main criterion holds: D returns the novel view to the A
level (27.8138 vs 27.7021, +0.11 dB, within the same-protocol spread) while
keeping the +1.3056 dB relight gain of the x1.10 base colour.  The 0.9091
factor was fixed in advance, not selected on held-out frames, so this shows
that a light/base-colour scale compensation can explain a large part of the
endpoint trade-off — not yet a recipe that can be derived from training
observations alone.  The lamp-region background cost is the price and must be
addressed if the light scale is used.  Keep the original GS endpoint as the
baseline; no new 320-step training until a training-observable scale rule is
formulated.

### 4.15 Can the training images choose the light/base scale?

**Setup.**  One free parameter s: capture light x s, linear base colour / s
(product unchanged), everything else frozen at A.  The 180 training views are
split into two halves stratified by rotation group (2 views per group per
half): H1 = [0,10,45,55,90,100,135,145], H2 =
[30,40,75,85,120,130,165,175].  Objective: a fixed per-frame foreground sRGB
PSNR (32 spp, seed 0), averaged over the 8 frames of a half.  Grid fixed in
advance: 0.85, 0.90, 0.95, 1.00, 1.05, 1.10 (D corresponds to 0.909).  NeRF,
the relight environments and the 20-frame test split are not used.

| s | H1 mean PSNR | H2 mean PSNR |
|---:|---:|---:|
| 0.85 | 24.914 | 25.853 |
| 0.90 | 24.987 | 25.901 |
| 0.95 | 25.044 | 25.926 |
| 1.00 | 25.086 | **25.931** |
| 1.05 | 25.114 | 25.918 |
| 1.10 | **25.129** | 25.887 |

Selections: H1 picks **1.10** (the grid edge), H2 picks **1.00** - they
disagree.  Cross-values: s=1.10 scores 25.887 on H2 (below H2's own 1.00
value of 25.931); s=1.00 scores 25.086 on H1 (below H1's 1.10 value of
25.129).  The whole curves span only **0.215 dB (H1)** and **0.079 dB (H2)**,
comparable to the same-protocol evaluation/render noise, and neither half
prefers the D setting (~0.909).

**Decision (pre-registered stop).**  The two training halves select different
scales and the landscape is flat at the noise level, so the training
foreground constrains the **product** of light and base colour but cannot
reliably separate the two.  The scale used in D therefore cannot be derived
from the capture-training observations alone; it was fixed from an external
argument (§4.7 material means).  This closes the scalar-scale search: no
variant F, no further 320-step training.  The original GS result remains
27.3344 / 27.7021 dB; D's 28.6400 / 27.8138 dB is reported as a scale
compensation experiment, not as a training-observable setting.  Cost of the
selection run: six scales x 16 frames at 32 spp, about 40 min of GPU time.

### 4.16 Can the background-fitted GS emitter predict the light at the object? (synthetic known-truth check)

(The light-validation experiment proposed as the next step is recorded here as
§4.16; the preceding §4.15 is the training-observation scale estimate.)

**Setup.**  A synthetic Mitsuba room (4 x 4 x 2.8, diffuse walls, two blocks, a
1 x 1 wall lamp of radiance 25 on the -x wall) is rendered from 200 orbit
views (180 training, 20 test, cameras at radius 0.62 around the object centre,
fov 55, 64 spp).  Ground-truth incident-radiance maps (spherical sensor,
256 x 128, 256 spp) are rendered at three held-out positions: the object
centre and +/-0.5 m.  A 4,608-Gaussian fib shell (radius 1.5, base scale
0.0431) is fitted from 737,280 sampled training-background rays with the same
weight model (stride 8, FISTA 2k, non-negative).  The fit reproduces the
training-view means to 0.91-1.13x.  The fitted light is then queried along the
same spherical-sensor directions at the held-out positions (no object, no
mask).

| position | total incident ratio (pred/GT) | median relative error | diffuse irradiance ratio (px/nx/py/ny/pz/nz) | glossy mirror ratio |
|---|---:|---:|---|---|
| centre | 1.11 | 0.78 | 0.64 / 1.28 / 1.36 / 1.55 / 0.75 / 1.46 | ~0 for all tested normals |
| -0.5 m | 1.36 | 1.00 | 0.49 / 1.28 / 2.00 / 2.18 / 1.30 / 2.44 | 0 / 0 / 0.27 / 0.27 / 0 / 0 |
| +0.5 m | 0.92 | 0.51 | 0.82 / 1.11 / 0.98 / 1.09 / 0.51 / 0.94 | 0.14 / 0.14 / 0 / 0 / 0 / 0 |

(The glossy column is a 10-degree cone around the mirror direction for one
fixed view; the diffuse ratios integrate the incident map over cosine-weighted
normals.)

**Reading.**  The total incident power at the object positions is predicted to
within about +/-10-36%, but the **angular distribution is not**: diffuse
irradiance ratios span 0.49-2.44 (errors up to 2x, varying with position), and
at mirror directions the fitted light often returns almost none of the lamp
(ratios near 0 rather than 1).  In an earlier version of the scene where the
lamp was outside every camera's fov, the total incident ratio dropped to
**0.26-0.27** and the ceiling-direction irradiance to 0.02: light directions
never observed in the training backgrounds cannot be predicted at all.

**Decision.**  This is the "grey sphere roughly right in total but the glossy
highlight wrong, and the error changes with position" case from the
pre-registered table: the next work should target the GS emitter's **spatial
and angular representation** (shell placement/geometry and per-Gaussian
radiance), not the absolute photometric scale alone.  The 51 near-lamp
Gaussians of the Teapot scene are one instance of this limitation.  No new
320-step training is implied until a representation change is specified.

### 4.17 Lamp geometry vs shell: does putting the lamp where it really is help?

**Arms.**  Same room, training rays, solver, budget and held-out positions as
§4.16.  A = fixed shell (radius 2.2, outside the room walls); B = the shell
Gaussians whose directions from the centre hit the known 1 x 1 wall lamp are
moved onto that face (positions/size from the scene in the shell's local
frame; radiance re-estimated from the same images with the same solver).
The first B attempt used the world z of the lamp without subtracting the shell
centre height, which placed the moved Gaussians above the face; the error was
found by the §4.18 ray audit and fixed (87 Gaussians now sit on the face).

| position | arm | total ratio | lamp-region integral ratio | outside ratio | lamp centroid error | glossy mirror ratio |
|---|---|---:|---:|---:|---:|---:|
| centre | A | 1.164 | 0.191 | 2.533 | 0.65 deg | 0.0 |
| centre | B | 1.140 | 0.140 | 2.533 | 0.76 deg | 0.0 |
| -0.5 m | A | 1.188 | 0.193 | 3.278 | 0.78 deg | 0.0 |
| -0.5 m | B | 1.160 | 0.145 | 3.281 | 0.97 deg | 0.0 |
| +0.5 m | A | 1.100 | 0.200 | 2.007 | 0.49 deg | 0.07 |
| +0.5 m | B | 1.079 | 0.146 | 2.007 | 0.50 deg | 0.07 |

**Reading.**  With the corrected placement, moving the lamp Gaussians onto the
true face does **not** help: the lamp-region integral falls from 0.19-0.20 to
0.14-0.15, the centroid error stays similar or grows slightly, and the outside
ratio is unchanged (the non-lamp fit is the same).  The original identical A/B
values were the local-frame bug, not a real invariance.

**Decision.**  This is the pre-registered case "the lamp position is changed
but the lamp-region integral / highlight is still clearly low": the next check
is the lamp Gaussians' **angular footprint, opacity and radiance solve**, not
further refinements of the lamp centre.  §4.18 performs the per-ray audit that
locates the loss.
GT/A/B maps per position with the visible lamp outline and the training-camera
coverage of the lamp cells.

### 4.18 Per-ray audit: why the lamp Gaussians do not light the lamp

**Method.**  Lamp-core, lamp-edge and outside rays are taken from each held-out
position (Mitsuba first hit confirms the lamp core/edge rays hit the emissive
1 x 1 face).  The same origin and direction go through the normal indexed query
and through the full (brute-force) query with arm B's geometry.  The 87 lamp
rows' decoded linear emission is set to 0 and to 1; the difference is the
effective composite weight W_lamp(r).  Selection, support hits, depth
truncation and the transmittance/alpha sum are replicated for each ray.

| position | ray | GT lum | B actual | W_lamp | lamp cand / hit / selected | alpha sum | W at depth 8 |
|---|---|---:|---:|---:|---|---:|---:|
| centre | core | 23.6 | 1.33 | 0.139 | 2 / 2 / 2 | 0.139 | 0.139 |
| centre | edge | 23.2 | 4.63 | 0.556 | 1 / 1 / 1 | 0.697 | 0.556 |
| centre | outside | 0.19 | 4.54 | 0.0 | 0 / 0 / 0 | 0.803 | 0.0 |
| -0.5 m | core | 25.7 | 1.33 | 0.139 | 81 / 81 / 2 | 0.139 | 0.139 |
| -0.5 m | edge | 25.7 | 4.85 | 0.556 | 34 / 34 / 1 | 0.736 | 0.556 |
| -0.5 m | outside | 0.19 | 4.43 | 0.0 | 6 / 6 / 0 | 0.790 | 0.0 |
| +0.5 m | core | 23.2 | 1.33 | 0.139 | 81 / 81 / 2 | 0.139 | 0.139 |
| +0.5 m | edge | 22.8 | 4.51 | 0.556 | 56 / 56 / 1 | 0.676 | 0.556 |
| +0.5 m | outside | 0.16 | 4.43 | 0.0 | 36 / 36 / 0 | 0.784 | 0.0 |

The indexed and full queries give the same W (0.139 / 0.556 / 0).  With a
depth cap of 8 instead of 2 the numbers are unchanged: the loss is not the
candidate index, the coordinate transform or the depth truncation.

**Reading.**  On a ray that unambiguously hits the lamp, the 87 lamp Gaussians
enter the candidate list (81 of them at the off-centre positions) and are hit,
but the two nearest rows composite to alpha **0.139** and produce only
**1.33** of the GT 23.6 (B is darker than A's 4.4 at the same core rays); the
edge ray gives alpha 0.556 and 4.6-4.9.  The fitted emission of these rows is
about 10 rather than the true 25, so both the footprint/alpha coverage and the
radiance solve contribute.  Outside rays correctly get W=0.

**Decision.**  This is the "lamp enters candidates and is hit, but the weight
is small" case: the next work is on the **lamp Gaussians' footprint (scale /
opacity / count) and the radiance solve on the lamp face**, not on the index,
the coordinate frame or the lamp centre.  The geometry move of §4.17 failed
for this reason (the corrected B is darker at the core than A).  C, the NeRF
arm and any new training remain paused until this representation change is
specified.

### 4.19 Why the lamp weight is low: coverage, not blocking or selection

**Method.**  All lamp-visible rays from the three held-out positions (every
second pixel) are evaluated three ways with arm B: (1) the normal indexed
query; (2) only the 87 lamp Gaussians (their own index/compositing); (3) a
full compositing of all support hits sorted by depth, with no top-k or depth
cap.  W_lamp is the emission-0-versus-1 difference in each case.  A per-row
table is taken for the off-centre lamp-core ray.

| position | region | W normal | W lamp only | W all hits | pred (fitted) | pred (emission 25) | GT |
|---|---|---:|---:|---:|---:|---:|---:|
| centre | core (128) | 0.360 | 0.360 | 0.362 | 3.15 | 9.02 | 23.18 |
| centre | edge (72) | 0.315 | 0.320 | 0.316 | 3.47 | 8.99 | 23.09 |
| -0.5 m | core (251) | 0.368 | 0.368 | 0.370 | 3.19 | 9.23 | 23.45 |
| -0.5 m | edge (98) | 0.300 | 0.304 | 0.302 | 3.70 | 9.02 | 21.26 |
| +0.5 m | core (78) | 0.368 | 0.368 | 0.369 | 3.20 | 9.20 | 23.40 |
| +0.5 m | edge (58) | 0.300 | 0.302 | 0.301 | 3.24 | 8.50 | 20.41 |

**Per-row detail** (-0.5 m, ray to the lamp-face centre): two lamp rows are
selected; intersection distances 1.426 / 1.439, kernel values **0.102 / 0.049**,
alphas 0.097 / 0.047, incident transmittances 1.0 / 0.903, final T*alpha
0.097 / 0.042 (sum 0.139 - the number seen in §4.18).  So a "hit" in the code
means the ray passed the support-bounding test, not that it crossed a dense
part of the kernel: the ray meets the Gaussians at their edges.

**Reading.**
- Blocking and selection are ruled out: lamp-only and all-hits compositing
  give the same W as the normal query (0.36/0.30 at core/edge).
- Coverage is the limit: the 87 Gaussians on the face give at most
  W ~ 0.36, so even with the true emission 25 the core prediction is only
  ~9.0-9.2 against GT 23.2-23.4 (about 40%).
- The radiance solve is a second, smaller factor: the fitted emission is about
  10 (pred 3.2 at W=0.36) versus the true 25.
- The earlier single-ray core W of 0.139 was a placement sample: the map shows
  core 0.36 > edge 0.30, while that particular ray passed between centres.

**Decision.**  This is the "lamp-only and all-hits compositing still give a low
core weight" case: change the **lamp-face coverage** first (paving density,
footprint size/opacity) and then re-estimate the radiance.  Any change must be
checked against the outside region, where the current prediction is already
2.0-3.3x too high.  C and the NeRF arm remain paused.

### 4.20 Paving the same 87 Gaussians over the lamp face

**Rule (locked before looking at held-out maps).**  The 1 x 1 face is cut into
87 near-equal-area cells (9 z-bands; six bands with 10 columns, three with 9;
11% maximum area ratio).  Each of the 87 lamp rows is moved to its cell centre
with tangential scales half the cell size and the old normal thickness and
opacity; the other shell rows, the query settings and the exposure are
unchanged.  Arm P is compared with B (the moved-shell placement).

**Coverage with the lamp emission fixed at 25.**

| position | arm | core W mean | core W p10 | edge W | pred core | GT core | lamp MAE | ring ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| centre | B | 0.364 | 0.116 | 0.321 | 9.09 | 23.35 | 14.2 | 9.15 |
| centre | **P** | **0.799** | **0.687** | **0.776** | **19.97** | 23.35 | **3.69** | 10.91 |
| -0.5 m | B | 0.367 | 0.123 | 0.304 | 9.20 | 23.58 | 13.9 | 7.43 |
| -0.5 m | **P** | **0.770** | **0.557** | **0.748** | **19.25** | 23.58 | **4.33** | 9.28 |
| +0.5 m | B | 0.362 | 0.120 | 0.302 | 9.06 | 23.59 | 13.4 | 11.0 |
| +0.5 m | **P** | **0.812** | **0.702** | **0.752** | **20.30** | 23.59 | **3.52** | 12.0 |

Paving roughly doubles the core composite weight, lifts its 10th percentile
from 0.12 to 0.56-0.70 (the dark gaps are largely filled), and cuts the direct
lamp MAE from 13-14 to 3.5-4.3.  The ring just outside the lamp boundary,
however, gets **systematically more leakage** (7.4 -> 9.3, 9.2 -> 10.9,
11.0 -> 12.0): the paved footprints cross the lamp edge.

**Re-estimating the radiance from the same training images.**

| position | arm | lamp-region ratio (fit) | outside ratio (fit) | glossy mirror ratio |
|---|---|---:|---:|---:|
| centre | B | 0.140 | 2.081 | 0.0 |
| centre | P | 0.203 | 2.043 | 0.0 |
| -0.5 m | B | 0.145 | 2.692 | 0.0 |
| -0.5 m | P | 0.198 | 2.628 | 0.0 |
| +0.5 m | B | 0.146 | 1.690 | 0.069 |
| +0.5 m | P | 0.213 | 1.669 | 0.069 |

After the same solver, P recovers the lamp-region ratio to 0.20-0.21 (back to
the A level and above B), but this is only about a quarter of the gain seen at
the fixed true emission: with W ~ 0.8 the fitted lamp emission is effectively
about 6, not 25.  The **radiance solve is now the dominant limit**, and the
glossy highlight remains near zero.

**Decision.**  Paving improves the lamp core but leaks systematically across
the boundary and does not restore the glossy response after refitting, so the
pre-registered entry condition for C is **not met**.  Do not resume C or the
NeRF arm yet.  The next representation question is how to make a finite
emissive surface with a continuous interior and a **sharp boundary** (clipped
or boundary-aware footprints), together with aligning the fitted emission with
the runtime composite weight; increasing the number of Gaussians is not the
answer.

### 4.21 Why does the fitted lamp emission drop to ~6?

**Setup.**  Arm P's 87 lamp Gaussians are bound to one scalar e (a uniform
area lamp; this removes the per-Gaussian compensation).  On the actual
training rays (stride 8, 737,280 rays), the normal query at e=0 and e=1 gives
the non-lamp contribution b and the lamp weight W, so pred(e) = b + W e.
Rays are classified by the room: lamp core, lamp edge, the 1-2 px ring just
outside the lamp, and the rest.  Which rays are queried: all lamp/edge/ring
rays plus every fourth rest ray (222,824).

**Implementation check.**  pred(25) equals b + 25 W to 9.8e-15 max (mean
1.3e-17): the query is exactly linear in the emission.  An unregularised
scalar least squares on the synthetic e=25 targets recovers **e = 25.000** -
the training matrix and the runtime query agree; no implementation fix is
needed.

**Real training images.**

| region | rays | signed push at e=25 (sum) | e fitted on this region alone |
|---|---:|---:|---:|
| lamp core | 24,172 | +724.3 | **5.37** |
| lamp edge | 13,138 | +349.3 | **5.61** |
| outside ring | 13,956 | +349.8 | 10.65 |
| rest background | 171,558 | +3.3 | 0.47 |
| all selected | 222,824 | - | **5.72** |

Positive push = the loss wants e lower at e=25.

**Reading.**  The low fitted emission is **not** produced by background or
boundary-leakage pixels: the lamp's **own** core and edge training pixels
individually select e = 5.4-5.6, and the overall scalar fit gives 5.72, which
matches the per-Gaussian fit (~6).  The mechanism is visible in the
decomposition: along the lamp directions the non-lamp shell already supplies a
large b, so the solver assigns little radiance to the near lamp.  The far
shell and the near lamp compete for the same directions - a decomposition /
identifiability problem in the representation, not an optimiser artefact.

**Caveat (added after §4.23).**  The training-ray directions in this audit
were built by hand from a look-at basis and do not match the perspective
sensor's pixel mapping (see §4.23).  The observed values at the "lamp core"
training rays therefore do not correspond to the labelled pixels; the
per-region e values describe whatever the mismatched rays see.  The mechanism
is not established until the audit is redone with rays taken from the actual
perspective sensor.

**Consequence.**  The next representation change should prevent the non-lamp
shell from double-counting the lamp directions (e.g., remove/freeze the shell
Gaussians that lie behind the lamp face along observed lamp rays, or make the
lamp face exclusively own those directions), then re-fit.  Boundary clipping
alone would not fix the low emission.  C and the NeRF arm remain paused.

### 4.22 Verifying the competition explanation: scene defect found

**Arithmetic check of §4.21.**  The four-region table mixes two different
objectives: the per-region `e` values are unregularised scalar least-squares
values (sum over channels, q=1), while the "gradient push" column is the
relative-max-L1 loss gradient at e=25 with its frozen denominator.  The
identity `H_r = g_r/(25-e_r)` is valid only for a plain quadratic in e with
the same weighting, so combining the two columns into 7.04 is not a check of
the 5.72 all-ray LS value; 5.72 is the LS combination `sum_r B_r / sum_r A_r`
of the four regions by construction.  The raw `A_r`, `B_r` sums were not saved
in that run.

**Before/after split of the non-lamp contribution.**  For training lamp rays,
the P light's compositing was split at the true lamp hit distance into
non-lamp rows in front (b_before), lamp rows (W), and non-lamp rows behind
(b_after), preserving order and transmittance.  Result: **b_after = 0** for
core, edge and ring rays (the two selected contributions are the lamp itself
and, in the edge/ring cases, a small front contribution), so the
"far shell behind the lamp" part of the explanation is not supported for the
selected paths.

**Ray trace (§4.23).**  A full scan of the 180 training EXRs finds a global
maximum of **45.3**, and 33 frames have sampled lamp-core pixels; the lamp is
visible in the training set.  In frame 9 (frame max 42), a sampled direction
whose first scene hit is the lamp face at (-1.98, 0.486, 1.32) gives a
spherical-sensor reading of **19.2** from the same camera origin, but the
perspective pixel that our hand-built ray assigns (312, 0) reads 0.6.  The
scene, emitter and images are consistent; the **training-ray construction used
in §4.21/§4.22 does not match the perspective sensor's pixel mapping**.  The
earlier claim that the training images contain no lamp (views 0/20/40) was a
sample artefact.

**Status.**  The held-out results of §4.16-§4.20 (spherical sensor) stand; the
training-ray analyses (§4.21, the b_before/b_after split) are withdrawn and
must be redone with rays taken from the perspective sensor itself.  C, the
NeRF arm and any new training remain paused.  The Teapot mainline results
stand: the original GS endpoint 27.3344 relight / 27.7021 novel, and the
scale-compensation experiment D at 28.6400 / 27.8138.

### 4.23 Same-origin ray trace: the scene is fine, the training-ray construction is not

**Scan (no re-render needed).**  All 180 original training EXRs were scanned:
the global maximum luminance is **45.3** (the lamp is present), 33 frames have
sampled lamp-core pixels (stride 8), and several frames have more than 1,000
pixels above luminance 5.  The earlier "no lamp in the training images" claim
(view 0/20/40 samples) does not hold for the whole capture.

**Same-origin check.**  In frame 9 (frame max 42) a sampled direction whose
Mitsuba first hit is the lamp face at (-1.98, 0.486, 1.32) is traced three
ways:
  - scene first hit: the lamp rectangle, emitter present (Le could not be
    evaluated directly because the SurfaceInteraction copy failed; see below);
  - spherical sensor at the same camera origin along the same world
    direction: **19.2** (lamp radiance);
  - the perspective pixel our hand-built ray assigns, (312, 0): **0.6**, also
    0.18 at the vertically flipped row.

**Reading.**  The scene, emitter and rendered images are consistent; the
**hand-built perspective ray does not land on the pixel that sees that
direction**.  The training-ray construction used in §4.21 and in the
b_before/b_after split (a look-at basis with y = (row+0.5-256)/fx) therefore
sampled the wrong pixels, which invalidates those two analyses (they measured
whatever those mismatched rays see).  The held-out analyses (§4.16-§4.20) used
the spherical sensor's own `sample_ray`, so they are unaffected.

**Next action (code, not representation).**  Rebuild the training rays with
`sensor.sample_ray` at the exact pixel centres (as in the held-out checks and
the Teapot pipeline), then redo the scalar-e audit and the b_before/b_after
split.  Only after that should the single P-arm refit be repeated on the
corrected training rays; C, the NeRF arm and new training stay paused.
Teapot's official endpoints are unchanged: 27.3344 relight / 27.7021 novel
(and the diagnostic D: 28.6400 / 27.8138).

### 4.24 Fixing the training pixel-ray pairing: P refit

**Provenance.**  The hand-built perspective rays (a look-at basis with
y=(row+0.5-256)/fx) were used by the light **fit** (`lightval_fit_arm.py`), the
scalar audit and the b_before/b_after split.  The held-out evaluations used
the spherical sensor's `sample_ray` and are unaffected as *measurements*, but
the old A/B/P fitted lights were fitted on mispaired observations, so the old
lamp-region ratios describe those fits, not the representation.  The unit-
emission coverage numbers (W maps) are geometry-only and stand.

**Ray-fix verification.**  From the actual perspective sensor, `sample_ray` at
the stride-8 pixel centres, ray-cast into the scene, compared with the
rendered bright mask (luminance > 5): frame 9 gives 648 lamp rays vs 649 bright
sampled pixels, intersection 648, **IoU 0.998**, both medians 22.67.  Frames
2/25/70 have no bright pixels at the sampled grid (lamp not visible there).

**P refit with the corrected rays.**  Same 87-Gaussian paving, same solver and
training budget; fitted emission max 35.6 (was 78.7), mean 0.67.

| position | arm | lamp-region ratio | outside ratio | glossy mirror | core W mean / p10 |
|---|---|---:|---:|---:|---:|
| centre | B (old rays) | 0.140 | 2.081 | 0.0 | 0.364 / 0.116 |
| centre | **P corrected** | **0.954** | **0.680** | 0.0 | 0.799 / 0.687 |
| -0.5 m | B (old rays) | 0.145 | 2.692 | 0.0 | 0.367 / 0.123 |
| -0.5 m | **P corrected** | **0.942** | **0.690** | 0.0 | 0.770 / 0.557 |
| +0.5 m | B (old rays) | 0.146 | 1.690 | 0.069 | 0.362 / 0.120 |
| +0.5 m | **P corrected** | **0.990** | **0.650** | **0.091** | 0.812 / 0.702 |

**Reading.**  Correcting only the image-ray pairing lifts the held-out
lamp-region ratio from about 0.2 to **0.94-0.99** and removes the outside
over-prediction (2.0-2.7 -> 0.65-0.69; the outside is now slightly
under-predicted).  The earlier attribution of the lamp deficit to coverage or
to the radiance solve was largely a **mispairing artefact**; the paving
coverage was already adequate (core W 0.77-0.81).  The glossy mirror proxy
remains near zero except a small improvement at +0.5 m, the one quantity not
explained by the ray fix.

**Next.**  Refit B with the corrected rays for a fair placement comparison,
then decide whether C (locate the lamp from images) is worth running.  C, the
NeRF arm and new training remain paused.  Teapot's official endpoints are
unchanged (27.3344 relight / 27.7021 novel; diagnostic D 28.6400 / 27.8138).

### 4.25 Corrected B vs corrected P, and the glossy sphere

**Fair pairing.**  B was refitted with the same corrected sensor rays, pixels,
exposure, solver and seed as the corrected P.  Four-cell lamp-region ratio
(old B -> new B, old P -> new P):

| position | old B | **new B** | old P | **new P** | new B outside | new P outside |
|---|---:|---:|---:|---:|---:|---:|
| centre | 0.140 | **0.690** | 0.203 | **0.954** | 0.647 | 0.680 |
| -0.5 m | 0.145 | **0.706** | 0.198 | **0.942** | 0.628 | 0.690 |
| +0.5 m | 0.146 | **0.700** | 0.213 | **0.990** | 0.637 | 0.650 |

The ray fix lifts both arms; given the corrected observations, **paving (P)
adds a further +0.25 to +0.29 in the lamp-region ratio** over placing the shell
rows on the same face (B): 0.69-0.71 -> 0.94-0.99.  Outside the lamp both are
low (0.63-0.69).  The boundary ring, however, is over-predicted far more by P
(4.2-6.7x) than by B (3.1-4.1x), and the rest background is similar (0.56-0.61
both).

**Glossy sphere** (known roughness 0.3, base colour 0.5, fixed view; the sphere
response is integrated from the incident maps):

| position | GT highlight mean | B whole-sphere ratio | P whole-sphere ratio | B whole MAE | P whole MAE |
|---|---:|---:|---:|---:|---:|
| centre | 0.166 | 0.318 | 0.394 | 0.1135 | 0.1008 |
| -0.5 m | 0.225 | 0.428 | 0.541 | 0.1289 | 0.1034 |
| +0.5 m | 0.135 | 0.284 | 0.335 | 0.0967 | 0.0897 |

Both spheres reflect only 28-54% of the GT energy; P is consistently better
(10-20% lower MAE, higher reflected energy) but still far from 1.  The earlier
single-direction mirror ratios (0 / 0 / 0.09) were a poor characterisation;
the sphere-integral values are the meaningful ones.

**Reading.**  With correct training rays and a true lamp face, the **total**
lamp-region energy is recovered (P 0.94-0.99), yet the glossy sphere still
under-reflects by 2-3x and the boundary ring is over-bright.  The remaining
error is therefore in the **angular distribution and boundary** of the light,
not in the total energy.  Paving helps the lamp region but worsens the
boundary; both representation choices fail the full glossy test.  Per the
pre-registered branch ("both glossy spheres clearly fail"), the next step is
the same-room NeRF reference rather than C; C and new training stay paused.
The Teapot endpoints are unchanged (27.3344 / 27.7021; diagnostic D 28.6400 /
27.8138).

### 4.26 NeRF light and the direction decomposition of the sphere error

**NeRF light (training done, query blocked).**  A `sdf-nerfacto` NeRF was
trained on the same 180 linear HDR room images, same cameras and exposure,
2000 pretrain steps (checkpoint `step-000001999`, about 3 min wall clock,
outputs/lightval/lightval_room).  The pipeline loads it as a
VonMisesFisherEmitter.  The first query at the held-out positions returned
unphysical values (outside/rest ratios ~1e36, lamp ~0.013), so the emitter
query convention or its scene-space handling is not yet validated; the NeRF
arm is **not yet usable** as a comparison.  The next step is to render a
training view through the pipeline, confirm the emitter reproduces the visible
lamp, and only then extract the environment query.

**Direction decomposition of the glossy-sphere error (part 2, complete).**
Starting from P's incident map, each direction region is replaced by GT in
turn (lamp face, 1-2 px outside ring, rest), and the same BRDF/directions/
weights are re-integrated.  Additivity holds to 1e-10.

| position | full sphere MAE (GT-P) | lamp part MAE | ring part MAE | **rest part MAE** |
|---|---:|---:|---:|---:|
| centre | 0.0983 | 0.0029 | 0.0051 | **0.1004** |
| -0.5 m | 0.1009 | 0.0074 | 0.0105 | **0.1040** |
| +0.5 m | 0.0876 | 0.0003 | 0.0017 | **0.0890** |

The **ordinary background carries essentially the whole glossy-sphere
error**: replacing the rest region with GT reproduces the full GT sphere
difference, while the lamp and ring substitutions each change the sphere by
only a few percent.  P's rest/background prediction is 0.56-0.61 of GT, and
that is what makes the glossy sphere reflect only 28-54% of the GT energy.

**Decision.**  Per the pre-registered branch ("the rest/background replacement
recovers most"), the next work is the shell's **non-lamp environment radiance**
(the rest background under-predicted by ~40%), not the 87 lamp Gaussians'
angular distribution.  The NeRF query must first be validated before it can be
used to confirm whether this background deficit is GS-specific.  C and new
training remain paused; Teapot endpoints unchanged.

### 4.27 Which walls does the shell get wrong, and where?

(Terminology correction to §4.26: the 0.10 values were the *change* MAE when a
region is replaced, not the residual.  The measured residual sphere MAE after
replacing the ordinary background with GT is **0.0021 / 0.0031 / 0.0014**
(centre / -0.5 m / +0.5 m), versus the full 0.0983 / 0.1009 / 0.0876: the
background explains **96.9-98.4%** of the glossy-sphere error.)

**Per-patch table** (P light, truth geometry for diagnosis; patches = wall
quadrants, floor/ceiling quadrants, two blocks; ratios are predicted/observed):

| patch | meaning | train views | train ratio | held-out ratios (0 / -0.5 / +0.5 m) |
|---|---|---:|---:|---|
| 0-3 | lamp wall (x=-2) | 42/36/42/36 | **3.8-5.3** | 2.0-3.3 |
| 16 | floor quadrant | 35 | **0.99** | **0.12 / 0.12 / 0.13** |
| 18 | floor quadrant | 29 | **1.00** | **0.12 / 0.12 / 0.14** |
| 17, 19 | floor quadrants | 22 / 15 | 0.99 / 1.01 | 0.80-0.89 |
| 4-15 (non-lamp walls) | x+/y+/y- walls | 29-44 | 0.99-1.04 | 0.83-1.06 |
| 25 | block 2 | 34 | 0.93 | 0.94 / **0.56** / 1.27 |
| 20-23 | ceiling quadrants | **2 (16 rays)** | 0.98-1.06 | ~0 (unseen) |

Proxy sphere contributions (direction-weighted signed error before BRDF):
floor 16/18 carry 54% and ceiling 20/22 another 51% under this proxy.
**Correction (§4.28):** with the BRDF and cosine weights the floor
contribution is zero (the floor lies below the visible hemisphere for this
sphere view) and the ceiling patches 20/22 carry 90-95% of the sphere error.
The floor attribution of this proxy is withdrawn.

**Answer.**  Both failure modes exist, and they are localised:
- the **floor quadrants 16/18 are accurate at the training cameras (0.99) but
  fall to 0.12-0.14 at the object positions** - the fixed-radius shell's
  spatial/parallax failure with good training coverage;
- the **lamp wall is over-bright already in training** (3.8-5.3x) - the shell
  spreading lamp energy onto that wall;
- the **ceiling is largely unobserved** (2 training views), listed separately;
- most other walls are mildly dark at held-out positions (0.83-1.0).

**Decision.**  The observed-and-accurate floor patches are the case the
pre-registered rule asks for: test the shell's spatial representation by
moving the largest well-observed background patches (floor 16/18) from the
shell to their true wall depths, keeping P, the lamp face, the number of
background Gaussians and the solver, then evaluate at the same held-out
positions (and one pre-locked new position).  The ceiling remains a coverage
limitation; the lamp-wall over-brightness is tracked separately.  The NeRF
query must be validated before it can say whether the background deficit is
GS-specific.  C and new training remain paused.

### 4.28 Floor 16/18 true-depth test: cancelled by the value check

**Value test (no fitting).**  Replacing only the directions of the floor
patches 16/18 with GT, keeping the rest of P, leaves the glossy-sphere image
**exactly unchanged**: residual MAE 0.0983 / 0.1009 / 0.0876, identical before
and after, for all three positions (about 5,100 directions replaced).  The
floor lies below the visible hemisphere of this sphere/BRDF (n.v>0.05 with a
near-vertical view), so it contributes nothing to the sphere integral.

**Coverage.**  At a 0.5 x 1.0 m cell grid the floor patches have 36 training
cells and 53 held-out cells, with 28 shared (52.8% of the held-out cells);
the floor is partially shared, but this does not matter for the sphere metric.

**BRDF-weighted patch contributions** (proper f*cos*domega weights):

| position | total signed | ceiling 20 | ceiling 22 | other patches |
|---|---:|---:|---:|---|
| centre | -40.73 | **63.1%** | **30.0%** | <=2.3% each |
| -0.5 m | -41.05 | **74.9%** | **20.3%** | <=2.6% each |
| +0.5 m | -36.50 | **49.5%** | **41.3%** | <=2.3% each |

The glossy-sphere error is **dominated by the ceiling patches 20/22**
(90-95% combined), which have only 2 training views (16 sampled rays) - i.e.
an **observation-coverage limitation**; the floor and the walls contribute
almost nothing to this sphere.

**Decision.**  The floor-depth intervention is cancelled: it cannot improve
the sphere metric (0% of the error) and the floor is not the limiting
background.  Per the pre-registered branch "the main error comes from patches
unseen in training", the observation coverage is the documented limit;
increasing capacity of the same shell is not justified by this metric.  The
next useful move is to add training views that see the ceiling (or to compare
with the NeRF light under the same coverage limit), not to move the floor
Gaussians.  C and new training remain paused; Teapot endpoints unchanged.

### 4.29 Ceiling value, coverage, and a minimal added-view fit

**Value of the ceiling.**  Replacing only the ceiling patches 20/22 with GT
reduces the glossy-sphere MAE from 0.0983/0.1009/0.0876 to
**0.0076/0.0073/0.0082** (a **90.6-92.8%** reduction).  The floor replacement
changes the sphere by exactly **0.0** (max and mean per-pixel difference), so
the floor assignment is truly zero-weight in this view, not a mean-precision
artefact.  A synthetic narrow bright spot placed at the mirror direction of
n=(sqrt3/2,0,1/2), v=(0,0,1) gives a sphere integral of 0.0 - an unresolved
check of the evaluator for below-horizon light (not affecting the ceiling
conclusion, whose directions are above the horizon).

**Coverage.**  At stride 4, the ceiling patches 20/22 receive only **164
sampled pixels in 6 of 180 training views** (max 67 in one view) - the
ceiling is barely photographed.

**Minimal added-view fit.**  Six up-looking training views were rendered
(cameras at the same radius, aimed above the room centre) and a fit (Q) was
run with the P geometry, solver and total ray budget: the 180 original views
minus every 30th ray (713k) plus the 6 extra views (24.5k), total **737,196**
vs P's 737,280.

| position | arm | lamp-in | ring | rest | ceiling | sphere MAE | sphere ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| centre | P | 0.954 | 6.31 | 0.596 | 0.000 | 0.0983 | 0.394 |
| centre | Q | 0.954 | 6.31 | **0.745** | 0.000 | 0.0983 | 0.394 |
| -0.5 m | P | 0.942 | 6.73 | 0.556 | 0.000 | 0.1009 | 0.541 |
| -0.5 m | Q | 0.942 | 6.73 | **0.696** | 0.000 | 0.1009 | 0.541 |
| +0.5 m | P | 0.990 | 4.22 | 0.610 | 0.002 | 0.0876 | 0.335 |
| +0.5 m | Q | 0.990 | 4.22 | **0.747** | 0.002 | 0.0876 | 0.335 |
| new (locked) | P | 0.960 | 3.26 | 0.615 | 0.002 | 0.0883 | 0.346 |
| new (locked) | Q | 0.960 | 3.26 | **0.755** | 0.002 | 0.0884 | 0.346 |

The extra views raise the *rest background* by 0.12-0.15 but **leave the
ceiling prediction at ~0 and the sphere error unchanged** at all positions,
including the pre-locked new one.

**Reading.**  The value test says the ceiling is worth 90-93% of the sphere
error, and the coverage scan says it is barely photographed, but six added
views do not move the ceiling prediction or the sphere.  The minimal
intervention therefore does **not** confirm the coverage explanation as
implemented: either the added views do not see the ceiling's bright parts, or
the shell's ceiling directions are not being fitted even when observed.
Reconciling this (and the below-horizon spot check) is the prerequisite before
attributing the remaining error to observation coverage or to the shell
representation.  The floor move stays cancelled; C, the NeRF arm and new
training remain paused; Teapot endpoints are unchanged.

**Correction (§4.32).**  The "164 pixels in 6 of 180 training views" above
refers to the 180 orbit views (stride 4), not to the six added views.  The six
added views contributed **zero** ceiling rays: their cameras were aimed
downward by the `look_at` sign error (§4.32), so the coverage intervention was
never actually applied.  The Q fit is still internally consistent (its rays
come from the same scene as its images), but it must be read as "six extra
downward views", not "six ceiling views".

### 4.30 Independent validation of the glossy-sphere evaluator: it fails

**Standalone check.**  A single sphere (principled, base 0.5, roughness 0.3)
was rendered in Mitsuba under two environment maps written in the same
world-direction convention as the analytic evaluator: uniform (0.5) and a
6-degree bright spot (20) at the mirror direction of n=(sqrt3/2,0,1/2) for
v=(0,0,1), i.e. (sqrt3/2,0,-1/2).

| map | Mitsuba render at the checked pixel | analytic evaluator | BSDF at the exact mirror |
|---|---:|---:|---:|
| uniform | 0.296 | 0.171 | - |
| spot | 0.291 / 0.341 / 0.367 (RGB) | 0.171 (identical) | **0.0** |

The Mitsuba render changes with the spot (the physical reflection path
exists), while the analytic evaluator is unchanged and its BSDF returns
**exactly zero at a mirror direction with n.omega = 0.5**.  The evaluator's
integration/BSDF setup is therefore broken for off-axis (particularly
below-horizon) directions, and the uniform case also disagrees (0.17 vs
0.30).

**Consequence.**  All glossy-sphere attributions of §4.25-§4.29 (the ceiling
90-93% share, the floor 0% share, the sphere MAE and residual values) are
**suspended** because they use this evaluator.  The incident-map quantities
(lamp-region / outside / ring ratios, the face-on environment queries, the
ceiling/floor *direction* replacement tests on the incident map itself) do
not use the sphere integrator and stand.  Fixing the evaluator (why
principled.eval returns zero at valid wi, and the uniform-case factor) is the
prerequisite before any further sphere-based prioritisation; after the fix
the archived incident maps allow recomputing P/Q, floor and ceiling
decompositions without refitting.

**Not yet done.**  The second check (mapping the six extra views' rays to the
ceiling patches and comparing P/Q predictions on the same physical cells) is
deferred until the evaluator question is settled, since it was to be
interpreted through the same sphere metric.  Teapot endpoints are unchanged;
C, the NeRF arm and new training remain paused.

### 4.31 Native Mitsuba sphere as the primary evaluator, and the analytic fixes

**Evaluator.**  The glossy-sphere experiment is now rendered natively in
Mitsuba: a standalone sphere (principled, base 0.5, roughness 0.3, radius
0.5) at the origin, perspective camera at (0,0,3), fov 45, 256x256, box
filter, `path` integrator with max_depth 2, 256 spp, no denoising.  The
archived incident maps (GT, P, Q, P with floor 16/18 replaced by GT, P with
ceiling 20/22 replaced by GT) are written as EXRs and used as `envmap`
emitters.  Two independent seeds per map give the render fluctuation.  The
sphere mask is the projected disk (8,577 pixels, radius fx*0.5/sqrt(3^2-0.5^2));
the highlight region is the top 20% of GT luminance inside the mask.

**Map orientation is calibrated, not assumed.**  A 6-degree bright spot was
placed at the intended world mirror direction (sqrt3/2,0,-1/2) and the
render's brightest pixel unprojected to the sphere gave the observed mirror
direction.  The raw map lands within 2.2-2.8 degrees of the intended
direction (inside the 6-degree cone), while the same map rolled by half the
width lands 176-177 degrees away.  Mitsuba therefore reads the archived
convention directly; all five maps below were written without a roll.

**Uniform/diffuse normalisation.**  A diffuse sphere (albedo 0.5) under a
uniform 0.5 map renders 0.2479 inside the disk at 1024 spp (theory 0.25).
Single-pixel RGB means at 512 spp were 0.2499 and 0.2666 in two runs; the
per-channel spread is spectral Monte-Carlo noise, not a scale error.

**Results at the centre position** (map -> native sphere; two-seed mean
absolute difference in parentheses):

| map | whole MAE | whole ratio | GT-highlight MAE | highlight ratio | seed noise |
|---|---:|---:|---:|---:|---:|
| P | 0.1249 | 0.697 | 0.1522 | 0.862 | 0.033 |
| Q (extra ceiling views) | 0.1143 | 0.729 | 0.1278 | 0.899 | 0.033 |
| P + floor 16/18 -> GT | 0.1113 | 0.739 | 0.1305 | 0.900 | 0.034 |
| P + ceiling 20/22 -> GT | **0.0522** | **0.947** | **0.1115** | **0.974** | 0.042 |
| GT seed-to-seed difference | - | - | - | - | 0.046 |

GT sphere mean luminance 0.3894; GT highlight mean 0.8928.

**Extended to the other positions** (same protocol):

| position | map | whole MAE | whole ratio | hi MAE | hi ratio |
|---|---|---:|---:|---:|---:|
| posL | P | 0.1461 | 0.772 | 0.1919 | 0.921 |
| posL | Q | 0.1376 | 0.783 | 0.1754 | 0.925 |
| posL | floor->GT | 0.1314 | 0.798 | 0.1776 | 0.931 |
| posL | ceiling->GT | **0.0721** | **0.951** | **0.1650** | **0.978** |
| posR | P | 0.1069 | 0.661 | 0.1345 | 0.818 |
| posR | Q | 0.0978 | 0.690 | 0.1132 | 0.851 |
| posR | floor->GT | 0.0952 | 0.700 | 0.1087 | 0.859 |
| posR | ceiling->GT | **0.0405** | **0.935** | **0.0804** | **0.951** |
| posN | P | 0.1095 | 0.664 | 0.1345 | 0.828 |
| posN | Q | 0.1007 | 0.694 | 0.1150 | 0.859 |
| posN | floor->GT | 0.0985 | 0.704 | 0.1138 | 0.868 |
| posN | ceiling->GT | **0.0391** | **0.941** | **0.0777** | **0.958** |

Seed noise: GT 0.035-0.067 (posL the largest); P/Q 0.024-0.051.

**Gains over P.**  Whole-sphere MAE gain / highlight MAE gain:

| position | Q | floor -> GT | ceiling -> GT |
|---|---:|---:|---:|
| pos0 | 0.0106 / 0.0244 | 0.0136 / 0.0217 | 0.0727 / 0.0407 |
| posL | 0.0085 / 0.0165 | 0.0148 / 0.0143 | 0.0740 / 0.0269 |
| posR | 0.0090 / 0.0212 | 0.0116 / 0.0257 | 0.0664 / 0.0541 |
| posN | 0.0088 / 0.0195 | 0.0110 / 0.0207 | 0.0703 / 0.0568 |

**What this answers.**

1. *Does Q's added ceiling observation help the sphere?*  Yes, consistently
   at all four positions: whole MAE improves by 0.0085-0.0106 and highlight
   MAE by 0.0165-0.0244.  It recovers 12-15% of the whole error that the exact
   ceiling replacement removes, and 34-61% of the highlight part.
2. *Does the floor contribute?*  Yes, but little: 0.0110-0.0148 whole and
   0.0143-0.0257 highlight, about the same as all six extra views combined.
3. *Does the ceiling still dominate?*  Yes, decisively.  Replacing only
   patches 20/22 with GT removes 58-66% of the whole-sphere error and raises
   the whole ratio from 0.66-0.77 to 0.935-0.951.  After that replacement the
   whole-sphere residual (0.039-0.072) is at or near the GT seed-to-seed
   fluctuation (0.035-0.067); the highlight residual (0.078-0.165) remains
   1.8-2.7x the seed noise.

**Caveat.**  The Q and floor gains (about 0.01) are smaller than the
seed-to-seed fluctuation of a single map (0.024-0.067), though the sign is
the same at all four positions and each comparison uses the same seeds for
all maps.  The ceiling effect is 2x the noise and is unambiguous.

**Analytic evaluator fixes (the two requested checks).**

* *Real intersection and local frames.*  Taking `si` from an actual
  `shape.ray_intersect` and converting through `si.to_local`, the camera
  direction and the mirror direction both have local z = +0.5000
  (0.50001 and 0.49999).  The earlier exact-zero `bsdf.eval` is reproduced
  when `si.wi` points below the surface (the sign of the incident direction
  was inverted in the synthetic `si`); with a native render no such hand-built
  `si` is needed.
* *Uniform normalisation.*  The analytic quadrature used
  `sin(theta)*4*pi/(W*H)` per cell; uniform-in-theta sampling requires
  `sin(theta)*2*pi^2/(W*H)`, i.e. a factor pi/2 larger.  With the correct
  weight the analytic diffuse integral is 0.250006 (was 0.159159 = 0.25*2/pi)
  under a uniform 0.5 map, matching the native 0.2479 and the theory 0.25.
  The old 0.171-vs-0.296 uniform mismatch was dominated by this weight error.

**Decision.**  The native Mitsuba sphere replaces the analytic evaluator for
all sphere-based quantities; the earlier glossy-sphere attributions of
§4.25-§4.29 remain withdrawn and are not revived, but the ceiling conclusion
is now independently confirmed by the native renderer.  The deferred
extra-view ceiling-ray reconciliation is unblocked (the ceiling does matter),
but no new fit or Teapot training is started.  Teapot endpoints are
unchanged; C, the NeRF arm and new training remain paused.

### 4.32 What the six extra frames observed, and where Q's gain comes from

The ceiling endpoint ratios are restated first: replacing only patches 20/22
with GT lowers the whole-sphere MAE by **58.2%, 50.7%, 62.1%, 64.3%** at
pos0/posL/posR/posN (50.7-64.3% overall).  Q's whole-MAE gain is
0.0085-0.0106, i.e. **11.5-14.6%** of the ceiling replacement gain; the
ratio alone, as noted, does not locate Q's benefit.

**Table 1 - camera aim and actual ceiling coverage.**  The six added views
were generated with the validated `sensor.sample_ray` of the same scenes that
rendered `images_extra/`.  For every one of the six views the sampled rays
span elevations **-82.9 to -25.8 degrees**: all rays point downward.  The hit
patch histograms are floor (16/18) and lower walls (0/2/4/6/8/10/12/14), plus
the blocks (24/25); **ceiling rays = 0 of 24,576**:

| view | pose (x,y,z) | elevation range | ceiling rays | image mean / max lum |
|---|---|---|---:|---:|
| 0 | (0.62, 0.00, 1.2) | -82.9..-25.8 | 0 | 0.239 / 0.82 |
| 1 | (0.31, 0.54, 1.2) | -82.9..-25.8 | 0 | 0.319 / 0.76 |
| 2 | (-0.31, 0.54, 1.2) | -82.9..-25.8 | 0 | 0.421 / 1.28 |
| 3 | (-0.62, 0.00, 1.2) | -82.9..-25.8 | 0 | 0.613 / 2.18 |
| 4 | (-0.31, -0.54, 1.2) | -82.9..-25.8 | 0 | 0.158 / 1.01 |
| 5 | (0.31, -0.54, 1.2) | -82.9..-25.8 | 0 | 0.185 / 0.48 |

The root cause is in `lightval_scene.look_at`: its matrix third column is
`-f` (f = normalised target - origin), while Mitsuba's perspective sensor
looks along local +z.  Every rendered view therefore looks **away** from its
nominal target.  For the six extra views this means looking 55 degrees down;
for the 180 orbit views it means looking outward at the walls/floor.  The
images and the fit rays are mutually consistent because both come from the
same scene, so P/Q themselves are unaffected.  **The "zero observation"
statement applies to the added six frames only:** the original 180 frames
have sparse coverage.  Recomputed in §4.33 with the fitter's exact ray set
(stride 8, all 737,280 rays P uses), the ceiling 20/22 receives only **32
rays in 5 cells** (2 cells in 20, 3 in 22), and the §4.29 stride-4 scan is
reproduced exactly (164 sampled pixels, 6 of 180 views, max 67).  The six
added frames have zero ceiling rays.

Consistently, from the held-out positions the ceiling is covered by 56-57
0.5 m cells (both x quadrants, y<=1.4) and none of them has a single added
ray.  P and Q predict the same near-zero values there:

| position | ceiling dirs | cells | GT mean | P mean | Q mean | P/GT | Q/GT | Q/P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pos0 | 4,440 | 56 | 0.3817 | 9.92e-5 | 1.02e-4 | 0.00026 | 0.00027 | 1.031 |
| posL | 4,319 | 57 | 0.4100 | 1.82e-4 | 1.82e-4 | 0.00044 | 0.00044 | 1.000 |
| posR | 4,319 | 57 | 0.3497 | 6.33e-4 | 6.40e-4 | 0.00181 | 0.00183 | 1.012 |
| posN | 4,432 | 56 | 0.3556 | 8.37e-4 | 8.45e-4 | 0.00235 | 0.00238 | 1.009 |

This is outcome 1 of the pre-registered three: **the added views did not
cover the key cells at all**.  The other two outcomes ("covered but not
fitted at the training position", "fitted but does not transfer") cannot be
evaluated, because the observation never exists.

**Table 2 - where Q's sphere gain comes from.**  At pos0 and posN two hybrid
maps were built from P: `Hceil` replaces only patches 20/22 with Q, `Hrest`
replaces every other direction with Q.  Map-space first: the ceiling
directions of Q and P differ by |Q-P| = 3.2e-6 (pos0) / 9.2e-6 (posN) in
mean luminance (Q/P = 1.031 / 1.009), while the rest differs by 0.053 / 0.046
(Q/P = 1.093 / 1.101).  Native-sphere whole / highlight MAE, fixed GT
highlight, per seed:

| position | seed | P | Q | Hceil | Hrest |
|---|---|---:|---:|---:|---:|
| pos0 | 0 | 0.12304 | 0.11471 | 0.12384 | 0.11473 |
| pos0 | 1 | 0.12326 | 0.11438 | 0.12419 | 0.11486 |
| posN | 0 | 0.10892 | 0.10007 | 0.10954 | 0.10136 |
| posN | 1 | 0.10954 | 0.10022 | 0.10931 | 0.10083 |

| position | seed | dHceil vs P | dHrest vs P | dQ vs P |
|---|---|---:|---:|---:|
| pos0 whole | 0 | +0.00080 | **-0.00831** | -0.00833 |
| pos0 whole | 1 | +0.00093 | **-0.00840** | -0.00888 |
| posN whole | 0 | +0.00062 | **-0.00756** | -0.00885 |
| posN whole | 1 | -0.00023 | **-0.00872** | -0.00932 |
| pos0 highlight | 0 | +0.00154 | **-0.01581** | -0.01622 |
| pos0 highlight | 1 | +0.00504 | **-0.01602** | -0.01795 |
| posN highlight | 0 | +0.00339 | **-0.01505** | -0.01968 |
| posN highlight | 1 | -0.00131 | **-0.01901** | -0.02202 |

The ceiling swap leaves the sphere unchanged (or slightly worse); the
rest-direction swap reproduces **85-100% of the whole-sphere improvement**
and **76-98% of the highlight improvement** (from the ratios above).  This is
enough to decide the next step; splitting the rest further into floor or a
particular wall would need finer hybrid maps and is not necessary now.  The
two seeds agree on the sign of every `Hrest` difference; the only mixed sign
is `Hceil` at posN seed 1, whose magnitude (-0.00023) is far below the render
fluctuation.

**Reading.**

1. The six added frames are downward-looking, contribute no ceiling
   observation, and leave the ceiling prediction unchanged (Q/P within
   0.1-3.1%, absolute difference <= 1e-5).  The ceiling was never tested:
   the intervention did not reach the target cells.
2. Q's whole-sphere and highlight gains (about 0.008-0.009 and 0.016-0.022)
   come from the non-ceiling directions - the floor and lower walls the six
   frames actually photographed.  This is consistent with P/Q's earlier
   incident-map numbers (rest ratio 0.60-0.61 -> 0.70-0.75, ceiling ~0).
3. Consequently the "fixed-radius shell cannot reproduce the object-position
   ceiling light" hypothesis remains untested, not refuted: the prerequisite
   observation is missing.  The ceiling's 50.7-64.3% GT-swap value is a
   statement about the current fit's coverage gap, not yet about the shell
   geometry.

**Budget decision (the pre-registered branch is triggered).**  Q's benefit
comes mainly from other directions and the six frames did not photograph the
target cells, so the next step is **framing only**: correct the camera
transform in `look_at` (third column `+f`, or build the transform with
Mitsuba's own `look_at`), re-render the six views aimed upward, and verify
from the actual `sample_ray` rays that ceiling 20/22 are covered (ray count
and cell coverage), without refitting.  Only after that verification is a
refit with the same budget justified; that refit would be the first test of
whether the shell can represent the ceiling from the held-out positions.
Teapot endpoints are unchanged; C, the NeRF arm and new training remain
paused.

### 4.33 Corrected framing for the six supplementary views: acceptance passed

**Clean control.**  `lightval_scene.look_at` was left untouched, because the
180 training images and the previous downward six were rendered with it;
changing it would silently re-pair old images with new poses.  The six new
views use Mitsuba's own `ScalarTransform4f.look_at`, keep the original
optical centres, FOV (55), resolution (512), exposure (spp 64) and pixel grid,
and are written to a new directory `images_extra_up/`.  The frozen inputs
were hashed (180 `images/`, 6 `images_extra/`, `cameras.json`,
`extra_views.json`, `gs_light_P.pt`, `gs_light_Q.pt`, `lightval_scene.py`,
`lightval_fit_ceiling.py`): combined SHA-256
`16f04948ed8a062cde7058a774ac264430630201145aa645788693d1c1e0bfbc`.

The old downward six reproduce exactly from the untouched scene: elevations
-82.891..-25.765, identical patch histograms, 0 ceiling rays and the stored
image means/maxima (0.2392/0.82, 0.3192/0.76, 0.4207/1.28, 0.6131/2.18,
0.1576/1.01, 0.1854/0.48).

**Original 180 frames, recomputed with the fitter's exact rays.**  At
stride 8 (all 737,280 rays P uses), the ceiling 20/22 receives **32 rays in
5 cells** (patch 20: 2 cells, patch 22: 3 cells; the largest single cell has
15 rays).  The stride-4 scan reproduces the §4.29 count exactly: 164 sampled
pixels in 6 of 180 views, max 67 in one view.  Thus the original coverage is
sparse, the added coverage was zero before this round.

**Pre-render direction validation.**  For each new view the actual sensor was
queried at the centre, four corners and the fitter's 64x64 pixel grid, with
first-hit intersection:

| view | centre angle to target | centre first hit | fit-grid ceiling rays | patch 20 | patch 22 | cells |
|---|---|---:|---:|---:|---:|---:|
| up0 | 0.0000 deg | (-0.482, 0.000, 2.8) | 3,839 | 2,687 | 1,152 | 27 |
| up1 | 0.0078 deg | (-0.241, -0.418, 2.8) | 3,885 | 2,418 | 1,467 | 31 |
| up2 | 0.0078 deg | (0.241, -0.418, 2.8) | 3,886 | 1,419 | 2,467 | 34 |
| up3 | 0.0000 deg | (0.482, 0.000, 2.8) | 3,836 | 1,152 | 2,684 | 27 |
| up4 | 0.0078 deg | (0.241, 0.418, 2.8) | 3,441 | 1,344 | 2,097 | 27 |
| up5 | 0.0078 deg | (-0.241, 0.418, 2.8) | 3,452 | 2,145 | 1,307 | 26 |

Every centre ray passes through the nominal target and first hits the
ceiling; 84-95% of each frame's fit-grid rays hit 20/22, in 26-34 distinct
0.5 m cells.  Both quadrants are present in every frame (with opposite
balances, as expected from cameras on opposite sides).  Positive elevation
alone was not used as the criterion.

**Post-render pixel validation.**  The rendered linear EXRs were re-read at
the fitter's exact pixels (ray ID = row*64 + column within the frame):

| view | ceiling rays | patch 20 | patch 22 | cells | ceiling RGB mean | ceiling lum mean |
|---|---:|---:|---:|---:|---|---:|
| up0 | 3,839 | 2,687 | 1,152 | 27 | 0.510 / 0.469 / 0.407 | 0.473 |
| up1 | 3,885 | 2,418 | 1,467 | 31 | 0.471 / 0.433 / 0.375 | 0.437 |
| up2 | 3,886 | 1,419 | 2,467 | 34 | 0.408 / 0.375 / 0.326 | 0.378 |
| up3 | 3,836 | 1,152 | 2,684 | 27 | 0.386 / 0.355 / 0.308 | 0.358 |
| up4 | 3,441 | 1,344 | 2,097 | 27 | 0.431 / 0.397 / 0.345 | 0.400 |
| up5 | 3,452 | 2,145 | 1,307 | 26 | 0.500 / 0.460 / 0.400 | 0.464 |

The per-pixel RGB minima are 0.067-0.155 (no zero/NaN pixels), maxima
0.81-1.12; the ceiling luminance is 0.36-0.47, the same order as the GT
incident-map ceiling means at the held-out positions (0.35-0.41).  Overlay
PNGs (`images_extra_up/overlay_{k}.png`) mark the first-hit ceiling pixels
(patch 20 green, patch 22 red); the linear EXRs are untouched.  Per-pixel
samples and full cell tables are in `up_views_33.json`.

**Coverage intersection with the held-out positions.**

| set | cells | patch 20 | patch 22 |
|---|---:|---:|---:|
| six new views (union) | 64 | 30 | 34 |
| pos0 held-out (shared) | 56 | 28 | 28 |
| posL held-out (shared) | 56 / 57 | 28 | 28 |
| posR held-out (shared) | 56 / 57 | 28 | 28 |
| posN held-out (shared) | 56 | 28 | 28 |

Every held-out position shares 98.2-100% of its ceiling cells with the new
coverage, 28 cells in each quadrant.  Both quadrants therefore have
distributed common coverage, which is the condition for testing
cross-position transfer.

**Acceptance.**  Centre aim max 0.0078 deg (<0.01); every frame has ceiling
rays; 30 cells in patch 20 and 34 in patch 22; every held-out position has
shared cells in both quadrants.  **PASS**.  No fit was run in this round.

**Consequence.**  The Q'(six up-looking frames) vs Q(six downward frames)
pairing is now well-defined: same original ray subset (180 views minus every
30th ray), same optical centres, same total budget, only the added
direction changes; P remains the no-extra baseline.  The evaluation order
stays as specified: first whether the shared ceiling cells are fitted
accurately at the new cameras, then whether the same cells queried from the
object positions remain accurate, and finally what the change is worth on
the native glossy sphere.  Teapot endpoints are unchanged; C, the NeRF arm
and new training remain paused.

### 4.34 One Q' fit: observed ceiling light does transfer to the object positions

**Fit.**  Q' reuses Q's retained original ray subset (180 views, every 30th
ray dropped, 712,620 rays), the same six optical centres, the same total
budget (plus the 24,576 corrected rays = **737,196**), P's paved geometry and
the same solver.  Of the added rays, 22,339 hit ceiling 20/22.  Light build
wall clock: **15.8 s total** (8.7 s ray accumulation, 7.1 s FISTA solve);
Q's wall clock was not recorded.  Emission mean 0.764 (Q 0.738), max 35.697
(unchanged).

**1. At the new cameras.**  Both Q and Q' predict the same 22,339 upward
ceiling rays, compared to the pixels the fitter read:

| arm | luminance ratio | linear MAE | relative MAE |
|---|---:|---:|---:|
| P (no extra views) | 0.000 | 0.4179 | 1.000 |
| Q (downward extras) | 0.000 | 0.4179 | 1.000 |
| **Q' (upward extras)** | **0.981** | **0.0509** | **0.120** |

By patch, equal-cell weighted: patch 20 ratio 0.985 / MAE 0.0480; patch 22
ratio 0.991 / MAE 0.0279.  The new observations therefore entered the fit,
and the per-cell MAE confirms this is not an averaging artefact.

**2. At the object positions.**  Same shared cells on the training and
held-out sides, equal cell weight, patches 20/22 separate:

| position | patch | cells | train Q' ratio / MAE | held-out Q' ratio / MAE | gap |
|---|---|---:|---:|---:|---:|
| pos0 | 20 | 28 | 0.985 / 0.0480 | 0.944 / 0.0479 | -0.040 |
| pos0 | 22 | 28 | 0.991 / 0.0279 | 1.011 / 0.0283 | +0.021 |
| posL | 20 | 28 | 0.985 / 0.0480 | **0.849** / 0.0736 | **-0.135** |
| posL | 22 | 28 | 0.991 / 0.0279 | 0.970 / 0.0278 | -0.020 |
| posR | 20 | 28 | 0.985 / 0.0480 | 0.971 / 0.0487 | -0.014 |
| posR | 22 | 28 | 0.991 / 0.0279 | 0.989 / 0.0394 | -0.001 |
| posN | 20 | 28 | 0.985 / 0.0480 | 0.933 / 0.0552 | -0.051 |
| posN | 22 | 28 | 0.991 / 0.0279 | 0.963 / 0.0388 | -0.028 |

Q and P remain at 0.000-0.014 on the same cells.  The ceiling light learned
at the cameras transfers to the object positions at **0.85-1.01** of GT, with
the worst case posL/patch 20 (0.849).  The deficits are not uniform: the five
worst cells per position are ceiling-corner cells (e.g. 20:0:0, 20:1:0,
22:6:0) at 0.23-0.62 of GT, while most cells are near 1.  For those cells the
same-physical-point check shows strongly origin-dependent values even within
the new cameras (e.g. 20:0:0 at pos0: GT 0.155, six camera queries
0.00-0.16, four probe queries 0.00-0.14), i.e. the shell's support at the
extreme grazing corner is unstable.  This is a small, localized
representation artefact, not the aggregate behaviour.  Incident-map
integrals: ceiling P/Q/Q' = 0.0003/0.0003/1.011 at pos0, 0.0004/0.0004/0.928
at posL, 0.0018/0.0018/1.004 at posR, 0.0024/0.0024/0.986 at posN; lamp and
ring are unchanged (0.94-0.99 and 3.3-6.7 across arms).  The trade-off is the
non-ceiling background: P 0.67-0.75, Q 0.84-0.91, Q' **0.70-0.78** - Q' gives
back the extra downward coverage Q had.

**3. Final lighting, native Mitsuba sphere.**  Whole-sphere MAE per seed,
fixed GT highlight, whole-sphere ratio:

| position | P | Q | Q' | ratio P / Q / Q' |
|---|---:|---:|---:|---:|
| pos0 | 0.1240 / 0.1237 | 0.1146 / 0.1133 | **0.0491 / 0.0506** | 0.699 / 0.729 / **0.975** |
| posL | 0.1460 / 0.1444 | 0.1377 / 0.1359 | **0.0710 / 0.0699** | 0.765 / 0.786 / **0.952** |
| posR | 0.1064 / 0.1070 | 0.0972 / 0.0978 | **0.0384 / 0.0385** | 0.659 / 0.691 / **0.966** |
| posN | 0.1089 / 0.1094 | 0.1005 / 0.1004 | **0.0400 / 0.0398** | 0.663 / 0.693 / **0.964** |

Highlight MAE (seed 0): pos0 0.1486 / 0.1280 / **0.0995**; posL 0.1892 /
0.1737 / **0.1538**; posR 0.1308 / 0.1106 / **0.0770**; posN 0.1338 / 0.1146 /
**0.0821**.  Per-seed paired differences Q'-Q, whole / highlight:

| position | seed 0 | seed 1 |
|---|---:|---:|
| pos0 | -0.0655 / -0.0285 | -0.0627 / -0.0089 |
| posL | -0.0667 / -0.0199 | -0.0660 / -0.0120 |
| posR | -0.0588 / -0.0336 | -0.0593 / -0.0283 |
| posN | -0.0605 / -0.0326 | -0.0606 / -0.0275 |

Q'-P whole-sphere differences are -0.0750 to -0.0680 at every position and
seed (posR: -0.0680 and -0.0685); the 51-64% reduction relative to P stands.
Q-P remains -0.008 to -0.010.  Q' reaches the same sphere error as the
exact ceiling replacement of §4.31 (0.0522 / 0.0721 / 0.0405 / 0.0391), within
0.003 and sometimes slightly better, i.e. Q' reaches a similar level to the
"P with ceiling replaced by GT" control on this metric.  This is a
like-for-like level comparison, not a claim that the ceiling recovers all of
the benefit: Q' also changes non-ceiling directions, and the two sphere sets
come from different render rounds.  The evidence is sufficient for the budget
decision without another render round.

**Decision (pre-registered branch 3).**  The new observations are fitted at
the cameras (ratio 0.98), the same cells remain accurate from the object
positions at the aggregate level (0.85-1.01), and the sphere benefits
strongly (whole MAE down 51-64%; highlight MAE down 19-41%).  This room
therefore first supports **acquisition coverage as the binding constraint**:
given ceiling observations, the fixed-radius shell does transfer the learned
light to the object positions, and a ceiling true-depth intervention is not
justified by this room.  The remaining corner-cell instability is the only
representation-like signal; it is localized and does not dominate the
metric.  This is a synthetic-room conclusion, not a claim of method
superiority, and it says nothing yet about Teapot.  No further fit, no C arm,
no NeRF arm and no Teapot 320-step training were started; Teapot endpoints
remain unchanged.

### 4.35 Teapot: is the incident light used by shading actually coverage-limited?

**Camera side.**  The light-fit rays were rebuilt exactly (all lamp pixels,
1/16 of the other background pixels per 64x64 block; 2,758,373 rays from the
180 training views), and the per-Gaussian synthesis weights were computed
with the query operator used by the formal entries (§4.36: max_depth 2,
direction -si.wi).  Training views form four rotation groups
(0/90/180/270), 45 views each.

| quantity | value |
|---|---|
| rays | 2,758,373 |
| rays with no valid Gaussian support | 3,025 (0.11%), in 44 views |
| index fallback rays | 0 |
| views per Gaussian (w > 1e-3) | min 15, p10 33, median 43, p90 54, max 77 |
| views per Gaussian (w > 1e-2) | min 15, p10 33, median 43, p90 54, max 77 |
| rotation groups per Gaussian | all 4, for all 4,608 Gaussians |
| Gaussians with zero views | 0 |

Coverage is saturated at the light model's angular resolution: every
Gaussian is seen by at least 15 of 180 views and by all four rotation
groups.  Under the depth-8 code default (the diagnostic operator used in the
first pass) the minimum rises to 24 views; the conclusion does not depend on
the depth choice.

**Object side.**  For 16 training frames (4 per rotation group) the real
u320 surface-shading paths were dumped and re-queried with per-Gaussian
weights.  The depth-2 reconstruction is exact: on the frame-5 dump, whose
paths are byte-identical to the depth-8 dump (max abs difference 0 in p, wi
and w), the depth-2 query reproduces the depth-2 Le with mean relative error
**6.2e-6**, while the depth-8 query misses it by a factor 248; the depth-8
query reproduces the depth-8 dump with 2.3e-6-1.1e-5.  A per-pixel comparison
to a fresh 1-spp render is not sample-identical across processes (foreground
means agree to 5e-5 absolute / 1e-4 relative, per-pixel scatter 0.26 mean
absolute), so the per-path Le closure is the validation used.

Contribution of each camera-coverage bucket to the environment radiance of
the object shading under the formal (depth-2) operator (523,139 foreground
paths; 52,290 highlight paths):

| coverage bucket | emission share | foreground share | highlight share |
|---|---:|---:|---:|
| 0-11 views | 0.00% | 0.00% | 0.00% |
| 12-23 views | 2.29% | 0.15% | 0.01% |
| 24-32 views | 7.95% | 3.34% | 1.09% |
| 33-42 views | 22.51% | 19.98% | 13.26% |
| 43-53 views | 21.87% | 19.96% | 12.94% |
| 54+ views | 45.38% | **56.57%** | **72.69%** |

For comparison, the diagnostic depth-8 operator (the first pass) gave
foreground shares 0.94 / 10.45 / 16.69 / 71.91% and highlight shares 0.10 /
4.61 / 10.83 / 84.46% for the 24-32 / 33-42 / 43-53 / 54+ buckets, with no
Gaussian below 24 views.  The qualitative ordering is the same.

Paths with no valid Gaussian support: 73 of 523,139 foreground paths
(0.014%) and 13 of 52,290 highlight paths (0.025%), identical at both
depths.  The per-frame depth-2 foreground totals range 0.810-0.861 of the
depth-8 totals (median 0.822).  The shading mass is *more* concentrated on
the best-observed Gaussians than the emission itself, especially in the
highlights.

**Reading against the decision rules.**

1. No Gaussian that carries light to the object is unobserved or rarely
   observed: the 12-23 and 24-32 buckets together hold 10.24% of emission
   and contribute 3.49% of foreground / 1.10% of highlight radiance.  **At
   the existing 4,608-Gaussian scale, no low-coverage region worth targeted
   capture was found.**
2. Directions with no valid support are negligible on both sides (0.11% of
   camera rays; 0.014%/0.025% of foreground/highlight paths), so there is no
   meaningful "model predicts zero" gap to attribute.
3. Therefore the pre-registered branch "if these directions contribute
   little, end the Teapot coverage hypothesis" applies.  Coverage is not a
   demonstrated cause of the 1.765 dB relight gap, and a targeted
   extra-capture intervention is not justified.  This does not prove that no
   coverage-related effect exists at finer angular resolution or in how
   precisely the cameras constrain the radiance the object sees.  Coverage
   can explain the synthetic-room result (where it was manipulated and
   helped); it is not a demonstrated lever on this Teapot capture.

**Caveats.**  Coverage is measured at the light model's angular resolution
(4,608 Gaussians on a sphere, about 5 degrees); finer angular structure is
not represented by the shell, so this is a statement about the model's
directions, not about every photon direction.  View count measures how many
cameras saw a Gaussian, not how precisely they constrained the radiance the
object sees; the no-support path fraction is a path count, not an upper
bound on missed energy.  The object-side sample is 16 frames; the per-frame
spread is reported and does not change the bucket conclusion.

**Consequence.**  No targeted reweighting or extra capture for the Teapot
light is worth a training run; the coverage line on Teapot is closed.  The
actionable Teapot finding remains the material/base-colour scale of §4.7,
whose mechanism was left pending.  C, the NeRF arm and the 320-step training
remain paused; Teapot endpoints are unchanged.

### 4.36 Query-operator audit: the formal entries use max_depth 2

**Entry lock.**  The effective GS `max_depth` per entry, from the launch
scripts and run logs (not from config defaults):

| entry | max_depth | evidence |
|---|---:|---|
| light-fit solve | 2 | `gs_light_estimate_sampled.py` hardcodes `QueryConfig(max_depth=2)`; `scripts/teapot_light_fit.sh` exports `GS_MAX_DEPTH=2`; `snap_2000.pt` tensors are identical to the s16 estimate |
| u320 object training | 2 | `tools/gs_u320_train.log`: `max_depth=2, candidate_k=297, chunk=8192` (requested `GS_CANDIDATE_K=64`; the index's `k_req=297` raises the effective value, as logged) |
| formal 20-frame novel-256 | 2 | `novel256/render.log`: `max_depth=2, candidate_k=297, chunk=8192` (same requested-64/effective-297 raise); the scored EXRs are in `novel256/` |
| stale first novel render (6 frames) | 8 | `novel256/stale/render_defaultquery.log`: `max_depth=8, chunk=128`; not scored (kept in `stale/`) |
| §4.35 diagnostic path dumps | 8 | our diagnostic pipeline load without `GS_MAX_DEPTH`; code default 8, chunk 128 |
| three-environment relight | n/a | radiance comes from the environment XML, not the GS query |

The `novel256/metric.log` line showing depth 8 belongs to the metric-scoring
process (which builds a pipeline to read GT/masks), not to the EXR-rendering
process; the render log is the authoritative one for the images.  So the fit,
the u320 training and the formal endpoint evaluation all use depth 2; only
the §4.35 diagnostic used depth 8.

**Operator verification on identical paths.**  Frame 5 was rendered once
with each operator.  The two dumps have the same 266,165 paths with
identical `p`, `wi` and `w` (max abs difference 0.0), so the operators can be
compared path by path.  Offline queries reproduce the matching run's Le:

| query | versus depth-2 run Le | versus depth-8 run Le |
|---|---:|---:|
| depth 2 | **6.2e-6** | 248 (miss) |
| depth 8 | 248 (miss) | **2.3e-6-1.1e-5** |

**Impact of using depth 8 instead of 2 on the same paths.**  Path-weighted
environment radiance totals (R/G/B) over the 16 frames:

| set | depth 2 | depth 8 | ratio 2/8 |
|---|---:|---:|---:|
| foreground | 424,013 / 381,700 / 105,436 | 516,311 / 466,971 / 128,914 | 0.821 / 0.817 / 0.818 |
| highlight | 114,648 / 107,570 / 34,011 | 144,675 / 136,084 / 43,197 | 0.792 / 0.790 / 0.787 |

Equivalently: depth 2 is about 18% lower than depth 8 (foreground) and 21%
lower (highlight), so the depth-8 diagnostic overstates the radiance by about
**22% (foreground) and 26-27% (highlight) relative to the formal depth-2
operator** (the denominator matters).
The path-weighted absolute difference is 92,298 / 85,271 / 23,477 for the
foreground (17.9-18.3% of the depth-8 totals) and 30,028 / 28,514 / 9,186 for
the highlight (20.8-21.3%).  Per-frame foreground ratios are 0.810-0.861
(median 0.822).  The per-path mean absolute difference (7.96/7.95/3.97 and
8.22/8.22/4.11) is dominated by the brightest paths.

**Corrected object-side table.**  With the depth-2 operator and depth-2
coverage, the bucket shares are the ones given in §4.35 (foreground
0.15/3.34/19.98/19.96/56.57%; highlight 0.01/1.09/13.26/12.94/72.69% for
12-23/24-32/33-42/43-53/54+).  The ordering and the conclusion are unchanged:
the low buckets contribute little, the best-observed bucket carries the
majority, and the no-support paths remain 73 foreground / 13 highlight.

**Decision (the first pre-registered branch).**  Fit, training and endpoint
evaluation all use depth 2; only the §4.35 diagnostic used depth 8.  The
§4.35 "deployed" label is corrected, its object-side table is replaced by
the depth-2 values above, and no formal metric needs re-evaluation (the
scored EXRs were rendered at depth 2).  No short paired run is warranted:
the operator difference is a diagnostic artefact, not a trained-model bias.
Future Teapot diagnostics must export `GS_MAX_DEPTH=2` (with
`GS_CANDIDATE_K=64`, chunk 8192) to match the formal entries.  Teapot
endpoints remain unchanged (27.3344 relight / 27.7021 novel); C, the NeRF arm
and the 320-step training remain paused.

### 4.37 Can training observations alone split base colour and capture light?

**Setup.**  Direction: base colour x exp(t), capture light x exp(-t); t>0 is
the §4.14 D direction (brighter base, darker light), t=ln(1.10)=0.0953 for
the 1.306 dB diagnostic.  Frozen u320 checkpoint, formal query depth 2,
candidate_k 297, 512x512, 32 spp, seed 0 for all comparisons.  Residual is
the official `relative_max_l1` on linear RGB, reported separately for
ordinary foreground, top-10% highlight, visible lamp region (GT luminance
>20 outside the mask) and ordinary background.  Part 1 uses the 16 frames of
§4.15; part 2 uses 6 frames per rotation group (with lamp frames) and holds
out one group at a time.

**Part 1: class-resolved sensitivity.**

| t | foreground | highlight | lamp region | ordinary background |
|---:|---:|---:|---:|---:|
| -0.05 | 0.152286 | 0.171630 | 0.765323 | 0.261862 |
| -0.02 | 0.152614 | 0.172075 | 0.768571 | 0.259018 |
| -0.01 | 0.152745 | 0.172272 | 0.769700 | 0.258498 |
| 0.00 | 0.152886 | 0.172494 | 0.770846 | 0.258206 |
| +0.01 | 0.153038 | 0.172740 | 0.772009 | 0.258146 |
| +0.02 | 0.153200 | 0.173010 | 0.773195 | 0.258324 |
| +0.05 | 0.153747 | 0.173976 | 0.776869 | 0.260312 |

Central slopes dL/dt at t=0 (eps 0.01 and 0.02 agree): foreground
**+0.01465**, highlight **+0.02336**, lamp **+0.11545**, ordinary background
**-0.01763**.  Seed-to-seed noise of the class loss: 5.50e-4 (foreground),
1.65e-3 (highlight), 2.01e-4 (lamp), 1.41e-5 (background), per frame.

Reading: a positive slope means the class prefers t<0 (darker base, brighter
light).  At t=0 the foreground, highlight and lamp region all prefer that
local direction, the lamp by far the most strongly; the ordinary background
prefers the opposite local direction, with a shallow minimum near t=+0.01.
The scan covers -0.05 to +0.05 while the diagnostic D direction is +0.0953,
so the correct statement is: **within the measured range no class selects
D**.  The foreground change over 0.01 (1.5e-4) is at the seed noise of one
frame but the 16-frame mean is stable; the lamp and background changes are
far above their noise and have opposite signs.  The per-frame seed
differences are used only as magnitude references.

**Part 2: cross-pose consistency (foreground loss, one group held out).**

| held-out group | selected t on the other three | held-out best t | held loss at selected | held loss at t=0 | delta |
|---:|---:|---:|---:|---:|---:|
| 0 | -0.05 | -0.10 | 0.152758 | 0.153257 | -0.000499 |
| 1 | -0.05 | -0.05 | 0.157943 | 0.158181 | -0.000238 |
| 2 | **-0.10** | **0.00** | 0.150783 | 0.149797 | **+0.000986** |
| 3 | -0.05 | -0.10 | 0.152857 | 0.153566 | -0.000709 |

All four folds select t<0; three select -0.05 and one (group 2) selects the
negative grid edge -0.10.  No fold selects a positive t.  The held-out group
2 has its best loss at t=0, so what fails there is **cross-pose transfer**,
not a preference for positive t.  The held-out deltas are -2.4e-4 to -7.1e-4
in three folds and +9.9e-4 in group 2; the equal-weight mean over the four
folds is only **-0.000115** in foreground loss relative to t=0, and one fold
worsens by 0.000986.  These deltas are 1.1-4.5x the 6-frame seed-noise level
(~2.2e-4), i.e. marginal.

**Decision (the pre-registered "cannot calibrate" branch, limited scope).**
The direction of local preference flips by pixel class
(foreground/highlight/lamp vs ordinary background); one of four cross-pose
folds fails to transfer; the held-out changes are comparable to a few times
the sampling noise; and the estimate is driven to the negative side in every
fold.  Therefore, **with this model and this loss-based calibration rule,
the base/light split is not stably identified and the selected scale does
not point to the relight-benefiting side.**  This does *not* prove that the
absolute scale in the training images is unidentifiable in principle: a loss
can be highly sensitive to scale while preferring a solution that hurts
cross-illumination transfer, and the lamp-region result is exactly that case.
No estimation rule is locked, no zero-training endpoint evaluation is run,
and another 320-step training would not close this evidence gap.  Teapot
endpoints and the existing baseline remain unchanged (27.3344 relight /
27.7021 novel); C, the NeRF arm and new training remain paused.

**Caveats.**  Resolution/spp are 512/32 (the training's own resolution
schedule is not replayed); the 16+24 frame samples are stratified but not
exhaustive; the part-2 estimate uses only the foreground loss, while the
part-1 class table shows the background pulls the other way.  The seed-noise
figures are per-frame mean absolute loss differences, not confidence
intervals.

### 4.38 Is there an independent scale reference in the Teapot capture?

**Criterion.**  An independent reference must be recorded at capture time,
independently known numerically, and mappable to the linear HDR observations:
a reference surface of known reflectance under an explicit illumination
geometry, or a measured incident radiance at a known position and direction.
A surface that merely "looks grey" or camera exposure metadata alone is not
sufficient to separate the object's reflectance from the illumination.

**What the capture contains.**

* `data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated/` has 200
  frames (512x512, x_fov 90, linear EXR), object masks, and a
  `transforms.json` whose frame fields are only `file_path`,
  `transform_matrix`, `rotation` and `mask_path`.  There is no exposure
  record, no reference-surface annotation and no incident-radiance
  measurement.
* `env.exr` (bedroom_v2) is the **GT asset of the original capture
  illumination**; the three-environment relight targets are the teapot
  reference images under lythwood, ballroom and cathedral.  Per §2.85, the
  four `env*.exr` files are the same map (best horizontal shift 0 px, corr
  1.0000, max abs difference 1.36 at a peak of 97.4); the per-frame rotation
  is applied by the rotater/config, not baked into the files.  Using
  `env.exr` for calibration would add a light prior to a method whose premise
  is "light from training observations only"; that is why it is excluded
  from the formal input.  The background of every frame is the same bedroom
  HDR panorama, i.e. the signal the light estimate already uses.
* Tone-mapped inspections of frames 0000/0055/0090/0145 show the teapot
  composited into the bedroom panorama (walls, floor, bed, mirror, dresser).
  Those are panorama radiance, not surfaces with independently known
  reflectance; there is no reflectance chart, calibration sphere or support
  surface with a known BRDF.  The teapot's roughness is known (0.2), but its
  base colour is precisely the unknown being recovered.
* The release README describes the synthetic data as rendered with an HDR
  environment; no calibration or measurement metadata is provided with the
  frames.

**Decision.**  **There is no independent scale reference in this capture.**
The only absolute quantity present is the GT environment map, which is the
relight answer rather than an independent reference.  Per the pre-registered
rule, the Teapot absolute-scale chase ends here: with the current synthetic
capture and the current loss, the base/light split cannot be pinned
independently, and the 1.306 dB reverse-scaling benefit (§4.14) remains a
mechanism diagnostic that uses the relight ground truth, not something
obtained from training observations alone.

**What would reopen it.**  A capture that records a reference surface of
known reflectance under a known illumination geometry, or a calibrated
incident-radiance measurement at a known position and direction, alongside
the linear images.  With such a reference the scale is fixed first and the
relight result revealed afterwards, with NeRF and GS receiving the same
reference input.

**Project status.**  3DGS has replaced the NeRF emitter on Teapot end to
end: full object optimisation, novel views, three-environment relight, and
geometry/material evaluation.  The complete run is 12.50 h against 14.29 h
(1 h 47 min, 12.5%), an observation from two independent runs.  Formal
quality is still behind: relight **27.3344 vs 29.0995 dB**, novel view
**27.7021 vs 29.7005 dB**.  The engineering substitution works; "faster and
better" still lacks quality evidence.  The 1.306 dB reverse-scaling benefit
is a relight-GT mechanism diagnostic, not a rule selected from training
observations.  Another gain sweep or a rerun of the same 320-step
trajectory does not supply that evidence.

### 4.39 Can the Teapot light-construction rule transfer to Head?

**The Teapot final rule (locked).**  The light used by u320 (`snap_2000.pt`)
is built as follows:

1. *Data*: 180 training images, masks, cameras and per-frame rotations;
   512x512 linear EXRs.
2. *Geometry*: a predetermined 4,608-position Fibonacci shell at GL radius
   1.5 with base angular scale; lamp rows are selected by projecting the
   grid into every training view and counting views whose projected pixel is
   an observed bright background pixel (luminance >20); rows with >=3 hits
   are moved to the nearest validated 3-D lamp point's direction and depth.
   The 3-D lamp points themselves come from the separate §3.1 depth check
   (seven strict emitters: support >=8, reprojection <=8 px, >=2 rotation
   groups), stored in `results/background_depth/depth_check.json`.
3. *Rays*: all bright background pixels (luminance >20, area weight 1) plus
   a stratified 1/16 of the other background pixels per 64x64 block (weight
   16).
4. *Solve*: nonnegative least squares for the DC radiance of each Gaussian,
   ridge 1e-8 of the diagonal mean, FISTA 20,000 iterations.

The reusable parts are the data interface, the stratified background-ray
sampling and the NNLS/FISTA solve.  The scene-specific parts are the shell
radius/grid (1.5/4,608), the fixed bright-pixel threshold (20), the compact
point-emitter depth check, and the nearest-lamp placement/scale.

**Head check.**  The Head dataset has the same interface (200 frames,
512x512, x_fov 90, four rotation groups, masks).  Bright-background
statistics:

| dataset | frames with bg>20 | total bg>20 px | frames with bg>5 | total bg>5 px | image mean | bg max |
|---|---:|---:|---:|---:|---:|---:|
| Teapot | 115/200 | 224,297 | 121/200 | 483,567 | 0.216-1.80 | 0.69-82.6 |
| Head | 76/200 | 15,273 | 92/200 | 24,977 | 0.030-1.62 | 0.13-2039.8 |

The Head chandelier is visible above the fixed threshold in only 76/200
frames (22/21/17/16 per rotation group) with 15x fewer pixels than Teapot,
and a four-frame sample (0/55/90/145) contained no >20 pixel at all.  The
existing Head GS light is not built by this rule: `head_env_final_near.pt`
has 17,614 far Gaussians on a 192x96 shell (radius 10) plus 86 near
chandelier bins at r_gl=0.7596, with 818 source-cone bins removed, a fitted
core model and a 4.076-degree rotation offset (`build_gs_light_final.py`,
`head_phase2b_lamp.py`, `fit_lamp_offset_from_images.py`).

**Transfer audit.**

| step | Teapot implementation | Head transfer |
|---|---|---|
| frames/masks/cameras/rotations | dataparser | **reusable as-is** (same 200x512 structure) |
| background ray sampling (1/16 per 64x64, weight 16) | `gs_light_estimate_sampled.py` | **reusable** (same resolution); only the lamp class depends on step 3 |
| lamp pixels = bright background (>20) | fixed threshold | **scene-specific**: 76/200 Head frames vs 115/200 Teapot, 15x fewer pixels; a scene-adaptive exposure threshold/normalisation is needed |
| compact lamp-point localisation (strict emitters) | §3.1 depth check | **not transferable as-is**: assumes compact bright points; Head's chandelier is extended and dim in most views |
| shell grid (4,608 Fibonacci, radius 1.5) | `teapot_geom_from_images.py` | **scene-specific**: Head uses 192x96 at radius 10 with cone removal; no automatic radius/grid rule |
| near-lamp placement at nearest point depth, scale d/1.5 | `teapot_geom_from_images.py` | **depends on the two rows above**: Head's 86-bin core and 0.7596 distance came from a separate pipeline |
| NNLS/FISTA solve, ridge, nonnegativity | `gs_light_estimate_sampled.py` | **reusable** given a valid lamp mask and geometry |

**Decision.**  The Teapot light-construction rule does **not** transfer
directly to Head: two of its inputs (the bright-pixel threshold and the
compact lamp geometry) are Teapot-specific, and Head's extended chandelier
was handled by a different, hand-fitted pipeline.  Per the pre-registered
rule, the next method work is therefore **scene-adaptive light
construction** - exposure-normalised lamp detection, extended-source
handling, and an automatic shell radius/grid - not a full Head endpoint
comparison.  If that rule is made to transfer, the Head endpoint (which
already has a complete NeRF reference and a diffuse material) is the right
cross-scene test.  Teapot endpoints remain 27.3344 / 27.7021 dB; C, the NeRF
arm and new training remain paused.

### 4.40 The Teapot lamp rule on Head: localisation transfers, geometry sampling fails

**Protocol.**  The original `background_depth_localize.py` and
`teapot_geom_from_images.py` logic was run unchanged with only dataset/config
paths changed: 180 training views (dataparser split; the 20 test views are
not read), the same bright-component detector (luminance >60, area >=15,
peak >=75), the same 15 px/4-support/0.30-fraction group validation, the same
across-group merge and strict filter (support >=8, median reprojection <=8 px,
>=2 groups), and the same 4,608-point Fibonacci shell at radius 1.5,
min_hits=3, bright-pixel threshold 20.  A Teapot rerun reproduces the stored
geometry exactly (51 selected, identical hit histogram, reprojection median
2.1969 px), confirming the code path.

| quantity | Teapot | Head |
|---|---|---|
| training views / rotation groups | 180 / 4x45 | 180 / 4x45 |
| views with bright components, per group | 18 / 21 / 22 / 19 | 20 / 15 / 12 / 9 |
| bright components, per group | 56 / 60 / 81 / 64 | 20 / 15 / 12 / 9 |
| total components (frames) | 261 (80) | 56 (56) |
| accepted group candidates, per group | 11 / 19 / 17 / 21 | 1 / 1 / 1 / 1 |
| merged candidates / strict candidates | 39 / **7** | 1 / **1** |
| strict support range; groups; median reprojection; max intersection angle | 24-61 views; 2-4; 1.0-13.4 px; 33-72 deg | **54 views; 4; 1.71 px; 58.2 deg** |
| selected near-lamp Gaussians (original rule) | **51** | **3** |
| selected reprojection median / p90 | 2.20 / 30.17 px | 1.00 / 10.33 px |
| valid geometry generated | yes | yes (3 Gaussians) |
| radiance fit (snap_2000 protocol) | 2,758,373 rays, 51 near, 2,000 FISTA | 2,371,612 rays (12,693 lamp), 3 near, 2,000 FISTA, 31 s |

**What transferred.**  The detection and multi-view localisation transfer
completely.  Head yields 56 components in 56 frames, one accepted candidate
per rotation group, merged into a single strict candidate with **54
supporting training views across all four rotation groups**, 1.71 px median
reprojection and a 58.2-degree maximum intersection angle.  The recovered
centre is (-0.529, 0.045, 0.540), depth 0.757; this matches the existing
Head light's chandelier direction (`u_true` = (-0.701, 0.060, 0.711)) and
radius (0.7596) even though it was obtained independently by the Teapot
algorithm.  The candidate count is smaller than Teapot's, but it is not
insufficient: one well-supported extended source is the correct answer for
this scene.

**Where it first fails.**  The geometry stage.  At the chandelier depth
0.757, the fixed 4,608-direction/radius-1.5 grid has only **3 directions**
whose projection lands on the bright lamp region (hit counts 31, 53, 3).
The radiance fit then places all the near emission on those three small
Gaussians (emission max 569.7) while the 4,605 shell Gaussians fit the
background.

**Frozen-object forward check.**  The Head complete NeRF endpoint
(step-2319) was frozen and 16 training views were rendered twice with the
same sampling: under its own NeRF emitter and under the rule-built light.
sRGB PSNR against the observed training images:

| light | foreground PSNR | background PSNR | foreground mean (pred / obs) |
|---|---:|---:|---:|
| NeRF reference | **33.37** | **35.08** | 0.0869 / 0.0866 |
| rule-built (3 near) | 20.34 | 22.22 | 0.1467 / 0.0866 |
| difference | **-13.03** | **-12.87** | +69% foreground |

All 16 views are worse (foreground deltas -5.7 to -18.3 dB).  The
background mean is close (0.338 vs 0.320), so the shell/background part is
roughly right; the failure is concentrated in the near-lamp representation:
three small, extremely bright Gaussians over-brighten the frozen object's
foreground.  The direction of the error is consistent with an extended
source collapsed onto too few angular samples, not with a wrong candidate
position.

**Decision (first failing step).**  Detection, cross-view correspondence and
held-out reprojection all pass; the first step that loses the multi-view
evidence is the **near-lamp geometry sampling** under the fixed shell.  The
next method work is therefore a scene-adaptive local lamp sub-grid or
finite-area source representation at the localised candidate (keeping the
detector, the shell radius and the raw-HDR NNLS fixed), not another
threshold change and not a Head endpoint run.  The frozen-object forward
check is the acceptance test for that change: the rule-built light must stop
over-brightening the foreground before a full Head endpoint comparison is
scheduled.  Teapot endpoints remain 27.3344 / 27.7021 dB; C, the NeRF arm and
new training remain paused.

**Caveats.**  The frozen object was trained with the reference light, so part
of the 13 dB is object-light mismatch rather than pure light error; the check
still isolates the direction and magnitude of the failure, and the reference
render reproduces the observations (33.4 dB foreground).  Only 16 training
views are used; the full 180-view forward and the 20 test views are reserved
for the acceptance run of the fixed rule.

### 4.41 Head near/shell split and one local lamp-face version

**Split (same frozen object, same 16 frames).**  Three renders with the same
sampling: full light, near-only (shell emission zeroed) and shell-only (near
emission zeroed).  Geometry, opacity, ordering and transmittance are
unchanged; only the decoded emission is zeroed.  Linear closure full =
near + shell holds to 1.8e-4 max / 2.3e-8 mean.

| class | observed | full | near-only | shell-only |
|---|---:|---:|---:|---:|
| foreground | 0.0866 | 0.1467 | 0.1081 | **0.0385** |
| background lamp core | 685.9 | 239.4 | 239.0 | 0.435 |
| outer ring (5 px) | 0.338 | 128.1 | 128.0 | 0.111 |
| ordinary background | 0.0826 | 0.1576 | 0.0741 | 0.0835 |

The shell alone is **below** the observed foreground (0.0385 vs 0.0866), so
the shell does not over-illuminate the object; zeroing the 3 near Gaussians
would undershoot by 0.048.  The near contribution is concentrated on
over-predicted pixels and views (per-view correlation 0.904; near-on-over
0.13-0.34 vs near-on-under 0.02-0.13).  The profile, however, is inverted:
the predicted core is too dim (239 vs 686) and the predicted ring is 380x
too bright (128 vs 0.338).  The 3 Gaussians have an angular support of about
5 deg, while the observed bright region has angular radii 0.79 / 1.18 / 1.99
deg (p10/50/90 over 62 views).  So the second pre-registered case holds:
there is room in the local lamp face, but the problem is spatial
distribution, not the total alone.

**One local lamp-face version.**  Rule: theta = p90 observed angular radius
(1.99 deg), local angular sigma = theta/3 (0.665 deg), hexagonal spacing
1.151 deg, Gaussians laid inside the theta disk at the localised lamp depth
0.757.  This gives **13 local Gaussians** (4,605-row shell + 13 = 4,618);
the 3 old near rows are replaced.  Rays, 1/16 sampling, linear HDR, 2,000
FISTA and ridge are unchanged.  Build time 24.5 s; emission mean 1.267, max
1030.5.  Query timing on a fixed 65,536-ray batch: old 3.16 us/query, new
2.55 us/query (no measurable slowdown at this size).

Forward, same protocol (16 analysis frames; 8 additional training frames
held out from the 16-frame analysis):

| quantity | observed | old 3-near light | local 13-near light |
|---|---:|---:|---:|
| foreground mean (16 frames) | 0.0866 | 0.1467 | **0.1308** |
| foreground PSNR | - | 20.34 | **22.37** |
| background PSNR | - | 22.22 | 22.03 |
| lamp core mean | 685.9 | 239.4 | **342.6** |
| outer ring mean | 0.338 | 128.1 | 105.2 |
| ordinary background | 0.0826 | 0.1576 | **0.1384** |
| foreground mean, 8 extra training frames | 0.1089 | - | 0.1838 (1.69x) |
| predicted lamp area vs observed (frames with a lamp) | 1x | - | **2-6x** |

**Acceptance.**  Foreground mean fell (0.1467 -> 0.1308) but is still above
the observation by 0.044; the core rose (239 -> 343) but remains half the
observed; the ring improved (128 -> 105) but is still about 300x the
observed; the predicted bright area is 2-6x too wide; the 8 held-out
training frames are over-predicted by 69% (0.1838 vs 0.1089).  The local
version is an improvement on every aggregate but **fails the spatial
acceptance**: the p90-extent/theta-3 size rule is still too coarse and too
soft for the observed hard-edged lamp.

**Decision.**  The split confirmed that the near lamp is the actionable
component (shell alone is under, near contribution tracks the excess), and
one local version was built exactly as pre-registered.  The failure is now
localised to the **local Gaussian size rule**: matching the observed angular
extent is not enough; the observed lamp profile has a nearly hard edge
(core-to-ring transition of about one pixel) while the Gaussian basis has
soft tails.  The next method work is to derive the local size from the
observed edge width/profile (or use a hard-edged finite-area source), with
the detector, localisation, shell radius, rays, linear HDR and NNLS fixed.
The acceptance tests remain: foreground mean, held-out-within-training error,
lamp integral and width, and the outer ring; the 20 formal test views stay
unused until the rule is locked.  Teapot endpoints remain 27.3344 / 27.7021
dB; C, the NeRF arm and object training remain paused.

**Caveats.**  The frozen object was trained with the reference light; the
absolute PSNRs are not a quality claim, only a same-object comparison.  The
8 "held-out" training frames are held out from the 16-frame analysis, not
from the light fit; the 20 test views remain the formal holdout.  One local
version only was run, as pre-registered.

### 4.42 Head lamp: offset vs widening, and one bounded-support version

**Gain arithmetic (old 3-Gaussian light, shell fixed).**  To match the
observed foreground mean the near emission would need a gain of
(0.0866-0.0385)/0.1081 = **0.445**; to match the observed lamp core it would
need (685.9-0.435)/239.0 = **2.87**.  No single gain satisfies both: the same
lamp over-illuminates the Head object surface while the camera-seen core is
dim.  The 13-Gaussian version raises foreground PSNR by **2.03 dB**, removes
**26.5%** of the foreground excess, and leaves the outer ring at **311x** the
observed.

**Offset vs widening (8 largest visible-lamp frames; 5 pass the border and
component checks).**  Background-subtracted blob diagnostics, before and
after translating the predicted centroid onto the observed one (diagnostic
only; official scores keep the unshifted images):

| quantity | observed | old 3 near | new 13 near |
|---|---:|---:|---:|
| centroid offset | - | 2.82 px | 2.54 px |
| 10-90% edge width, original | **1.65 px** | **6.48 px** | **4.73 px** |
| 10-90% edge width, centroid-aligned | - | 6.70 px | 4.58 px |
| total blob integral | 337,328 | 338,781 (1.004x) | 218,165 (0.65x) |
| area at >20 threshold | 464 px | 2,473 px (5.3x) | 1,054 px (2.3x) |
| area at 50% of own peak | 385 px | 420 px (1.09x) | 195 px (0.51x) |
| 5-px ring mean | 0.139 | 147.4 (aligned 150.8) | 101.0 (aligned 99.8) |

Centroid alignment does **not** reduce the width or the ring integral, so
the dominant error is **edge widening**, not projection offset (the offsets
are 2.5-2.8 px, smaller than the excess width).  The old light's total
integral matches the observation, but the distribution is wrong (core dim,
ring bright); the 13-Gaussian light is also too dim overall.

**One bounded-support version.**  A finite luminous boundary is a disk on
the localised lamp plane (centre = the localised candidate, normal = its
direction), radius = depth x tan(p90 observed angular radius) = **0.02636**
(theta 1.99 deg).  The 13 local Gaussians and the 4,605-row shell are kept;
the same boundary masks the local Gaussians' contribution in both the fit
and the object-shading query (the query is patched for the forward run).
Rays, 1/16 sampling, linear HDR, 2,000 FISTA and ridge are unchanged.  Fit:
emission mean 1.362, max 1111.9, build 24.8 s.

Forward acceptance (same frozen Head object; 16 analysis frames and 8
additional training frames):

| quantity | observed | old 3 near | 13 near | **bounded 13** |
|---|---:|---:|---:|---:|
| foreground mean, 16 frames | 0.0866 | 0.1467 | 0.1308 | **0.1100** |
| foreground PSNR | - | 20.34 | 22.37 | **23.96** |
| lamp core mean | 672.9 | 239.4 | 342.6 | **354.8** |
| outer-ring mean | 0.299 | 128.1 | 105.2 | **50.9** |
| edge width (frames with a lamp) | 1.65 px | 6.48 px | 4.73 px | **3.05 px** |
| lamp area >20 (lamp frames) | 85-416 px | - | 2-6x | **1.6-2.3x** |
| extra 8 frames: foreground mean | 0.1089 | - | 0.1838 | **0.1526** |
| extra 8 frames: core / ring | 743 / 0.202 | - | 292 / 128.6 | **248.6 / 80.3** |

**Acceptance and first remaining failure.**  The bounded version improves
every aggregate (foreground excess 0.0601 -> 0.0234, ring 128 -> 51, width
6.5 -> 3.05 px) but does **not** pass the spatial acceptance: the ring is
still about 170x the observation, the width is 1.85x, the core is 53% of the
observed, and the foreground remains 27% high.  On the extra training frames
the core falls while the ring improves - the boundary re-fit trades core
radiance for a cleaner edge.  The first remaining failure is therefore the
**shared 3D support estimate**: a circular disk perpendicular to the
candidate direction at the p90 angular radius is too crude (the observed
contours vary from 0.79 to 2.36 deg and are not circular in projection).  The
next method work is to estimate the shared 3D extent shape/orientation from
the multi-view contours (and use its projected outline per view), keeping the
detector, lamp centre/depth, shell, rays, linear HDR, NNLS and the boundary
query rule.  No further version is run in this round; the 20 formal test
views remain unused, and the 8 "held-out" frames are still same-fit and are
reported only as a paired baseline.  Teapot endpoints remain 27.3344 /
27.7021 dB; C, the NeRF arm and object training remain paused.

**Scope note.**  The 8 extra forward frames were included in the lamp-extent
estimation, the p90 and the NNLS (only separated at the forward stage); they
are not a true holdout.  The next version must use one consistent
train/validation split for both the 13-Gaussian control and the new version
and complete the paired baseline for that split.

### 4.43 Head lamp: a true split and a disk-vs-ellipse geometry validation

**True internal split.**  Sixteen validation frames, four per rotation
group, selected as fully visible lamp blobs stratified by apparent area:
**16, 35, 37, 43, 66, 67, 79, 86, 97, 102, 123, 126, 151, 161, 162, 179**.
They are excluded from the lamp localisation, the angular-extent p90 and the
NNLS.  The 164 remaining training views give:

| quantity | value |
|---|---|
| localised lamp centre / depth | (-0.5279, 0.0461, 0.5376) / **0.7549** |
| strict support | 14 views, all 4 rotation groups |
| angular extent p90 | **1.861 deg** |
| disk boundary radius | **0.02453** |
| local Gaussians | 13 (4,608 shell + 13) |
| fit rays / lamp rays | 2,172,559 / 10,065 |
| emission mean / max | 1.495 / 1182.9 |

A first split selected the four largest blobs per group; the disk then
under-covered the held-out views (IoU 0.277, missed 66.6%, disk area 140 vs
observed 305 px).  That is a selection artefact, not a shape result, and it
is why the stratified split is used for the conclusions below.

**Disk projection on the held-out views.**  The 3D disk projected with
subpixel coverage; observed blob = fully visible background components near
the projection; visible-disk metrics exclude the object mask (the occluded
fraction is **0.04%**, so this correction is immaterial on these frames):

| quantity | value |
|---|---:|
| contour IoU (visible disk vs observed) | **0.465** |
| missed core (observed outside disk) | **26.5%** |
| over-coverage (visible disk outside observed) | **41.4%** |
| disk area / observed area | 190 / 164 px |
| ring energy inside disk, outside observed | 23,697 (94.1% of the total; 92.8% as the per-frame equal-weight mean) |
| ring energy outside disk | 1,477 (5.9% of the total; 7.2% per-frame mean) |
| core predicted / observed | 329 / 690 |

The residual ring energy is overwhelmingly inside the disk and outside the
observed blob, so the lamp-face shape/orientation is the direct lever.  The
disk misses on the large blobs and over-covers the small ones (per-frame
missed 0.03-0.56, over 0.35-0.59): a single circular disk cannot match the
apparent-size variation.

**Disk vs oriented ellipse (geometry only, no radiance refit).**  An ellipse
in the lamp plane (normal fixed to the localised direction) is fitted on the
164 training frames' contours and validated on the same 16 held-out frames:

| quantity | disk (r=0.02453) | ellipse |
|---|---:|---:|
| semi-axes / orientation | - | **0.01534 / 0.04068, phi=0.173 rad (axis ratio 2.65)** |
| validation IoU | 0.455 | **0.534** |
| missed core | 0.224 | **0.212** |
| over-coverage | 0.452 | **0.360** |
| visible area | 213.8 px | 197.3 px |
| training IoU | 0.431 | **0.543** |

The ellipse reduces over-coverage by 20% and improves IoU by 0.079 while
slightly improving the missed core, on held-out views.  The disk IoU/area in
the projection table (0.465 / 190 px) and in this matched ellipse table
(0.455 / 213.8 px) differ slightly because of mask/aggregation; the +0.079
shape gain must always be quoted from this second, same-mask paired table.
Accurate statement: **with the lamp centre and lamp-plane normal fixed,
estimating the two semi-axes and the in-plane rotation from the training
contours improves the prediction of the lamp blob on new views.**  The
plane normal was not optimised in this round, and the radiance/foreground
benefit still has to be measured.  The condition "reduces overflow while
keeping the core" is satisfied.

**Decision.**  The geometry validation supports replacing the circular disk
with an oriented ellipse for the Head lamp face.  The next step, not run in
this round, is the paired radiance fit: disk vs ellipse with the same 164
training views, rays, linear HDR, boundary-query rule and 2,000-iteration
FISTA, evaluated on the 16 held-out frames for foreground PSNR, lamp core
integral and outer-ring leakage (and only then, if it wins, a Head endpoint
with the same split).  No object training and no test view is used; Teapot
endpoints remain 27.3344 / 27.7021 dB.  The previous 8 diagnostic frames
remain same-fit diagnostics; the 20 formal test views remain sealed.

### 4.44 Paired radiance fit: disk vs ellipse on the true split

**Setup.**  Both arms use the same 164 training views, ray set and weights,
4,608-row shell, 13 local Gaussians, linear HDR, boundary-query rule and
2,000-iteration FISTA; the frozen Head endpoint and the same 16 validation
frames are used for the forward.  The ellipse arm re-lays the 13 local
Gaussians inside the ellipse (the disk layout scaled to a=0.01534,
b=0.04068, phi=0.173), so the measured effect is **ellipse boundary +
corresponding layout**.  Ellipse fit: emission mean 1.717, max 1190.0,
25.2 s.

**Paired results on the 16 held-out views** (same observed masks and
aggregation for both arms):

| criterion | disk | ellipse | change |
|---|---:|---:|---:|
| 5-px outer-ring predicted sum (pixel-summed) | 76,116 | 76,320 | **+204 (+0.27%, worse)** |
| 5-px outer-ring mean (per-frame equal-weight) | 60.38 | 61.90 | **+2.5% (worse)** |
| views with lower ring | - | **8 / 16** | mixed |
| lamp core predicted/observed | 0.411 | **0.502** | closer to 1 |
| views with core ratio closer to 1 | - | **15 / 16** | - |
| foreground PSNR | 29.13 | **30.12** | **+0.99 dB** |
| foreground MAE | 0.01315 | **0.01042** | -20.8% |
| views with better foreground PSNR | - | **16 / 16** | - |
| foreground mean (pred / obs 0.03291) | 0.03917 (+19.0%) | 0.04084 (+24.1%) | over-brightness grows |

**Reading against the three criteria.**

1. *Outer ring:* **fails.** The ellipse reduces the over-covered
   *projection area* but not the ring radiance: the pixel-summed predicted
   ring integral rises by 204 (+0.27%), the per-frame equal-weight ring mean
   rises by 2.5%, and exactly 8 of 16 views are lower and 8 higher.  What
   fails is that the already-large leakage remains; these two comparisons
   are not enough to claim that the core improvement *must* cost
   ring energy.  The ring remains about 200x the observed.
2. *Core integral:* **passes** (ratio closer to 1, 15/16 views).
3. *Frozen foreground:* PSNR and MAE **pass** (16/16 views, +0.99 dB;
   MAE -20.8%), but the foreground *mean* moves farther from the observation
   (bias +19.0% -> +24.1% of the observed 0.0329).  Both conclusions stand:
   the per-view error consistency improves, and the absolute brightness is
   still uncalibrated.

**Decision.**  Not all three criteria pass (ring and foreground mean fail), so
per the pre-registered rule the result is capped at **lamp-image
reconstruction**: the oriented ellipse improves the lamp core, the contour
and the frozen-object PSNR, but does not reduce the outer-ring leakage or
the object's over-bright mean.  No full inverse-rendering run is scheduled
and no Head endpoint is started.  The remaining gap is the radiance /
spatial-support distribution, not the outline alone.

**Data splits.**  The 16 validation frames validate the *light
estimation* (all with the lamp fully visible).  A formal Head endpoint would,
after the rule is locked, rebuild the GS light with all **180 training
views** and compare on the sealed **20 test views** against the complete NeRF
- this is not triggered by the current result.  Teapot endpoints remain
27.3344 / 27.7021 dB; C, the NeRF arm and object training remain paused.

### 4.45 Why the ellipse barely reduces the ring energy: a rendered budget

**Setup.**  Use the two fitted lights and the 16 validation frames.  Render
the near-lamp-only and shell-only images for both arms with the same sampling
and boundary query as the forward, partition the fixed observed 5-px ring by
the subpixel disk/ellipse projections into disk-only, both, ellipse-only and
neither, and sum the rendered near and shell integrals per class.  The split
renders reproduce the full ring delta up to a single common per-ray factor
**3.000** (the full render's guiding/MIS weight; the zeroed-SH variants do
not carry it).  Scaling by it closes exactly to the forward's **+204.4**.

| class | ring pixels (share) | disk near | ellipse near | delta near | delta shell | delta total |
|---|---:|---:|---:|---:|---:|---:|
| disk-only | 304 (8.9%) | 29,433 | 3,162 | **-26,271** | +0.001 | **-26,271** |
| both | 301 (8.8%) | 41,997 | 45,596 | **+3,599** | 0.000 | **+3,599** |
| ellipse-only | 252 (7.4%) | 1,191 | 24,586 | **+23,396** | -2.1 | **+23,396** |
| neither | 2,557 (74.9%) | 2,896 | 2,717 | -180 | -337 | **-517** |
| total | 3,414 | 75,517 | 76,061 | +544 | -339 | **+204.4** |

(All values are per-frame means scaled by the 3.000 closure factor.)

**Reading.**

* The disk-only region is **not dark**: it carried 29,433 of the disk ring
  near energy; the ellipse boundary indeed removes it (-26,271).
* But the ellipse's **new coverage adds back almost the same amount**
  (+23,396), and the common region brightens by +3,599; the net is the
  observed +204.  The leakage does not fall because the shape change swaps
  one covered area for another of similar brightness.
* This is consistent with the fitted parameters: the ellipse area
  pi*a*b = 1.961e-3 is **3.8% larger** than the disk area pi*r^2 = 1.890e-3,
  and the ellipse arm's emission mean is **14.9% higher** (1.717 vs 1.495).
  The contour fit optimised the projected overlap, not the total lamp-face
  area or energy.

**Decision.**  The geometry IoU gain cannot by itself reduce the ring
leakage: the disk-only saving is cancelled by the ellipse's new coverage and
the common-region brightening.  The positive increment is dominated by the
new coverage, so a further contour attempt is only justified if it
**constrains the total lamp-face area/energy** (e.g. fix or penalise
pi*a*b, or add an edge/area prior in the radiance fit) rather than rotating
or stretching the support.  The alternative is to work on the local
Gaussians' radiance fit, since the new area is fitted as bright as the
removed one.  No full inverse-rendering run and no Head endpoint are
scheduled; the 20 test views remain sealed.  Teapot endpoints remain
27.3344 / 27.7021 dB.

### 4.46 Fixed-shape near-lamp gain: a training-side interval and one validation

**Split verification.**  Full, near-only and shell-only renders on four
validation frames, for both arms, with the same sampling and boundary query:
the per-pixel linear closure (luminance) is **3e-8 mean / 2.4e-4 max**, and
the near+shell ring and core integrals equal the full render.  The earlier
**3.000** factor is the **RGB three-channel sum vs luminance mean**, not
guiding/MIS: the verification luminance ring sums times 3 reproduce the
forward's RGB sums exactly (e.g. frame 16: 35,355 x 3 = 106,064).  The split
is therefore usable to predict the fixed-shape gain.

**Relative leakage diagnostic.**  With the aggregate core ratios the ellipse
relative leakage per unit core energy is (76,320/76,116)/(0.502/0.411) =
**0.821**; with the per-frame mean ratios it is (76,320/76,116)/(0.563/0.477)
= **0.850**.  Both are quoted; neither is used to choose the gain.

**Training-side gain interval.**  Fix the ellipse and its internal radiance
distribution; the core and ring integrals are linear in the near gain:
P(g) = P_shell + g P_near.  On the 164 fit views (the 16 validation views
excluded), per rotation group:

| group | frames with a lamp | disk core ratio | g lower bound (core better) | g upper bound (ring below disk) |
|---|---:|---:|---:|---:|
| 0 deg | 15 | 0.361 | 0.757 | 1.257 |
| 90 deg | 11 | 0.381 | 0.754 | 1.115 |
| 180 deg | 8 | 0.379 | 0.856 | 0.990 |
| 270 deg | 5 | 0.506 | 0.830 | 0.955 |

Common interval **g in [0.856, 0.955]**; the pre-registered rule (midpoint of
the common interval, rounded to 0.01) selects **g = 0.91**.

**One validation on the 16 held-out views** (frozen object; same masks):

| quantity | disk | g=0.91 ellipse | ellipse g=1 (context) |
|---|---:|---:|---:|
| lamp core predicted/observed (aggregate) | 0.411 | **0.457** | 0.502 |
| core ratio per-frame mean | 0.477 | **0.512** | 0.563 |
| views with core ratio closer to 1 | - | 11 / 16 | 15 / 16 |
| 5-px ring predicted sum (RGB) | 76,116 | **69,474** | 76,320 |
| ring mean (per-frame) | 60.38 | **56.35** | 61.90 |
| views with lower ring | - | 10 / 16 | 8 / 16 |
| foreground PSNR | 29.13 | **30.41 (+1.28 dB)** | 30.12 |
| foreground MAE | 0.01315 | **0.00962** | 0.01042 |
| views with better foreground PSNR | - | **16 / 16** | 16 / 16 |
| foreground mean bias vs 0.03291 | +19.0% | **+21.0%** | +24.1% |

**Attribution.**  The +1.28 dB from the disk to the g=0.91 ellipse is the
**joint** benefit of the boundary, the local layout and the gain.  The gain
alone (g=1 -> 0.91) contributes **+0.29 dB** (30.12 -> 30.41), lowers the
ring from 76,320 to 69,474 and the core ratio from 0.502 to 0.457.  The 16
frames did not participate in selecting g, but they were used earlier to
compare the geometry, so they are an **internal validation** set, not a fresh
holdout.

**Decision.**  The training-selected g=0.91 transfers: it is the first
intervention that improves the absolute ring leakage (-8.7%), the core
integral (+11.2% aggregate) and the frozen-object foreground PSNR (+1.28 dB,
16/16 views) on held-out views, using training observations only.  The
foreground *mean bias* does not improve relative to the disk (+19.0% ->
+21.0%; it is better than the ellipse g=1, +24.1%), so the three criteria do
not all pass.  Per the pre-registered rule, the global near-lamp scaling ends
here; the remaining problem is the **in-plane radiance distribution** (and
the object's absolute brightness, which this light-only gain does not fix).
No full inverse-rendering run and no Head endpoint are scheduled; the 20
formal test views remain sealed.  The failed acceptance is a **0.00065**
linear-mean difference from the disk (predicted means 0.03917 vs 0.03982
against 0.03291 observed), while both remain +19%/+21% bright: tuning g
further on the internal set would turn it into a tuning set and would not
explain the common over-brightness.  Teapot endpoints remain 27.3344 /
27.7021 dB; C, the NeRF arm and object training remain paused.

### 4.47 Near-lamp Gaussians differ in core/ring roles; the shell share of the predicted foreground

**Setup.**  Fixed g=0.91 ellipse light and boundary.  On the training side
(8 non-validation frames, two per rotation group, with lamps), the camera
core and 5-px ring integrals are computed per local Gaussian from the
observed bright-region rays; the frozen-object foreground contributions are
computed from the real Head shading paths (1-spp dumps, 439,369 foreground
paths) re-queried with the same light per Gaussian.  The shell is kept as a
separate row.  (Core/ring are camera-query units and foreground is
path-weighted; only shares and selectivity ratios are compared across
columns.)

| local gaussian | emission | core | ring | foreground | core/emis | ring/emis | fg/emis | fg-share / core-share | ring-share / core-share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 690 | 14,510 | 6,196 | 436 | 21.0 | 8.98 | 0.63 | 0.68 | 1.75 |
| 1 | 198 | 3,233 | 1,942 | 103 | 16.3 | 9.81 | 0.52 | 0.72 | 2.46 |
| 2 | 259 | 1,948 | 8,121 | 411 | 7.5 | 31.31 | 1.59 | 4.77 | 17.09 |
| 3 | 649 | 23,698 | 5,268 | 1,107 | 36.5 | 8.12 | 1.71 | 1.06 | 0.91 |
| 4 | 1,083 | 32,100 | 3,061 | 1,994 | 29.6 | 2.83 | 1.84 | 1.40 | 0.39 |
| 5 | 310 | 944 | 11,089 | 170 | 3.0 | 35.75 | 0.55 | 4.08 | 48.15 |
| 6 | 460 | 12,211 | 12,668 | 843 | 26.5 | 27.52 | 1.83 | 1.56 | 4.25 |
| 7 | 896 | 35,395 | 13,644 | 1,733 | 39.5 | 15.22 | 1.93 | 1.11 | 1.58 |
| 8 | 891 | 37,762 | 266 | 1,942 | 42.4 | 0.30 | 2.18 | 1.16 | 0.03 |
| 9 | 268 | 3,240 | 719 | 379 | 12.1 | 2.68 | 1.41 | 2.64 | 0.91 |
| 10 | 938 | 46,580 | 3,289 | 1,164 | 49.7 | 3.51 | 1.24 | 0.56 | 0.29 |
| 11 | 871 | 59,421 | 5,303 | 1,977 | 68.3 | 6.09 | 2.27 | 0.75 | 0.37 |
| 12 | 571 | 24,958 | 636 | 839 | 43.7 | 1.11 | 1.47 | 0.76 | 0.10 |
| **local total** | **8,084** | **296,000** | **72,202** | **13,097** | - | - | - | 40.9% of fg | 97.4% of ring |
| **shell** | - | **548** | **1,922** | **18,933** | - | - | - | **59.1% of fg** | 2.6% of ring |

**Reading.**

* The 13 Gaussians are **not proportional** across the three roles.  The
  foreground-to-core share ratio spans 0.56-4.77 (CV 0.80) and the
  ring-to-core ratio spans 0.03-48.2 (CV 2.15).  There are clearly
  core-efficient, ring-light Gaussians (10, 11, 12, 8, 4, 3) and
  ring/foreground-heavy ones (2, 5, 6, 1, 0, 9).  A near redistribution is
  therefore a real opportunity, not a proportional rescaling.
* The **shell accounts for 59.1% of the light's *predicted* foreground
  radiance** (18,933 vs the local 13,097) while contributing only 0.18% of
  the camera core and 2.6% of the ring.  That share is of the prediction, not
  of the over-brightness: with per-pixel shell prediction S, near
  contribution N and observation Y, if S > Y the pixel remains over-bright
  by at least S - Y even with the near off, while if S < Y < S + N the near
  reduction can remove the whole excess even though the shell is more than
  half.  The table does not contain Y in the same units, so it gives **no
  shell attribution** and no bound on what the near can fix; that bound is
  measured in §4.48.

**Decision.**  The per-Gaussian table supports one constrained
near-redistribution candidate (move emission from the ring/foreground-heavy
local Gaussians to the core-efficient ones, non-negative, keeping the
training-side core/ring), which is the next fit to run.  Whether the shell
dominates the over-brightness is not established by this table; §4.48
measures the fixed-shell error floor against the observation in the same
linear-luminance units before any attribution is made.

### 4.48 Fixed-shell floor and a training-selected near redistribution

**Fixed-shell floor.**  Shell-only (S) and near-only (N) renders for the
g=0.91 ellipse light; Y is the observed linear foreground luminance; all on
the same foreground mask:

| set | Y | S | S+N | N | mean[max(S-Y,0)] | mean[max(S+N-Y,0)] | signed S+N-Y | S>Y pixels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 train diagnostics | 0.06076 | 0.04709 | 0.07716 | 0.03007 | **0.00363** | 0.01861 | +0.01640 | 49.4% |
| 16 internal validation | 0.03291 | 0.02937 | 0.03981 | 0.01043 | **0.00337** | 0.00824 | +0.00690 | 62.3% |

The shell mean is **below** the observation (0.0294 vs 0.0329); the
over-brightness is the near increment on top of it.  The fixed shell leaves
at least **0.00337** (validation) / 0.00363 (training) of positive brightness
excess; the near lamp can remove about **59%** (validation) / 80% (training)
of the positive excess.  The earlier "shell = 59.1% of the predicted
foreground" is therefore not an over-brightness attribution.

**Training-side multipliers (164 backgrounds only).**  Fix the g=0.91 ellipse
shape, shell and per-row chromaticity; each of the 13 near Gaussians gets a
non-negative multiplier (cap 2), with the core integral per rotation group
constrained to the g=0.91 error window; minimise the training ring integral.
The LP (HiGHS) succeeds; multipliers:

`[0, 0, 0, 1.911, 0, 0, 0, 2.0, 0.378, 0, 0, 2.0, 1.979]`

i.e. the ring-heavy 0/1/2/4/5/6/9/10 are switched off and 3/7/8/11/12 are
kept or raised.  Training ring integral 738,426 -> **477,749 (-35.3%)**; the
core is held at the g=0.91 level in 0/90/180 and +9.1% in 270.

**Candidate validation on the 16 internal views** (frozen object, same
masks; paired with g=0.91):

| quantity | g=0.91 | candidate |
|---|---:|---:|
| foreground PSNR | 30.41 | **30.80 (+0.40 dB)** |
| views with better foreground PSNR | - | **16 / 16** |
| foreground MAE | 0.00962 | **0.00959** |
| foreground mean (obs 0.03291) | 0.03981 (+20.9%) | **0.03676 (+11.7%)** |
| core ratio (aggregate) | 0.457 | **0.480** |
| core ratio per-frame mean | 0.512 | **0.545** |
| views with core ratio closer to 1 | - | 11 / 16 |
| 5-px ring predicted sum | 69,474 | **45,011 (-35.2%)** |
| ring mean | 56.35 | **35.97** |
| views with lower ring | - | **16 / 16** |

**Decision.**  Relative to the pre-set control **g=0.91**, the three criteria
jointly pass: the redistribution lowers the absolute ring leakage (-35.2%,
16/16 views), holds the core integral (aggregate 0.457 -> 0.480) and improves
the frozen-object foreground PSNR (+0.40 dB, 16/16 views) while reducing the
mean bias (+20.9% -> +11.7%).  The candidate is not the best on every single
metric - the unscaled ellipse has a higher core ratio (0.502) - so the claim
is the joint core-preserving ring reduction plus the object-shading gain, not
that each metric is a historical best.  The "close to the shell floor"
statement is also wrong: 0.00385 is the signed mean E[P-Y] while 0.00337 is
the one-sided floor E[(S-Y)_+].  With the same linear-luminance, mask and
pixel aggregation, the candidate's positive excess is
(MAE + signed)/2 = (0.00959 + 0.00385)/2 = **0.00672**, about twice the shell
floor; the MEAN bias narrowed while the MAE barely changed because the
under-predicted pixels changed too.  The next step is the pre-registered
**Head object training / formal endpoint** after locking the rule and
rebuilding with all 180 training views, evaluated on the 20 sealed test views
against the complete NeRF.  No object training and no test view is used in
this round; Teapot endpoints remain 27.3344 / 27.7021 dB.

### 4.49 Head formal build from 180 views, entry verification, and training launch

**180-frame light build (rules re-estimated, no 164-frame parameters
reused).**

| stage | result / wall |
|---|---|
| lamp localisation | 180-view strict emitter: centre (-0.52917, 0.04549, 0.53972), depth 0.75723, 54 supporting views, all 4 groups, 1.71 px |
| ellipse geometry | a=0.03743, b=0.01451, phi=1.6415 rad (axis ratio 2.58); train IoU 0.551 vs disk 0.421; **3 min 49 s** |
| ellipse NNLS | 2,371,612 rays (12,693 lamp), emission mean 1.803, max 1174.6; **25.5 s solve / 1 min 22 s stage** |
| g interval | common interval [0.766, 1.128]; **g=0.95** (midpoint rule); 1 min 15 s |
| g-scaled light | local emission x0.95; 29 s |
| multiplier LP | m = [0,0,0.216,0,0,2,2,0,1.878,2,0,0,0]; training ring 1,135,360 -> **478,358 (-57.9%)**; core held in 0/180, +5.6% in 90, +17.8% in 270 |

Total build (excluding the reused localisation stage) about 12 min; the final
light has 4,618 Gaussians (4,605 shell + 13 local), boundary radius
0.02636, and `radius=1.5` in its meta so the pipeline builds the same index
as the validated query.

**Training-entry verification.**  The final light is loaded through the
pipeline and the GS query is patched with the validated ellipse boundary.
On 256 training background rays the entry `env.eval` matches the standalone
validated query to **max 8.9e-8 / mean 5.8e-11**; on 266,256 object-shading
paths to **max 4.9e-4 / mean 7.3e-9** (float32).  Outside the support
boundary, the wrapper's origin and direction gradients equal the shell-only
gradients exactly (max difference **0.0**), i.e. the local rows contribute no
value or gradient outside the ellipse.

**Training launch.**  Fresh 2,320-iteration run (2,000 pretrain + 320
Mitsuba updates), seed 42, `diffuse-12-relativemaxl1-hqq`, the same data and
protocol as the complete Head NeRF; GS environment: 4,618 Gaussians,
`max_depth=2`, `candidate_k=305`, chunk 8192; checkpoints every 10 steps;
in-training image/batch evals disabled.  Output:
`outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1`.  u160 is
used for recovery/resolution/timing; u320 is the endpoint.  The endpoint
evaluation is below; the references are the complete Head NeRF **34.9472 dB
novel / 29.7124 dB relight**.  Teapot endpoints remain 27.3344 / 27.7021 dB.

**Checkpoint policy (disk).**  The first launch filled D: (805 GB, 40 MB
free) after 1,390 checkpoints of 180 MB with `steps_per_save=10`; the failed
output directory was removed (24 GB free) and the run relaunched with
`save_only_latest_checkpoint=True` (one 180 MB checkpoint) plus a background
snapshot of the latest checkpoint when step 2160 (u160) appears.  The final
u320 checkpoint is saved by the trainer at the end.

**Endpoint against the complete Head NeRF.**  The endpoint uses the same
entry as training: a launcher re-applies the ellipse-boundary query before
the pipeline is built; the render log records `max_depth=2`,
`candidate_k 64 -> 305` (k_req 305, k_bin 388), chunk 8192 and the
4,618-Gaussian final light.  Novel views: the 20 sealed
test frames rendered by `render.py eval` at `--spp 256 --spp-per-batch 64
--primal_spp_mult 1 --denoise True` as linear EXRs, scored by
`experiments/exr_novel_metric.py` (official foreground metric,
`eval_use_mask=True`).  Relight: `eval.py` at the eval-config defaults
(effective 512 spp), `mock_zero_rotation True`, `pre_mult_mask False`,
`eval_mode all`, `load_mask True`, `eval_use_mask True`, on the official
`head_in_{lythwood,ballroom,cathedral_prerotate}` data and emitter XMLs.  The
relight scores were reproduced exactly a second time while dumping linear
floats for the figures (26.1600 / 27.6919 / 27.0384), so the numbers are
stable to the run.

**Relight (PSNR / SSIM / LPIPS).**

| environment | complete Head NeRF | GS u320 | difference |
|---|---:|---:|---:|
| lythwood | 29.1895 / 0.9155 / 0.1077 | 26.1600 / 0.9273 / 0.0977 | -3.0296 / +0.0118 / -0.0100 |
| ballroom | 30.5836 / 0.9241 / 0.1151 | 27.6919 / 0.9348 / 0.1024 | -2.8917 / +0.0107 / -0.0127 |
| cathedral_prerotate | 29.3639 / 0.9230 / 0.1239 | 27.0384 / 0.9290 / 0.1144 | -2.3255 / +0.0060 / -0.0095 |
| **mean** | **29.7124 / 0.9209 / 0.1156** | **26.9634 / 0.9304 / 0.1048** | **-2.7489 / +0.0095 / -0.0108** |

**Novel views, 20 frames (PSNR / SSIM / LPIPS).**

| arm | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|
| complete Head NeRF | **34.9472** | **0.9799** | **0.0330** |
| GS u320 | 31.2491 | 0.9788 | 0.0359 |
| difference | **-3.6981** | -0.0010 | +0.0029 |

Per frame (GS / NeRF PSNR, delta; SSIM and LPIPS means in the table above):
0009 38.63/37.71 (+0.91), 0019 36.82/35.53 (+1.29), 0029 29.01/30.56
(-1.55), 0039 27.18/36.44 (-9.26), 0049 27.24/31.75 (-4.51), 0059
27.12/30.21 (-3.08), 0069 34.74/38.40 (-3.66), 0079 25.05/33.03 (-7.99),
0089 32.23/38.35 (-6.12), 0099 32.82/36.76 (-3.93), 0109 25.58/32.11
(-6.54), 0119 31.66/36.61 (-4.95), 0129 29.41/34.91 (-5.49), 0139
33.92/36.26 (-2.34), 0149 26.50/33.56 (-7.06), 0159 32.91/34.27 (-1.36),
0169 30.89/32.47 (-1.58), 0179 35.04/38.06 (-3.02), 0189 32.45/35.76
(-3.31), 0198 35.77/36.20 (-0.43).  GS wins 2/20 frames; the largest losses
are the large smooth-skin close-ups (0039, 0079, 0149).

**What the gap is (post-hoc, zero-training diagnostics).**  SSIM is higher
and LPIPS lower than the complete NeRF on every relight environment while
PSNR is 2.3-3.0 dB lower, so the deficit is not structural image error.  A
single global photometric gain on the pooled foreground explains only
0.23 / 0.00 / 0.11 dB of linear MSE in the three environments (the best gains
are 0.948 / 0.998 / 1.028; the NeRF arm would itself gain 0.78 / 0.66 / 0.58
dB from its own best gain), so the GS deficit is spatially structured rather
than a global base/light scale.  An earlier whole-volume albedo-band
comparison mixed different SDF surface bands and is superseded by the
surface-sampled decomposition of §4.50: at each arm's own hit points the GS
albedo is darker (mean 0.51 / 0.28 / 0.23 vs 0.56 / 0.33 / 0.27) with a
similar relative spread, and the skin grain visible in the relight figure is
present in the observation and in both arms, not GS-specific.  On novel views
the background is the GS light itself and reproduces the staircase at the
shell's Gaussian-blob scale.

**Wall clock.**  Light construction: ellipse 3 min 49 s + NNLS 1 min 22 s + g
interval 1 min 15 s + g-scaled 29 s + LP 24 s = **7 min 19 s** of measured
stages (the strict localisation is reused from §4.40); the final light file
was finalised 21 min after the split metadata was written, the interval
including the LP finalisation/checks.  Trainer: **18 h 52 min 40 s**
(2,000-step shared pretrain 3 min 52 s + 320 Mitsuba updates 18 h 48 min
41 s), single GPU.  Endpoint evaluation: novel render 37 min 33 s + scoring
1 min 35 s + relight 2 min 34 s + figure float dumps 4 min 44 s.  Measured
compute from the build stages through the endpoint evaluation is about
**19 h 48 min**; the elapsed wall from the first build artefact (2026-11-23
18:21:37) to the last evaluation artefact (2026-11-24 15:02:45) is
**20 h 41 min**, idle gaps included.  The complete Head NeRF run's training
wall is not recorded in this project, so no speed comparison is claimed for
Head.

**Geometry.**  The Head dataset ships no GT mesh, so Chamfer is not
computable and no substitute metric is reported.  The only mesh-based
geometry number for this light pipeline remains Teapot (§4.2: GS 3.116e-3
mean_abs / 1.693e-5 mean_sq vs NeRF 2.967e-3 / 1.581e-5, +5.0% / +7.1%).

**Reading.**  With the light built only from the 180 training views and the
full 320-update object schedule, the Head GS endpoint reaches **31.2491 dB**
novel and **26.9634 dB** relight against the complete NeRF's 34.9472 /
29.7124 - a **-3.70 dB** novel and **-2.75 dB** relight PSNR gap, larger than
Teapot's -2.00 / -1.77 dB.  SSIM/LPIPS do not show the same deficit (relight
SSIM +0.0095, LPIPS -0.0108 relative to NeRF; novel within 0.001 SSIM and
0.003 LPIPS), and the diagnostic above attributes the PSNR loss to
scene-structured material/light error rather than a global scale.  On this
scene the training-images-only GS light, after full object optimisation, does
not match the NeRF emitter on PSNR; Teapot remains the positive endpoint
(27.3344 relight / 27.7021 novel vs 29.0995 / 29.7005).

### 4.50 Head endpoint material / geometry decomposition (zero training)

**Question and pre-registered design.**  The Head endpoint is 2.75 dB behind
on the three-environment relight mean (26.9634 vs 29.7124; SSIM higher and
LPIPS lower on all three environments); the full 20-frame lythwood gap is
3.030 dB (26.1600 vs 29.1895), and the four diagnostic views used here are
2.443 dB behind.  This round asks where the remaining difference sits:
material (albedo) or geometry/visibility.  No
training and no chandelier change; the formal 20-frame scores above remain
the endpoint.  Cameras were fixed before the run: relight
`head_in_lythwood` frames 0000, 0006, 0012, 0018 - the exact relight
condition, not the sealed novel set.  Environment:
`scenes/emitters/lythwood/scene.xml`, identical for both arms.  Sampling
identical: 256 spp, spp_per_batch 256, box filter; original material seeds
0/1 and constant albedo seeds 2/3 (disjoint seed pairs, so shared patterns
are not correlated sampler noise).  Neutral albedo: 0.5 in all channels for
both arms.  Masks: GT foreground; interior = distance > 12 px from the
silhouette, contour = 0-8 px.

The albedo is read at each arm's own hit points through the scene's own
gridvolume texture lookup.  A manual trilinear lookup on the raw 256^3 array
was checked and is wrong (it returns the uncoloured 0.45 background); the
Mitsuba texture evaluation returns the skin-coloured surface albedo.  The
earlier whole-volume band statistic of §4.49 mixed different SDF surface
bands and is not used here.

**Per-camera statistics (interior; relative high-pass hp/mean at sigma 8).**

| arm | cam | albedo mean RGB | albedo rel. std RGB | orig HP | const HP | const/orig | seed corr | r(orig, albedo) | r(orig, const) | r(orig, normal) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GS | 0000 | 0.508/0.284/0.225 | 0.164/0.180/0.198 | 0.162 | 0.133 | 0.82 | 0.81 | 0.43 | 0.67 | 0.33 |
| GS | 0006 | 0.468/0.286/0.225 | 0.095/0.185/0.239 | 0.100 | 0.086 | 0.86 | 0.66 | 0.35 | 0.45 | 0.15 |
| GS | 0012 | 0.531/0.304/0.242 | 0.173/0.215/0.256 | 0.143 | 0.119 | 0.83 | 0.78 | 0.43 | 0.63 | 0.39 |
| GS | 0018 | 0.519/0.288/0.229 | 0.180/0.205/0.227 | 0.153 | 0.124 | 0.81 | 0.81 | 0.50 | 0.67 | 0.30 |
| NeRF | 0000 | 0.561/0.327/0.265 | 0.170/0.186/0.197 | 0.162 | 0.140 | 0.86 | 0.81 | 0.41 | 0.69 | 0.28 |
| NeRF | 0006 | 0.532/0.338/0.280 | 0.103/0.126/0.154 | 0.093 | 0.085 | 0.91 | 0.62 | 0.35 | 0.39 | 0.09 |
| NeRF | 0012 | 0.579/0.340/0.277 | 0.155/0.184/0.198 | 0.134 | 0.124 | 0.92 | 0.76 | 0.37 | 0.66 | 0.34 |
| NeRF | 0018 | 0.572/0.331/0.268 | 0.175/0.196/0.206 | 0.150 | 0.129 | 0.86 | 0.80 | 0.49 | 0.67 | 0.25 |

The contour band behaves differently and is reported separately: its seed
correlation is 0.97-0.99, r(original, constant material) is 0.93-0.99, and
r(original, albedo) is -0.25 to +0.01.  The silhouette/edge band is
geometry-dominated as expected (the material does not carry its pattern), so
the material question is read on the interior band.  The albedo relative
spread is similar in both arms (0.10-0.26 vs 0.10-0.21); the GS albedo is
darker in every channel.  The constant material lowers the relative
high-pass by only 8-19% (const/orig 0.81-0.92), and the render high-pass
correlates with the albedo at 0.35-0.50 - the albedo contributes, but does
not dominate.

**Observation and controls.**

* The observation itself carries the grain: GT high-pass 0.044 / 0.021 /
  0.035 / 0.045 on the four cameras, and r(GT, prediction high-pass) is
  0.77-0.83 (GS) and 0.68-0.78 (NeRF) on three cameras, 0.38/0.42 on 0006.
  Both arms over-texture relative to the observation: GS high-pass amplitude
  is 1.16-1.75x the GT, NeRF 1.33-1.97x; on all four cameras the GS
  amplitude is closer to the GT than the NeRF one.  The earlier reading that
  only the GS arm carries the grain is withdrawn.
* Uniform-light control (constant environment 1.0, neutral albedo): the
  fixed pattern drops to this run's sampling noise - high-pass 0.051-0.060
  against seed noise 0.065-0.068, seed correlation 0.10-0.21, r(uniform,
  lythwood constant render) 0.03-0.29, r(uniform, normal) 0.00-0.18.  This
  supports "the pattern depends on directional illumination".  For an
  unoccluded diffuse point the uniform-light integral is nearly invariant to
  normal orientation, so the control excludes visibility-driven patterns at
  this scale, but it does not exclude normal-orientation, directional
  occlusion, or their interaction under lythwood.
* Cross-arm differences (interior, full band): |d orig| 0.19-0.29,
  |d constant render| 0.10-0.12, |d albedo| 0.19-0.23; mean SDF normal
  difference 9.1-9.8 deg (p90 16.9-18.6 deg).  The render difference
  correlates with the albedo difference (r 0.33-0.62) and not with the
  normal-difference magnitude (r -0.02 to 0.12).  The constant-render
  difference (same neutral material, same light) is comparable in size but
  is not normal-aligned.

**Official-metric material/shading swap (inconclusive).**  The first-order
reconstruction S = (albedo / 0.5) x (constant-albedo render) was scored with
the endpoint metric on the same four cameras:

| candidate | 0000 | 0006 | 0012 | 0018 | mean |
|---|---:|---:|---:|---:|---:|
| GS, actual | 27.385 | 23.831 | 25.617 | 27.223 | 26.014 |
| NeRF, actual | 27.899 | 28.788 | 28.739 | 28.400 | 28.457 |
| GS synthesis | 25.715 | 23.271 | 24.871 | 25.912 | 24.942 |
| NeRF synthesis | 22.656 | 23.461 | 23.979 | 23.431 | 23.382 |
| GS material on NeRF shading | 24.593 | 22.630 | 23.690 | 24.659 | 23.893 |
| NeRF material on GS shading | 22.279 | 22.982 | 23.635 | 23.070 | 22.992 |

The four-camera gap is -2.443 dB (26.014 vs 28.457).  This is a four-view
diagnostic value, not the endpoint: the full 20-frame lythwood gap is
-3.030 dB and the three-environment mean is -2.749 dB, so the mechanism
reading below is limited to these four cameras.  The syntheses are 1.1 dB
(GS) and 5.1 dB (NeRF) below the true renders, so the first-order
factorization is too coarse for a material/shading swap: the swap difference
(0.9 dB) is smaller than the synthesis bias and the bias is strongly
arm-dependent.  This test is reported as inconclusive and is not used for the
decision; §4.51 replaces it with a native-renderer surface-albedo swap that
preserves shading, occlusion and indirect light.

**Verdict against the pre-registered rules.**

* The first branch (albedo patches visible; constant material removes them)
  is only partially met: the albedo maps do carry visible patches in both
  arms and correlate with the render high-pass (0.35-0.50), but the constant
  material removes only 8-19% of the relative high-pass, not most of it.
* The second branch's trigger (patches persist under constant material and
  across seeds) is met, so its prescribed checks were run: SDF normal maps
  and a visibility control.  The visibility check is negative (the
  uniform-light render has no fixed pattern above the seed-noise floor) and
  the normal evidence is weak (r(original, normal) 0.09-0.39; the cross-arm
  render difference is uncorrelated with |dn|, r ~ 0).  A normal-orientation
  effect under the directional lythwood map is not fully excluded by these
  observables, but it has no positive evidence.
* The persistent pattern is the lythwood environment's high-frequency
  shading, shared by both arms and present in the observation (r 0.68-0.83
  on three cameras).  It is not a GS-specific material artifact and does not
  account for the -2.75 dB.
* The GS-specific part of the difference aligns with the albedo (darker
  surface albedo, r 0.33-0.62) rather than with geometry (r ~ 0).  The
  decomposition therefore does **not** support a geometry-optimisation
  round; if the material side is pursued, it should be a controlled
  material/base-colour study rather than another SDF or light sweep.  The
  decomposition cannot yet prove that the albedo difference drives the
  -2.75 dB.  §4.51 follows up with a native-renderer albedo swap and does
  confirm the material axis on the same four cameras.

### 4.51 Head endpoint: native-renderer surface-albedo swap (zero training)

**Design.**  The §4.50 first-order swap failed because it ignored the
shading dependence on albedo.  This round swaps the *surface reflectance
grid* inside the native Mitsuba integrator and lets the renderer recompute
all shading, occlusion, indirect light and pixel integration.  Fixed: the
four lythwood diagnostic cameras (0000/0006/0012/0018), the lythwood XML,
256 spp, spp_per_batch 256, box filter, seeds 0/1 - identical to §4.50.

The transfer builds a 256^3 reflectance volume on the receiving arm's own
geometry: every voxel with |sdf| < 0.02 is projected onto the source arm's
zero level set by Newton steps along the source SDF gradient, and the source
albedo is sampled there.  The grid mapping was calibrated against the
scene's own gridvolume lookup (world -> (z*256-0.5, y*256-0.5, x*256-0.5);
the calibrated lookup matches the Mitsuba SDF at the surface to 5.1e-6, while
the naive (x,y,z) lookup is wrong by 0.039).  The identity control sends each
arm's own albedo through the same transfer path.

**Correspondence (interior rendered surface points, per camera).**  All four
cameras: valid fraction 1.000; surface displacement median 0.83-0.95 x 1e-3
(p90 2.3-2.4 x 1e-3) in MI units, i.e. the two SDF surfaces are 2-4 voxels
apart; normal angle mean 9.9-11.1 deg (p90 18.6-21.0 deg); contour band the
same within 1.5 deg and 0.9 x 1e-3 median displacement.  Band-voxel transfer coverage is 99.9% (GS identity),
94.0% (GS geometry <- NeRF albedo), 100.0% (NeRF identity) and 99.3% (NeRF
geometry <- GS albedo); invalid band voxels keep the receiving arm's albedo
and lie below the visible surface.

**Official endpoint metric on the four cameras (seed-mean renders).**

| candidate | 0000 | 0006 | 0012 | 0018 | mean |
|---|---:|---:|---:|---:|---:|
| GS actual | 27.385 | 23.831 | 25.617 | 27.223 | 26.014 |
| GS identity | 27.476 | 23.847 | 25.711 | 27.338 | 26.093 |
| GS geometry + NeRF albedo | 27.201 | 28.073 | 28.516 | 27.868 | **27.914** |
| NeRF actual | 27.899 | 28.788 | 28.739 | 28.400 | 28.457 |
| NeRF identity | 28.024 | 28.910 | 28.904 | 28.562 | 28.600 |
| NeRF geometry + GS albedo | 25.639 | 23.180 | 24.335 | 25.567 | **24.680** |

Identity closure: +0.079 dB (GS, range +0.016..+0.115) and +0.144 dB (NeRF,
+0.123..+0.165) versus the actual renders; SSIM/LPIPS are unchanged within
0.005/0.004.  The transfer path is therefore faithful, and the small positive
bias is a smoothing effect much smaller than the cross effects.

Swaps: GS geometry with NeRF albedo gains **+1.901 dB** (3/4 views improve;
the two largest deficits, 0006 and 0012, gain +4.242 and +2.899 and nearly
reach the NeRF arm), while NeRF geometry with GS albedo loses **-3.776 dB**
(4/4 views degrade).  On these four cameras the material swap recovers 1.90
of the 2.44 dB gap (78%); after this material swap the GS geometry is still
0.543 dB behind the NeRF arm.

**Interior vs contour (common per-arm exposure, sRGB masked PSNR).**

| arm | band | actual | identity | cross |
|---|---|---:|---:|---:|
| GS | interior | 26.121 | 26.213 | **27.930** |
| GS | contour | 23.637 | 23.650 | **25.158** |
| NeRF | interior | 29.562 | 29.740 | **25.370** |
| NeRF | contour | 23.058 | 23.089 | **21.371** |

The forward swap gains +1.81 dB in the interior and +1.52 dB on the contour;
the reverse loses -4.19 / -1.69 dB.  SSIM/LPIPS move slightly the other way
(GS 0.899 -> 0.880 SSIM, 0.110 -> 0.121 LPIPS under the NeRF albedo; NeRF
0.885 -> 0.879, 0.118 -> 0.126 under the GS albedo): the material difference
is primarily photometric, consistent with the endpoint's PSNR-vs-SSIM/LPIPS
pattern.

**Reading and decision.**  Both pre-registered directions hold: the GS
geometry improves toward GT in the majority of views when given the NeRF
albedo, and the NeRF geometry degrades in all views when given the GS albedo.
The base colour/material axis is therefore the primary carrier of the Head
relight gap on these four views, and a next method budget on "how the
capture light enters base-colour recovery" is justified.  The allocation is
not additive: the reverse loss (-3.78 dB) is twice the forward gain
(+1.90 dB), and the GS albedo is 1.33 dB worse on the NeRF geometry than on
its own, so material and geometry/shading are co-adapted; after this material
swap 0.543 dB remains on these four cameras, and this round does not
attribute it.
The formal Head endpoint is unchanged: **26.9634 dB relight, 31.2491 dB
novel**; this swap is a mechanism diagnostic on four cameras, not a new
score.

### 4.52 Teapot: late-stage base-colour loss change (pre-registration)

**Motivation.**  The §4.51 native swap shows the material axis carries 1.90
of the 2.44 dB on the four Head cameras.  §4.37 already showed that the
configured relative loss prefers a base/light direction that differs from the
co-relight benefit direction.  This round changes only the objective used by
the base-colour update in the last resolution stage and asks whether that
improves the formal relight score without losing novel views or speed.

**Fork and arms.**  Both arms resume from **step-2250 (u250)** of the Teapot
GS endpoint run - the last saved checkpoint before the u255 resolution
upsample - with the same light, query parameters, ray counts, camera order,
sampling, seed and remaining 70-update schedule.  Arm A keeps the configured
loss.  Arm B starts at u255 (final 256^3 stage) to drive the
`principled-bsdf.base_color.volume.data` parameters with an **sRGB squared
error on the training GT foreground** instead of the configured
relative-max-L1; every other parameter (SDF, roughness, any other material
term) keeps the original loss, and the regularizer is unchanged.  The render
of each training step is reused; the base-colour gradient is matched once at
the first active update (u255) to the original base-colour gradient norm,
s = ||g_original|| / ||g_srgb||, and then held fixed.  The scale is logged.

**Locked criteria.**  Primary: three-environment relight mean **> 27.3344
dB**.  Novel views must hold the baseline **27.7021 dB**.  Report per-
environment and per-frame paired differences; the formal 20 test views are
scored only at the endpoint.  If the candidate improves only the fit to the
capture light and loses under relight, it is stopped.  Both arms' tail wall
clocks are measured; totals add the shared prefix, light build and each tail.
The rule migrates to Head only if the same-condition quality gain exceeds
run-to-run variability.

**Results (one paired run, locked criteria applied).**

| quantity | GS baseline (u320) | arm A (same fork, original loss) | arm B (base-colour sRGB) |
|---|---:|---:|---:|
| novel PSNR / SSIM / LPIPS | 27.7021 / 0.9815 / 0.0240 | 27.5456 / 0.9806 / 0.0252 | 24.4933 / 0.9614 / 0.0416 |
| novel delta vs baseline | - | -0.1565 / -0.0010 / +0.0013 | **-3.2088 / -0.0201 / +0.0177** |
| novel frames improved | - | 7/20 | **0/20** (range -0.94 .. -5.17 dB) |
| relight lythwood | 27.1927 / 0.9665 / 0.0495 | 27.3529 / 0.9675 / 0.0494 | 23.7606 / 0.9288 / 0.0907 |
| relight ballroom | 27.3826 / 0.9669 / 0.0604 | 27.5711 / 0.9668 / 0.0608 | 24.1852 / 0.9270 / 0.0974 |
| relight cathedral_prerotate | 27.4278 / 0.9655 / 0.0641 | 27.4642 / 0.9648 / 0.0647 | 23.6198 / 0.9233 / 0.1083 |
| **relight mean** | **27.3343 / 0.9663 / 0.0580** | **27.4627 / 0.9664 / 0.0583** | **23.8552 / 0.9264 / 0.0988** |
| relight delta vs baseline | - | +0.1284 (per env +0.160 / +0.189 / +0.036) | **-3.4791** (per env -3.432 / -3.197 / -3.808) |
| paired B - A | - | - | **-3.0524 novel / -3.6075 relight** |

**The fork control.**  The same-fork control A does not bit-reproduce the
baseline: it is -0.16 dB on novel and +0.13 dB on relight, so resuming at
u250 does not replay the original data/sampler stream exactly.  This is a
single continuation comparison, not a measured fluctuation range: the
difference observed at this fork is -0.16 dB novel and +0.13 dB relight.  All
B-A differences below are an order of magnitude larger.

**The candidate fails the locked criteria decisively.**  Arm B loses 3.21 dB
novel (0/20 frames improve) and 3.48 dB relight (all three environments lose
3.2-3.8 dB); SSIM and LPIPS also degrade.  The base-colour sRGB objective did
not improve the capture-light fit while losing under relight - it degraded
both tasks.  The final base-colour volume explains the failure: its
high-frequency RMS in the surface band (|sdf| < 0.02, 256^3) is **0.0276**
in B versus **0.0154** in A and **0.0152** in the baseline, while the band
mean and standard deviation are nearly unchanged (B 0.672/0.642/0.378 vs A
0.664/0.634/0.372).  The sRGB MSE with the single gradient scale matched at
u255 (5.8991) drove a granular, over-fitted base colour; the novel image
shows the teapot surface visibly roughened.  This is not a global colour
shift: the foreground mean ratio to GT is 1.008 in B versus 0.992 in A.

**Time.**  Tails (u250 -> u320): A **7 h 09 min 10 s**, B **9 h 57 min 38 s**
(+2 h 48 min, +39%) for the double backward.  The baseline's recorded full
run is 45,003 s (12.50 h) with an original u250->u320 tail of 7 h 24 min
55 s, so the shared prefix (light + pretrain + u0->u250) is about 5.1 h.
Adding it: A about 12.2 h, B about 15.0 h, against the baseline 12.50 h and
the complete NeRF 14.29 h.  The candidate therefore loses both quality and
the speed margin.

**Decision.**  The pre-registered primary criterion (relight > 27.3344) and
the novel hold (>= 27.7021) both fail; the candidate is stopped and is **not**
migrated to Head.  The effect is far outside the +/-0.2 dB fork scatter, so
this is a real negative for this loss replacement, not noise.  If the sRGB
direction is revisited, it needs a different step/scale treatment or an
explicit smoothness/retention constraint on the base colour; no such run is
made in this round.

### 4.53 Teapot: mean-preserving 1-voxel base-colour smoothing (pre-registration)

**Question.**  §4.52 showed that the failed sRGB candidate B produced a
granular base colour (high-frequency RMS 0.0276 vs A 0.0154).  Does the
*original-loss* endpoint A itself lose score to fine base-colour texture?
This is a zero-training post-processing test, one pair only.

**A0.**  §4.52 arm A, `step-2319` (original loss).  Reference scores:
relight **27.4627 dB**, novel **27.5456 dB**; the historical GS baseline
27.3344 / 27.7021 is listed separately, and every paired difference below is
against A0.

**A1.**  Only the base-colour volume changes.  With the surface band
|sdf| < 1/256 (one voxel) and a band-normalised 3x3x3 (one-voxel) box
average `a_low`, set `a' = a_low + 0.5 (a - a_low)` on the band; restore the
per-channel band mean; no out-of-band default colour enters the average.
SDF, normals, roughness and the GS emitter are untouched.  One setting only.

**Locked evaluation.**  Internal capture-light views: mi-train indices
0000/0045/0090/0135, the model's own GS capture light, 64 spp, seed 0,
foreground sRGB PSNR and MAE against the training observation.  Then the
official 20 novel frames and the three relight environments, with the same
cameras, spp and protocol as the A0 endpoint; these frames have been reported
before and are used only as a one-time diagnostic - the smoothing strength is
not selected from them (only one setting exists).  Record the base-colour
processing time.  Accept A1 as a low-cost endpoint post-processing only if
the relight gains consistently and the capture-light novel views hold; if the
images only look flatter without a PSNR gain, or one task gains while the
other clearly loses, end the base-colour smoothing branch.

**Results (one locked setting, paired same-checkpoint renders).**

| quantity | A0 | A1 | A1 - A0 |
|---|---:|---:|---:|
| internal capture-light views, PSNR (0000/0045/0090/0135) | 26.729 / 28.794 / 23.644 / 28.840 | 26.768 / 28.792 / 23.908 / 28.848 | +0.039 / -0.003 / +0.265 / +0.009 |
| internal capture-light mean PSNR / MAE | 27.0017 / 0.02942 | 27.0792 / 0.02924 | **+0.0774 / -0.00018** (3/4 views) |
| novel PSNR / SSIM / LPIPS | 27.5456 / 0.9806 / 0.0252 | 27.5864 / 0.9807 / 0.0257 | **+0.0408 / +0.0001 / +0.0004** (15/20 frames) |
| relight lythwood | 27.3529 / 0.9675 / 0.0494 | 27.3871 / 0.9681 / 0.0490 | +0.0342 / +0.0006 / -0.0004 |
| relight ballroom | 27.5711 / 0.9668 / 0.0608 | 27.5853 / 0.9687 / 0.0590 | +0.0142 / +0.0019 / -0.0018 |
| relight cathedral_prerotate | 27.4642 / 0.9648 / 0.0647 | 27.4863 / 0.9663 / 0.0634 | +0.0221 / +0.0015 / -0.0013 |
| **relight mean** | **27.4627 / 0.9664 / 0.0583** | **27.4862 / 0.9677 / 0.0571** | **+0.0235 / +0.0013 / -0.0011** |

Base-colour processing: 1.88 s on CPU, no GPU, no training; band std
0.0927 / 0.0929 / 0.1146 -> 0.0841 / 0.0848 / 0.1094 and high-frequency RMS
0.02705 -> 0.01717, band mean preserved to < 5e-4, no clipping, no
out-of-band voxel in the average.

**Reading and decision.**  A1 raises the paired scores slightly and
consistently: relight gains in all three environments (+0.014 .. +0.034 dB,
mean +0.0235), novel improves in 15/20 frames (+0.0408 dB), the internal
capture-light views hold (+0.0774 dB mean, MAE -0.00018), relight SSIM
+0.0013 and LPIPS -0.0011; only novel LPIPS is marginally worse (+0.0004).
By the pre-registered rule this is the accept branch: the mean-preserving
1-voxel base-colour smoothing is a valid **low-cost endpoint post-process**
(1.88 s CPU) and there is no reason to spend a training round re-learning a
0.02-0.04 dB effect.  The honest caveat is that the gain is an order of
magnitude below the difference observed at the §4.52 fork (-0.16 / +0.13 dB);
the evidence is paired (same checkpoint, same cameras and seeds), but the
practical score change is marginal and the error map shows only a small
relief.  Relative to the paired control A0 it does narrow the NeRF gap
slightly: relight 1.6368 -> 1.6133 dB and novel 2.1549 -> 2.1141 dB (about
1.4% / 1.9%), leaving gaps of -1.61 dB relight (27.4862 vs 29.0995) and
-2.11 dB novel (27.5864 vs 29.7005); against the historical GS baseline
27.3344 / 27.7021 the A1 values are +0.152 relight and -0.116 novel, with
the novel deficit inherited from the A0 fork.  The base-colour smoothing
branch is closed here; it is recorded as a free post-process, not as a
training method.

### 4.54 Teapot: does the current near-lamp light carry correctable shading-relevant spatial error? (pre-registration)

**Background.**  The Head bounded near-lamp rule (finite support, in-plane
fit, per-Gaussian multipliers) improved the lamp core, outer ring and frozen
object foreground there.  Teapot has seven located lamp points, a complete GS
endpoint and a measured time baseline.  Before porting the rule, this round
audits the current Teapot light (4,608 shell Gaussians + **51 near-lamp
Gaussians**, `results/teapot_light_estimate_s16/snap_2000.pt`).

**Fixed split.**  Of the 180 training views, the 20 official test frames
(0009, 0019, ..., 0189, 0198) are untouched.  Within each rotation group
(0/90/180/270) the training frames are sorted by file index and the four
frames at 0-based positions 4, 15, 26 and 37 are the internal validation set
(16 frames); the other 164 are the build set.  The same split is used for
every measurement.

**Measurements on the validation frames.**
1. Light query at the background camera rays (the GS environment is what the
   camera sees there): predicted background radiance versus the training
   observation.  Lamp core = background luminance > 20 (the light-selection
   threshold); outer ring = a 15 px dilation of the core minus the core,
   background only.  Report the per-channel core integral ratio
   (predicted/observed), the ring ratio, the ring/core ratio, and the
   background mean ratio, per frame and per rotation group.
2. Near-lamp geometry context: the 51 selected Gaussians' construction
   reprojection statistics (median 2.2 px, p90 30.2 px, 61.6% within 5 px).
3. Frozen object: render the validation frames with the historical Teapot
   GS endpoint (step-2319) and its GS light, 64 spp, seed 0; foreground sRGB
   PSNR and MAE against the observation.

**Locked decision.**  The port proceeds only if the bias is stable: the core
ratio < 0.9 and the ring ratio > 1.25 in at least three of the four rotation
groups (at least two valid frames per group).  Otherwise the migration stops
here.  If it proceeds, one candidate only: keep the background shell, ray
budget and solver; apply the Head finite-boundary/in-plane fit rule only to
lamps with sufficient multi-view contour support; solve the original and new
rules on the same build subset; record build wall clock and the normal
training-entry query step time.  Object optimisation is entered only if the
frozen-object internal foreground PSNR and MAE both improve and the measured
step time preserves the Teapot speed margin; relight is then decided by the
re-learned material and geometry under the external XML environments.

**Audit results (fixed split, 16 validation frames).**

| rotation group | valid frames | core ratio (pred/obs) | ring ratio (pred/obs) | frozen fg PSNR / MAE |
|---|---:|---:|---:|---:|
| 0 | 2/4 | 0.574 | 8.07 | 27.628 / 0.02676 |
| 90 | 2/4 | 0.679 | 9.34 | 26.798 / 0.02853 |
| 180 | 3/4 | 0.631 | 4.92 | 27.373 / 0.02949 |
| 270 | 4/4 | 0.393 | 3.50 | 28.293 / 0.02689 |
| **all** | **11/16** | **0.543** | **5.78** | **27.649 / 0.02787** |

The current 51-near-Gaussian light is blurred in exactly the audited sense:
the lamp core carries about half the observed radiance and the outer ring
3-9x too much, in every rotation group.  The seven strict lamps have 28-64
build-view support; their construction reprojection has median 2.2 px but p90
30.2 px.  The pre-registered bias criterion is met in all four groups, so the
candidate was built.

**Candidate (one setting).**  The 4,557 background shell is kept; each of the
seven strict lamps is replaced by a 3x3 grid of local Gaussians on its
lamp-facing plane (radius 0.032-0.037 room units from the observed blob,
sigma 0.45 r, opacity 1), 63 local + 4,557 shell = 4,620 Gaussians.  Both the
original and the bounded rules are solved on the same 164 build views with
the same 2,507,584 rays (184,327 lamp; all lamp pixels weight 1, 1/16 of the
other background per 64x64 block, weight 16) and the same FISTA-20000 solver
and ridge.  Build wall **100.1 s** for the bounded rule versus **92.4 s** for
the original rule on the same subset (solve 75.5 / 69.1 s).  The no-boundary
fit gives local emission mean 98.0 / max 582 (shell mean 0.54): the solver
concentrates the lamp radiance in the narrow local Gaussians.

**Frozen forward on the validation frames (original-build control vs
bounded candidate; 64 spp, seed 0).**

| quantity | original-build control | bounded candidate | change |
|---|---:|---:|---:|
| core ratio mean | 0.536 | 0.586 | +0.050 |
| ring ratio mean | 5.77 | **3.45** | **-40%** |
| frozen fg PSNR (11 valid) | **27.598** | 26.878 | **-0.72** |
| frozen fg MAE (11 valid) | **0.02801** | 0.02974 | **+6.2%** |
| frozen fg PSNR (all 16) | **27.344** | 26.475 | **-0.87** |

Per frame, the ring improves on 10 of the 11 measurable frames and is
unchanged on one (0028 4.36 -> 1.88, 0066 14.25 -> 6.63, 0104 3.15 -> 1.35,
0191 7.54 -> 3.20; 0154 0.96 -> 0.96); the core improves on 8, degrades on 2
and is unchanged on 1.  The frozen foreground PSNR degrades on **all 16
frames** (0004 26.54 -> 26.50, 0016 27.40 -> 26.70, 0028 28.65 -> 27.33, 0041
27.16 -> 26.03, 0054 25.70 -> 24.29, 0091 27.16 -> 25.41, 0104 28.72 ->
27.70, 0166 29.00 -> 27.90, ...).  The full 16-frame foreground range is
**-0.044 .. -1.744 dB**, mean **-0.869 dB**, 0/16 frames improve.  The
control itself reproduces the historical light (core 0.536 vs 0.543, ring
5.77 vs 5.78, fg 27.60 vs 27.65), so the comparison is clean.

The five frames **without a measurable lamp core** lose more foreground PSNR
than the eleven lamp-visible frames: their mean is **-1.20 dB** (0016 -0.70,
0041 -1.13, 0054 -1.41, 0091 -1.75, 0141 -0.99) versus **-0.72 dB** on the
lamp frames (equal-weight per-frame means; the 16-frame mean is -0.87 dB).
When the camera cannot see a measurable lamp spot at all, the object shading
still degrades, so the foreground loss is not merely a lamp-image artefact.
Note also that both arms re-solved the *whole* light radiance with the same
NNLS (the shell geometry is shared, but its radiance is refitted), so the
foreground loss cannot yet be assigned solely to the 63 added near Gaussians.

**Method boundary.**  The candidate that was validly implemented and tested
is exactly "seven lamps, each with a 3x3 grid of local Gaussians, no explicit
boundary, radiance refitted on the build views".  The Head rule's finite
boundary did not pass implementation verification, and the gain / per-row
redistribution steps were not part of the valid candidate.  The simplified
migration is therefore closed; the *complete* Head method on Teapot remains
untested.  (The explicit-boundary variant zeroed too many local entries -
only 0.3% of selected locals landed inside their lamp disk under the light's
internal frame - and produced a broken light: 0004 core ratio 0.012, ring
2.44, foreground 21.5 dB.  It is recorded but not used.)

**Training-entry timing and the speed boundary.**  One update (u320 -> u321)
on the A0 checkpoint with the bounded light at the normal entry (no boundary
wrapper) took **7 min 45 s**, against the A0 baseline **6 min 49 s** at the
same 256^3 resolution: **+56 s, about +13.7%**.  Even if all of the last 64
steps carried the same +56 s, the total added time would be about **60 min**,
which is still less than the **107 min** difference between the two historical
complete runs.  The evidence therefore supports a clear final-stage slowdown
risk, not the claim that the whole-run speed advantage has already
disappeared.  Both arms used the same FISTA-20000 build for comparability;
the deployed Teapot light uses 2,000 iterations, so cold-start build times
must be listed separately in any future comparison.

**Decision.**  The candidate is a genuine lamp-image improvement (the outer
ring is 40% closer to the observation and the core marginally better), but it
degrades the frozen foreground PSNR and MAE on every validation frame; under
the locked quality gate this is the "only the camera-visible lamp spot
improves" case.  The result is recorded as a lamp-image improvement and **no
object optimisation is entered**.  The simplified migration (3x3 local
Gaussians, no boundary, refitted radiance) is closed; the complete Head rule
on Teapot is untested.  The audit remains a valid finding - the current
Teapot near light's core/ring bias is real and measurable - and the branch is
closed here without a GPU night.  The next step is the foreground-error
decomposition of §4.55 (near-lamp versus refitted shell), which decides
whether a shell-frozen local-lamp variant is worth building.

### 4.55 Teapot: direct-diffuse proxy for the near-lamp and shell changes (full-error attribution pending)

**Design.**  For the original-build control light and the bounded candidate,
on eight validation frames (the five without a measurable lamp core:
0016/0041/0054/0091/0141; and three lamp views: 0004/0028/0066), the same
foreground surface points (every third mask pixel) and the same fixed
64-direction cosine-hemisphere set are used.  Each arm is evaluated with its
own transmittance; the GS query contribution is accumulated separately for
the near group (the control's 51 near Gaussians; the candidate's 63 local
Gaussians) and the shell.  The diffuse direct prediction is
albedo x mean(L) over the cosine directions; a full 64 spp render of the same
frames is saved and compared with the near+shell change to check closure.
This decomposes the **pixel error change**, not an incident-energy share.

**Group results (luminance, paired candidate - control).**

| group | frames | px | error change | near change | shell change | corr(err,near) | corr(err,shell) | sign agree near/shell | closure corr / slope |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no measurable lamp | 5 | 54,715 | **-0.0820** | **+0.4429** | **-0.5249** | -0.028 | **0.487** | 0.27 / **0.79** | 0.273 / 0.530 |
| lamp visible | 3 | 32,456 | -0.0042 | +0.0351 | -0.0393 | 0.183 | 0.297 | 0.65 / 0.96 | 0.052 / 0.021 |
| all | 8 | 87,171 | -0.0531 | +0.2911 | -0.3441 | -0.084 | 0.497 | 0.41 / 0.86 | 0.235 / 0.343 |

Per frame (error / near / shell means; closure corr):

| frame | group | error | near | shell | closure corr |
|---|---|---:|---:|---:|---:|
| 0016 | nolamp | -0.0237 | +0.2681 | -0.2918 | 0.23 |
| 0041 | nolamp | -0.0657 | +0.3463 | -0.4119 | 0.26 |
| 0054 | nolamp | -0.0978 | +0.5070 | -0.6048 | 0.25 |
| 0091 | nolamp | -0.1750 | +0.7656 | -0.9406 | 0.20 |
| 0141 | nolamp | -0.0498 | +0.3269 | -0.3767 | 0.25 |
| 0004 | lamp | -0.0094 | +0.0747 | -0.0841 | 0.24 |
| 0028 | lamp | -0.0001 | +0.0006 | -0.0007 | 0.02 |
| 0066 | lamp | -0.0013 | +0.0181 | -0.0194 | -0.09 |

**Reading.**  In every measured group the near-lamp change is **positive**
(the candidate's local Gaussians brighten the object at the shading
directions: +0.44 luminance on the no-lamp frames) and the shell change is
**negative and larger** (-0.52); the net effect darkens the object.  The
error change follows the shell much more closely than the near term: the
correlations are 0.49 (no-lamp) / 0.30 (lamp) for the shell versus -0.03 /
0.18 for the near, and the per-pixel sign agreement is 0.79 / 0.96 for the
shell versus 0.27 / 0.65 for the near.

This is **not** an attribution of the formal foreground error.  Three limits
apply.  (1) The tabulated error change equals near+shell by construction
(+0.4429 - 0.5249 = -0.0820 on the no-lamp group); even when read as the
difference of the two arms' signed residuals, the observation cancels in
(P_B - Y) - (P_A - Y).  It shows that the proxy prediction darkened, not
whether that moved pixels toward or away from GT.  (2) The proxy-vs-render
correlation is only 0.273 (no-lamp) / 0.052 (lamp), so the shell term's
higher correlation with the proxy sum does not independently establish that
it dominates the formal PSNR change.  (3) Each arm uses its own
transmittance: even with the same shell geometry, the changed near-lamp
positions, opacities and depth ordering can change the weight the shell
receives, so the "shell change" mixes the shell emission change with the
shell's assigned weight change.  The proxy points to the shell emission as
worth a direct test; the formal attribution is pending §4.56.

**Decision.**  The proxy makes "freeze the original shell radiance and
estimate only the local near lamps" the worth-testing candidate, but does not
yet establish it.  The direct test is §4.56: swap only the 4,557 shell
emissions back to the original-rule values and render.  The lamp-face
geometry version tested here remains closed; "the light the object actually
receives" is the primary gate for future light candidates.  No object
training is opened now, and no Gaussians are added merely to improve the lamp
spot's appearance.

### 4.56 Teapot: zero-fit shell-radiance swap

**Design.**  Keep the candidate's 63 local near lamps (geometry, opacity,
emission), the shared shell geometry, opacity, ordering and the query
configuration; replace only the 4,557 shell emissions by the original-rule
control values from the same 164-view fit.  The row mapping was verified
before saving: the shell centers, scales, quats and opacities are identical
(max abs difference 0.0), the swapped shell emission matches the original to
0.0, and the local emissions are unchanged (max abs difference 0.0).  Same
frozen object, same 16 validation frames, same render entry and paired seed;
the new row is compared with the original control (27.344 all / 27.598
valid) and the candidate (26.475 / 26.878).

**Forward rows.**

| light | core ratio | ring ratio | fg PSNR (11 valid) | fg PSNR (all 16) | fg MAE (11 valid) | fg MAE (all 16) |
|---|---:|---:|---:|---:|---:|---:|
| original control | 0.536 | 5.771 | 27.598 | 27.344 | 0.02801 | 0.02780 |
| candidate (local lamps + candidate shell) | 0.586 | 3.448 | 26.878 | 26.475 | 0.02974 | 0.03048 |
| **shell swap (local lamps + original shell)** | 0.584 | **3.164** | **28.013** | **27.401** | **0.02733** | 0.02854 |

Per-frame foreground PSNR delta of the shell swap versus the original:
0004 -0.17, 0016 -0.63, 0028 +0.75, 0041 -0.16, 0054 -0.56, 0066 +0.31,
0078 +0.41, 0091 **-2.51**, 0104 +0.51, 0116 **+1.18**, 0128 +0.62, 0141
+0.21, 0154 +0.92, 0166 +0.09, 0178 -0.11, 0191 +0.06.  Group means: the 11
lamp-visible frames **+0.415 dB**, the 5 frames without a measurable lamp
**-0.731 dB** (0016 -0.63, 0041 -0.16, 0054 -0.56, 0091 -2.51, 0141 +0.21),
the 16-frame mean **+0.057 dB**.

**Per-pixel squared error vs GT** (8-frame subset, every third mask pixel,
linear radiance; from the §4.55 render dumps):

| group | original | candidate | shell swap | swap - original | swap - candidate |
|---|---:|---:|---:|---:|---:|
| no measurable lamp (5) | 0.09908 | 0.15178 | 0.18415 | **+0.08507** | +0.03236 |
| lamp visible (3) | 0.39179 | 0.47348 | 0.47738 | +0.08560 | +0.00390 |
| all 8 | 0.20806 | 0.27156 | 0.29333 | +0.08526 | +0.02177 |

**Reading.**  The direct shell swap restores the **formal foreground metric**:
the 11-frame PSNR rises from the candidate's 26.878 to 28.013 (above the
original's 27.598), the 16-frame PSNR from 26.475 to **27.401** (above the
original's 27.344), the valid-frame MAE improves to 0.02733 (better than the
original's 0.02801), and the ring ratio improves further to **3.164** (the
original 5.771).  This is the strongest evidence yet that the foreground loss
of the candidate was carried mainly by the **refitted shell emission**, and
that the near lamps and the shell improvement can coexist.

The readout is not uniformly positive, and the caveats are specific: (1) the
5 frames without a measurable lamp remain **-0.731 dB** below the original
(0091 alone -2.51 dB), and the all-16 MAE is slightly worse (0.02854 vs
0.02780); (2) on the 8-frame linear per-pixel squared error the shell swap is
worse than both the original (+0.085) and the candidate (+0.022), even though
the sRGB official metric improves - the two spaces weight the bright and dark
pixels differently, and no single number closes the budget; (3) the swap is a
direct exchange on one light pair, not a re-fit.

**Decision.**  The pre-registered condition is met on the formal foreground
metric (the 16-frame PSNR is restored above 27.344 and the ring improvement is
retained), so the shell-freeze direction is supported.  The residual is
concentrated in the 5 no-lamp views and in the linear per-pixel error; those
are where the **near-lamp emission** currently fitted under the candidate's
shell is not right for the frozen shell.  The next step justified by this
result is a **zero-object-training near-lamp re-estimation with the original
shell frozen** (one light fit, like the 100 s build), not object training and
not more Gaussians for the lamp appearance.  If that re-fit cannot remove the
no-lamp residual, the branch closes.  The result judges only this direct
exchange; it does not negate other near-lamp re-estimation methods.

### 4.57 Teapot: frozen-shell near-lamp re-estimation

**Design.**  Freeze the original-rule shell (the §4.56 values) and the
candidate's full geometry (shell + 63 local Gaussians).  On the same 164 build
views, the same 2,507,584 rays and weights, the query is evaluated with the
full geometry - the near lamps' opacity, occlusion and order preserved - but
with the near emission set to zero, giving the frozen-shell background
prediction b.  The near weights (beta x alpha) are accumulated and the
non-negative least squares Y - b = sum_j w_j e_j, e_j >= 0, is solved with the
same FISTA and ridge per channel; negative residuals are kept, and the
non-negativity is on the near emission only.

**Fit result.**  The refitted near emission is essentially identical to the
candidate's: mean 98.033 vs 98.026, max 581.95 vs 581.94, mean absolute
difference 0.020, max 0.217 (about 0.02% of the values).  The near-lamp
emission is insensitive to which shell is used, because the lamp pixels are
dominated by the near lamps and the frozen shell's contribution b at those
rays is small.  Build wall: the near refit **25.6 s**; the deployable
two-stage path (original shell **92.4 s** + near refit **25.6 s**) is
**117.9 s**.  The §4.56 products are reused but the shell cost is not
deducted.

**Forward rows (same frozen object, 16 validation frames, paired seed).**

| light | core ratio | ring ratio | fg PSNR (11 valid) | fg PSNR (all 16) | fg MAE (11 valid) | fg MAE (all 16) |
|---|---:|---:|---:|---:|---:|---:|
| original rule | 0.536 | 5.771 | 27.598 | 27.344 | 0.02801 | 0.02780 |
| direct shell swap (§4.56) | 0.584 | 3.164 | 28.013 | 27.401 | 0.02733 | 0.02854 |
| **frozen-shell near refit** | 0.584 | 3.164 | 28.013 | 27.401 | 0.02733 | 0.02854 |

The refit row is numerically the swap row: the 16-frame foreground PSNR is
27.401 vs the original 27.344 (+0.057), the 11 valid frames +0.415, the 5
no-lamp frames **-0.731** (0016 -0.63, 0041 -0.16, 0054 -0.56, 0091 -2.51,
0141 +0.21), the ring 3.164 vs 5.771.

**The two metrics agree on the 8-frame subset.**  On exactly the 8 frames
that have the linear dumps, the equal-weight mean PSNR change is
(5 x -0.731 + 3 x 0.296) / 8 = **-0.346 dB**, and the linear render MSE vs GT
rises from 0.20806 to 0.29330 (linear MAE 0.12834 -> 0.16858).  Both say the
original is better.  The full-16 +0.057 comes from a different view
composition: on those 16 frames the mean PSNR is slightly up and the mean MAE
slightly worse (0.02854 vs 0.02780).  That is precisely why the total mean
cannot pass the candidate; the group split must be the gate.

**Reading and decision.**  The pre-registered hypothesis - that the near
lamps fitted under the candidate's shell are mismatched to the frozen shell
and a re-fit would recover the no-lamp views - is **not supported**: the
re-fit leaves the near emission and the light unchanged, and the no-lamp
group remains at -0.731 dB.  What is established is narrower and specific:
with this representation and the same background pixels as the fitting
target, re-estimating the emission yields almost no new solution.  The
remaining difference belongs to the **intervention of replacing the whole
local lamp representation** (51 -> 63 Gaussians changes the near lamps'
positions, footprint and emission distribution, and the shell's effective
weight through transmittance and ordering); it cannot be attributed to the
geometry alone.  Per the locked rule, the branch **closes**: the overall
gain relies on the lamp views (+0.296/+0.415) offsetting the no-lamp loss,
the 8-frame linear and sRGB errors both prefer the original, and no object
training is entered.  The 20 formal test views remain untouched.  The result
judges this version only; it does not negate other near-lamp representations.
The next step changes the light-construction **signal**, not the
representation: keep the 51-Gaussian geometry and query scale, and select a
near-lamp emission candidate directly against the object's training shading
paths plus the training background (§4.58).

### 4.58 Teapot: near-lamp emission direction from the object's training shading paths (pre-registration)

**Signal change, representation unchanged.**  Keep the original-rule light:
the 4,557 shell, the 51 near Gaussians, their geometry, ordering and the
query scale are fixed.  The only variables are per-Gaussian near-emission
multipliers m_j, |m_j - 1| <= 0.1 (small changes).

**Training foreground paths.**  For a fixed subset of the 164 build views,
at the object mask pixels (fixed stride), the actual SDF surface points and
the same fixed 64-direction cosine set are used; the albedo is the frozen
object's base colour; the light query is split into the 51 near Gaussians and
the shell, each with its own transmittance.  The direct diffuse prediction is
albedo x mean(L), and the observation is the training image.  This gives, per
foreground pixel, the linear coefficients c_j (the near contribution per unit
multiplier) and the shell prediction.

**Training background constraints.**  On the same 164 build views, the same
1/16 background + all-lamp sampling (a fixed subset), the near coefficients
and the shell prediction are accumulated separately for the lamp core
(observed luminance > 20), the outer ring (15 px dilation minus core) and the
ordinary background.

**Selection (one candidate, no iteration).**  A small quadratic programme on
the linearised SSE around m = 1: minimise the foreground SSE change subject
to each of the three background-class SSEs not increasing, with
|m_j - 1| <= 0.1.  No validation frame is used; only the build views.

**Validation.**  The resulting light is rendered with the formal entry, the
same frozen object, the same 16 internal validation frames and paired seed.
Report the foreground PSNR/MAE separately for the 11 lamp-visible and the 5
no-lamp frames, the lamp core and ring, and note that the geometry/query
scale is unchanged (so the speed is preserved).

**Locked decision.**  If the training-side QP finds no non-zero direction, or
the internal validation does not hold both groups, the feasibility check
stops and no object optimisation is entered.  If both groups hold and the
core/ring do not worsen, the direction is a candidate for object
optimisation; the 20 formal test views remain untouched until then.

**Data and selection.**  16 build views (4 per rotation group, spread over
the build frames); the object foreground at **72,047** surface-path samples
(every 8th mask pixel, the 64 fixed cosine directions, the frozen endpoint's
base colour); the background at **239,079** rays: the core **14,284**, the
ring **1,878**, the ordinary background **222,917**.  The normalised
linearised QP converged: all 51 multipliers themselves are non-zero (they lie
in [0.9, 1.1]); **48 of them deviate from 1** (33 up, 15 down), |m-1| mean
0.088, max 0.1 (at the caps).  The **direct proxy** improves: the foreground
SSE 16,324.9 -> 15,917.0 (**-2.50%**), the core SSE 3.822e7 -> 3.779e7
(**-1.14%**), the ring and ordinary classes unchanged.

**Internal validation (formal entry, 16 frames, frozen object).**

| light | core ratio | ring ratio | fg PSNR (11 valid) | fg PSNR (all 16) | fg MAE (11 valid) | fg MAE (all 16) |
|---|---:|---:|---:|---:|---:|---:|
| original rule | 0.536 | 5.771 | 27.598 | 27.344 | 0.02801 | 0.02780 |
| near-direction (51 multipliers) | 0.517 | 5.990 | 27.575 | 27.291 | 0.02806 | 0.02798 |

Per-frame foreground deltas are all negative except one small positive:
0004 -0.03, 0016 -0.12, 0028 -0.03, 0041 -0.08, 0054 -0.12, 0066 +0.01,
0078 -0.04, 0091 -0.19, 0104 -0.02, 0116 -0.00, 0128 -0.04, 0141 -0.07,
0154 -0.06, 0166 -0.01, 0178 -0.04, 0191 -0.00.  The 11 lamp-visible frames are
**-0.023 dB** by the endpoint values (27.575 - 27.598; the final value should
use the unrounded per-frame paired differences), the 5 no-lamp frames
**-0.117 dB**, and the 16-frame mean **-0.053 dB**.  The 8-frame linear
errors also worsen: render MSE 0.20806 -> 0.21219, linear MAE 0.12834 ->
0.13064 (no-lamp MSE 0.09908 -> 0.10316).

**Decision.**  The both-groups gate fails (both slightly worse), the ring is
worse (5.990 vs 5.771) and the core is worse (0.517 vs 0.536), while the
linear error also rises.  What is established is narrower: **this direction
fails the real-render internal validation**.  Between the training selection
and the validation, the views, the foreground shading algorithm and the
scoring all change; in particular the training-side core SSE decreased while
the validation-side camera-visible core ratio worsened.  The present results
cannot separate the proxy error, the view transfer and the metric weighting.
The feasibility check therefore **stops**; no object optimisation is entered,
no new Gaussians are added, and the original 51-Gaussian light remains the
Teapot choice.  The 20 formal test views stay untouched.  The next compute
should answer one question: **on the same training pixels where the direction
was selected, does the real renderer also judge it better?**  If the native
training SSE already worsens, the next version should change the foreground
shading signal; if it improves, the direction is real at the training pixels
and the failure is a view/metric transfer problem.  Teapot still needs about
1.77 dB relight and 2.00 dB novel against the complete NeRF; the speed
reference is the 1 h 47 min difference between the two historical complete
runs.  The value of §4.58 is that the frozen object blocked a long run that
lacked a quality basis; the next candidate must first show a real-render
foreground gain while holding both internal groups.

### 4.59 Teapot: native-render check of the §4.58 direction on the training pixels (pre-registration)

**Question.**  On the same 16 training cameras, the same foreground pixels and
weights and the same linear SSE that were used to select the §4.58 direction,
does the **real renderer** also judge the near-direction light better than the
original?

**Protocol.**  Reuse the saved original-rule light and the §4.58
near-direction light; the same frozen endpoint object; the same 16 build
views and the same every-8th-mask-pixel foreground (the SDF-hit pixels); a
native 64 spp render with the same seed for both lights; the linear
luminance SSE against the training observation, per view and pooled; the
paired comparison.  No re-fit of the 51 multipliers; the 20 formal test views
are not touched.

**Locked reading.**  If the native training SSE improves, the direction is
real at the training pixels and the failure on the validation frames is a
view/metric transfer problem (the next question is why it does not transfer).
If the native training SSE already worsens, the direct-diffuse proxy selected
the direction wrongly, and the next version must change the foreground
shading signal.  Either result stops before object training.

**Results.**  On the same 72,047 training foreground pixels (the same 16
build views, the same 64 spp / seed 0), the pooled linear luminance SSE
against the training observation is **5,065.44** for the original-rule light
and **5,111.49** for the near-direction light: **+46.05, +0.91%**.  The near
direction lowers the native SSE on only **3 of 16** views (0002 -2.95%, 0046
-15.34%, 0182 -1.04%) and raises it on the other 13 (+0.19% to +6.86%).

**Decision.**  The native training SSE already worsens on the very pixels
used for selection, so the direct-diffuse proxy selected the direction
wrongly; the validation failure is not merely a view/metric transfer effect.
Per the locked reading, the next version must change the **foreground
shading signal** (put the real renderer, or a substantially better object
shading model, into the selection loop).  No object training is entered; the
original 51-Gaussian light remains the Teapot choice; the 20 formal test
views are untouched.  The §4.58 candidate stays rejected, and the gate for
any future training candidate is unchanged: a real-render foreground gain
while both internal groups hold.

### 4.60 Teapot: mid-training native foreground correction on u160

**Setup.**  The u160 checkpoint (step-2159), its 51-Gaussian light
(`snap_2000.pt`, near emission mean 39.744) and the background shell are
fixed; the 16 build views rendered at **256^2** (the mid-correction render
resolution; the u160 training grid was 128^3), the formal Mitsuba integrator
and the training query settings (`max_depth 2`, candidate 297, chunk 8192);
the foreground loss is the linear luminance SSE on the object mask at 16 spp.

**Native gradient and paired finite difference.**  The foreground-SSE
gradient w.r.t. the 51 near SH rows (via `GSOp.LIGHT_GRAD`) has near-SH norm
**0.003377**; the original 16-view loss mean is **0.18871**.  Along the
normalised descent direction with a near-emission step of 1% (Delta sh =
17.43): loss(+) **0.18440**, loss(-) **0.19336**, central difference
**-0.00448**; the linear prediction is **-0.00368** (the script's printed
value had an extra sign flip; the corrected comparison uses -0.00368).  The
sign agrees; the actual magnitude is **1.22x** the linear prediction, and this
single-step amplitude difference cannot yet be attributed to curvature.  The
direction is verified.  One candidate
at the same step lowers the training foreground SSE by **2.29%** (0.18871 ->
0.18440).

**Internal validation** (the same u160 object, the 16 held-out frames, an
independent render seed 1, 64 spp):

| light | core ratio | ring ratio | fg PSNR (11 valid) | fg PSNR (all 16) | fg MAE (11 valid) | fg MAE (all 16) |
|---|---:|---:|---:|---:|---:|---:|
| original | 0.5430 | 5.7792 | 25.5091 | 25.1640 | 0.0338 | 0.0343 |
| mid-correction candidate | 0.5432 | 5.7701 | 25.5145 | 25.1718 | 0.0338 | 0.0343 |

Per-frame foreground deltas are positive on **16/16** frames (+0.000 to
+0.020 dB).  Group means: the 11 lamp-visible frames **+0.0054 dB**, the 5
no-lamp frames **+0.0131 dB**, the 16-frame mean **+0.0078 dB**; the MAE is
slightly better (-2.3e-5 mean, -4.3e-5 no-lamp).  The core and ring are
essentially unchanged (ring slightly better).

**Wall clock.**  The whole check (gradient over 16 views + paired finite
difference + candidate) took **158 s** at 256^2 / 16 spp; the deployable
correction (gradient + one step) is estimated at about half but has not been
measured separately (§4.61 measures it).  The validation renders are
diagnostic (2 x ~318 s), not part of the deployment cost.

**Reading.**  The mid-training correction is **real and both-groups
positive**: the direction passes the native finite difference, lowers the
training SSE by 2.29%, and improves the held-out foreground on every frame
with an independent seed, holding both the lamp-visible and no-lamp groups
while the core/ring stay put.  The magnitude is small at this 1% step
(+0.0078 dB held-out), so whether to spend the u160 -> u320 continuation on
it is a budget decision: the mid-object evidence says the correction is
valid, not that its final effect is large.  The final acceptance remains a
same-fork u320 comparison (relight, novel, total wall) against the original
trajectory; Teapot still needs 1.77 dB relight / 2.00 dB novel, with the
107-minute historical speed margin.  No object training is started here and
the 20 formal test views remain untouched.

### 4.61 Teapot: fixed-direction step selection on u160

**Direction.**  The §4.60 near-lamp update over the 51 near SH rows, recovered
from the saved original and candidate lights as (candidate - original) /
17.4272, and held fixed.  The scalar alpha multiplies the whole direction.

**Allowed range and constraints (locked before the run).**  alpha is the
near-emission RMS fraction, alpha in [0.0025, 0.10]; the emission must stay
non-negative (e = 0.5 + C0 sh; any e_j < 0 rejects the alpha).  The selection
uses only the 16 build training views rendered natively at 256^2 (the
mid-correction render resolution), seed 0, 16 spp: the foreground linear
luminance SSE, and the lamp-core (>20) and 15 px ring SSE from the same
renders; the core and ring SSE must not increase relative to the original.

**Selection and validation.**  One candidate at the feasible alpha with the
smallest foreground SSE.  The same 16 internal validation frames are rendered
at two paired seeds (1 and 2), original versus candidate; the foreground
PSNR/MAE are reported for the 11 lamp-visible and 5 no-lamp groups separately,
with the lamp core and ring.

**Budget line.**  Continue only if the internal foreground mean improves by at
least **+0.10 dB** under both seeds, both groups hold, and the core/ring do
not degrade.  +0.10 dB is the compute-tradeoff criterion (not a significance
claim): below it, the near-lamp correction line is closed; above it, a short
same-fork u160 paired continuation is warranted.  The wall clock of gradient
plus step selection is measured.

**Direction recovery.**  From the two saved lights, (candidate - original) /
17.4272 over the 51 near rows has norm **1.0000**; 48 of the 51 rows are
non-zero (three rows have exactly zero gradient and are unchanged) and the
4,557 shell rows are identical.  A diagnostic recomputation of the 16-view
gradient (same seed) gives norm **0.003376749577** — the §4.60 value to all
printed digits — and cosine **1.000000** with the recovered direction.  The
`cos_with_recovered` field 2.544 written in `step.json` is invalid (a (51,3)
array multiplied against a (51,1,3) one broadcast to (51,51,3)) and is
superseded by the 1.000000 of `check.json`.

**Alpha grid** (16 build views, 256^2, seed 0, 16 spp; SSE means over views):

| alpha | Delta sh | fg SSE | Delta fg | core SSE | Delta core | ring SSE | Delta ring |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (original) | 0.000 | 0.188711 | - | 3716.587 | - | 108.602 | - |
| 0.0025 | 4.357 | 0.187601 | -0.59% | 3718.075 | +0.040% | 108.330 | -0.251% |
| 0.005 | 8.714 | 0.186512 | -1.17% | 3719.573 | +0.080% | 108.063 | -0.497% |
| 0.01 | 17.427 | 0.184395 | -2.29% | 3722.596 | +0.162% | 107.545 | -0.973% |
| 0.02 | 34.854 | 0.180409 | -4.40% | 3728.752 | +0.327% | 106.576 | -1.866% |
| 0.03 | 52.282 | 0.176752 | -6.34% | 3735.055 | +0.497% | 105.693 | -2.678% |
| 0.05 | 87.136 | 0.170427 | -9.69% | 3748.099 | +0.848% | 104.190 | -4.062% |
| 0.08 | 139.417 | 0.163408 | -13.41% | 3768.764 | +1.404% | 102.589 | -5.537% |
| 0.10 | 174.272 | 0.160524 | -14.94% | 3783.272 | +1.794% | 102.006 | -6.074% |

**Non-negativity.**  Under the locked rule (e = 0.5 + C0 sh), the original
light itself carries six near rows at **-6.0e-8** (float32 zero).  No alpha up
to 0.08 produces a row below that level; **alpha = 0.10** puts three rows at
0.5 + C0 sh = **-2.296** (clamped to 0) and is also infeasible.  The selection
script's in-code check tested the clamped emission and therefore did not flag
this; applying the locked rule as written rejects alpha = 0.10.  This does
not change the outcome.

**Selection.**  The core SSE rises at **every** alpha > 0, monotonically and
roughly linearly in alpha, while the ring SSE and the foreground SSE fall.
No alpha satisfies the locked non-increase on the core: `best_alpha` is empty,
**no candidate light is written and no validation renders were run**.  The
+0.10 dB budget line is not reached.

**Why the core binds** (diagnostic on the same views, alpha = 0 / 0.01).  At
the lamp core the observation mean is **83.90** and the render **32.37**
(0.386x); at the 15 px ring the observation is **2.50** and the render
**5.84** (2.34x).  The rendered near field is thus far too dark at the
lamp core and far too bright in the halo.  At alpha = 0.01 the core render
falls another 0.11% (SSE +0.162%, cross-checking the grid value 3722.596) and
the ring falls 0.74% (SSE -0.973%).  The core's baseline error (RMS ~61 on an
observed 84) dominates its SSE.  Alpha does **not** scale a uniform emission:
the fixed direction already changes the 48 near rows differently (at the
1% point the per-row emission change spans -2.36 to +0.40, near mean -0.175%);
along this one direction, larger steps move the core and the halo SSE in
opposite directions.

**The two core readings.**  The §4.60 core reading (0.5430 -> 0.5432) is the
predicted/observed integral ratio on the 16 internal validation frames; the
§4.61 reading (+0.162% at alpha = 0.01) is the per-pixel SSE on the 16 build
training frames.  Different frames and different aggregation; the two readings
hold at the same time and neither contradicts the other.

**Wall clock.**  Gradient over the 16 views (forward + backward): **85.6 s**
(recomputed 85.3 s); alpha grid (9 alpha x 16 forward renders): **207.7 s**;
whole process **298 s** at 256^2 / 16 spp.  Gradient plus step selection is
therefore about **293 s** measured, with the grid selection the larger part.

**Reading.**  The §4.60 direction is verified (cosine 1.000000 between the
recovered file direction and the recomputed gradient; the native foreground
decrease is separately verified by the render loss itself), and along it a
free positive scale moves the object foreground and the halo the right way at
every alpha, but every alpha > 0 makes the direct lamp core worse.  The
locked core/ring rule rejects all of them, so no candidate is submitted, no
candidate enters internal validation, the +0.10 dB budget line is not
evaluated, and the **near-lamp correction line is closed**.  What the evidence
supports is narrower than a statement about spatial corrections in general:
along this single fixed multi-Gaussian direction (which already changes 48
near rows differently), none of the tested steps holds the foreground, the
lamp core and the ring at once.  It does not judge whether other update
directions are feasible, and it does not establish that the lamp-face
geometry must change.  The 13.41% training-SSE decrease at alpha = 0.08 cannot
be converted into held-out PSNR or endpoint relight gain.  The asset worth
keeping is the native foreground gradient: about **86 s** for the 16-view
gradient, verified by the §4.60 paired finite difference.  The screening
result is accepted as the budget decision: **no u160 -> u320 continuation is
justified by these results**, and the next full training run is reserved for
a candidate that holds both the lamp-visible and no-measurable-lamp groups in
the internal real renders and shows a material quality gain.  No object
training is started; the original-rule light (51 near Gaussians) is retained,
and the u160 object, the u320 and Head endpoints and the 20 formal test views
are untouched.

### 4.62 Teapot: shell angular brightness and cross-pose base colour (step 1)

**Question.**  With the 51 near lamps frozen, can a cross-pose-shared
low-frequency angular brightness change to the 4,557 shell Gaussians let one
base colour explain the same teapot surface better under different
capture-light poses?  Motivation: §4.56 showed the frozen object's foreground
moves with the shell emission (16 frames, 26.475 -> 27.401 dB when only the
shell emission is swapped back), while the original rule is 27.344 dB, so the
sensitivity exists but there is no improvement yet; the Head native albedo
swap showed the learned base colour carries part of the relight gap.  A
relight gain can only be bought through a more accurate recovered material,
so the target is cross-pose base-colour agreement, not a better lamp-core fit.

**Round structure (three steps, one candidate).**
1. *Locate* (executed here): on the build training views, select ordinary
   foreground regions visible across rotation groups with reliable surface
   correspondence; with geometry and light fixed, measure per pose whether the
   observed residual wants the same region's base colour brighter or darker.
2. *One low-cost shell correction*: the 4,557 shell Gaussians get one set of
   cross-pose-shared low-frequency angular brightness coefficients; near
   lamps, shell geometry, Gaussian count and query configuration fixed; the
   shell mean brightness and per-row chroma preserved; the direction selected
   by the native foreground signal on the build views under the training
   background, lamp-core and ring constraints; the correction is written back
   into the existing emission coefficients, the original query path is kept,
   and the correction wall clock is measured.
3. *Internal validation*: fixed u160 object and base colour, no per-pose
   gains; original versus candidate on the 16 internal frames with two paired
   render seeds.  Budget line: **+0.10 dB** internal foreground mean with both
   the lamp-visible and no-measurable-lamp groups holding and the core/ring
   passing; pass -> a short same-fork u160 paired continuation.

Steps 2 and 3 are locked in a short pre-registration before step 2 runs
(step 2 is conditional on step 1).

**Step 1 locked design.**

* Frames: the 16 build training views (4 per rotation group), native Mitsuba
  integrator, u160 step-2159 object, the current light (`snap_2000.pt`,
  original rule), 256^2 (`camera_res_scale_factor 0.5`), 64 spp, seed 0.
* Correspondence: the pipeline rotates the emitter `to_world` and the sensor,
  not the SDF object, so world surface points are the same surface across
  frames.  Rays from the full 256^2 grid; SDF hit -> p and n.
* Reliable pixels: mask > 127; SDF hit (finite t > 0); interior (distance from
  the mask boundary > 4 px); depth-continuous (3x3 t range < 0.03 t);
  front-facing (n . -d > 0.3); both luminances > 1e-3; observed luminance
  below that frame's 98th foreground percentile (exclude highlights).
* Regions: azimuth 12 x elevation 4 bins about the mean reliable surface
  point (a fixed, data-derived centre); eligible with >= 2 rotation groups,
  >= 4 frames, >= 200 reliable pixels and >= 20 px in >= 3 frames.
* Per frame/region: w = median over pixels of ln(L_obs / L_render), reported
  as the requested factor exp(w) - 1, with the fractions of pixels above 1.05
  and below 0.95.
* Conflict: a region is conflicted if max w >= +0.10 and min w <= -0.10 across
  frames, with at least 2 frames on each side (w > +0.05 and w < -0.05) and
  both signs still present with |w| >= 0.05 after removing the single frame
  with the largest |w|.
* Decision: proceed to step 2 only if >= 4 eligible conflicted regions exist,
  each visible in >= 2 rotation groups, and no conflict is carried by a single
  frame; otherwise stop and keep the compute.  Group means are reported for
  reference but are not the decision (fine matching can cancel them).
* No light or object change in step 1; no validation or test frames; the wall
  clock is recorded.

**Step 1 result.**  96,270 reliable pixels over the 16 build views (6,000-5,000
per view); 37 of the 48 bins are eligible.  Four regions pass the locked
conflict rule; all four are seen in **all four** rotation groups and survive
removing their single largest-|w| frame:

| region | px | frames | groups | w max / min | group means (0/90/180/270) |
|---|---:|---:|---:|---:|---|
| az05 el01 | 3,627 | 12 | 4 | +0.203 / -0.127 | +0.038 / +0.017 / -0.097 / -0.004 |
| az05 el03 | 2,339 | 8 | 4 | +0.241 / -0.176 | -0.004 / +0.196 / -0.073 / -0.131 |
| az04 el03 | 2,639 | 7 | 4 | +0.154 / -0.123 | -0.026 / +0.136 / -0.004 / -0.057 |
| az11 el02 | 2,813 | 12 | 4 | +0.188 / -0.169 | -0.045 / -0.105 / +0.128 / +0.049 |

In w = ln(L_obs / L_render) the conflicts ask for **+15% to +24%** brighter
base colour under some poses and **-12% to -18%** darker under others on the
same surface patch.  Three of the four regions show a sign change between
rotation-group means (az05 el03: +0.196 at 90 vs -0.131 at 270; az11 el02:
+0.128 at 180 vs -0.105 at 90; az05 el01: -0.097 at 180 vs +0.038 at 0); the
fourth (az04 el03) is carried more by within-group frames.  The first reported
implementation of the step-1 gate therefore **passes**: proceed to step 2.

Caveat carried into step 2: the within-group per-frame spread is of the same
order as the cross-group spread in places (az11 el02, group 270 spans +0.188
to -0.115), so part of each region's variation is view-dependent and is not
addressable by a light-only change; the locked rule uses the region-level
cross-frame spread.  Whether the conflicts actually shrink is measured again
on the selected candidate (the step-1 metric re-run at 64 spp).  Step-1 wall
clock: 88 s (16 renders at 64 spp + SDF correspondence).

**Step 2 locked design (written before the run).**  Freeze the 51 near lamps,
the shell geometry, the Gaussian count and the query configuration.  The
4,557 shell rows receive one set of cross-pose-shared angular coefficients:

* basis: real spherical harmonics of the shell direction up to l = 2 (8
  non-constant functions), each shifted to **emission-weighted zero mean**
  (weights w_i = e_i . luminance, summed over RGB), so the shell's total
  emitted luminance is preserved exactly for any coefficients; the same
  scalar factor multiplies the three channels of each row (per-row chroma
  preserved); rows with e_i = 0 keep their original sh;
* direction: the native foreground gradient over the 16 build views (16 spp,
  seed 0; `GSOp.LIGHT_GRAD`), projected to the 8 coefficients and
  preconditioned by the emission-weighted basis Gram G (steepest descent per
  unit factor RMS, rho = sqrt(a^T G a)); the candidate factor field is
  f_i = 1 + B'_i a with a = -rho G^-1 g / sqrt(g^T G^-1 g);
* steps: rho in {0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15}; the
  emission must stay non-negative (f_i > 0);
* selection: on the same 16 build views (256^2, 16 spp, seed 0), the
  foreground luminance SSE with the **training background** (non-object
  outside the core/ring), **lamp core** (obs luminance >20) and **15 px ring**
  SSE; background, core and ring must not increase; one candidate at the
  feasible rho with the smallest foreground SSE;
* the correction is written into the existing SH emission coefficient
  (e_i' = e_i f_i -> sh'), the original query path is kept, and the wall clock
  of gradient + step selection is measured.  The step-1 conflict metric is
  re-run on the candidate at 64 spp as a mechanism check.  If no rho is
  feasible, the round stops here.

**Step 3 (locked gate).**  Original versus the step-2 candidate on the 16
internal frames, two paired render seeds (1 and 2), fixed u160 object and base
colour, no per-pose gains; the +0.10 dB internal foreground mean must hold
under both seeds with the 11 lamp-visible and 5 no-measurable-lamp groups
holding and the core/ring not degrading.  Pass -> a short same-fork u160
paired continuation; otherwise the round closes.

**Step 2 result.**  The shell basis is well conditioned (Gram condition 4.6;
4,557 shell rows, emission-weighted weight sum 2,599.7).  The 16-view native
foreground gradient took **121 s** (the same computation measured 85.6 s in
§4.61); its projection is dominated by the l = 1 terms and Y2,0.  Step grid
(16 build views, 256^2, 16 spp, seed 0; the rho = 0 row reproduces the §4.61
baseline exactly):

| rho | factor range | fg SSE | Delta fg | core SSE | Delta core | ring SSE | Delta ring | background SSE | Delta background |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.000-1.000 | 0.188711 | - | 3716.587 | - | 108.602 | - | 0.145799 | - |
| 0.0025 | 0.996-1.003 | 0.188672 | -0.02% | 3715.785 | -0.02% | 108.594 | -0.01% | 0.145459 | -0.23% |
| 0.005 | 0.991-1.007 | 0.188634 | -0.04% | 3714.984 | -0.04% | 108.585 | -0.02% | 0.145123 | -0.46% |
| 0.01 | 0.982-1.013 | 0.188561 | -0.08% | 3713.382 | -0.09% | 108.569 | -0.03% | 0.144461 | -0.92% |
| 0.02 | 0.964-1.027 | 0.188429 | -0.15% | 3710.181 | -0.17% | 108.536 | -0.06% | 0.143182 | -1.80% |
| 0.04 | 0.929-1.053 | 0.188219 | -0.26% | 3703.786 | -0.34% | 108.474 | -0.12% | 0.140799 | -3.43% |
| **0.08** | **0.857-1.106** | **0.188012** | **-0.37%** | **3691.033** | **-0.69%** | **108.357** | **-0.23%** | **0.136735** | **-6.22%** |
| 0.15 | 0.732-1.199 | 0.188340 | -0.20% | 3668.828 | -1.29% | 108.182 | -0.39% | 0.131875 | -9.55% |

The foreground minimum is at **rho = 0.08** (the training background, lamp
core and ring all improve monotonically; at rho = 0.15 the foreground turns
back up while the other three keep improving).  The candidate keeps the near
rows unchanged, preserves the shell's emitted luminance (ratio **1.0000**)
and has factor range 0.857-1.106; coefficients a = [0.134, 0.190, 0.003,
-0.001, 0.028, 0.072, 0.011, -0.048] (l = 1 y and z dominant, plus Y2,0).
Whole process 307 s (gradient 121 s + grid and setup ~186 s).  The correction
is stored in `teapot_light_shell62.pt` and the query path is unchanged.

**Step 2 mechanism check.**  The step-1 metric re-run at 64 spp with the
candidate gives the same 37 eligible regions and **still 4 conflicted**.  The
four regions' w spreads are 0.277 / 0.330 / 0.416 / 0.357 before and 0.264 /
0.335 / 0.389 / 0.398 after (mean 0.345 -> 0.346); across all 37 eligible
regions the mean spread goes 0.188 -> 0.199 (median 0.180 -> 0.189).  The
conflict set changes membership (az04 el03 drops out, az05 el02 enters) but
not its size.  **The shell correction does not reduce the cross-pose base
colour conflict**; its training gains are an average fit improvement (and a
6.2% background SSE reduction), not the mechanism this round targets.  Step 3
is still run as the pre-registered budget gate.

**Step 3 result (the internal validation fails).**  Original versus the
rho = 0.08 candidate on the 16 internal frames, two paired render seeds
(~316 s per run, fixed u160 object and base colour, 64 spp):

| seed | fg PSNR all | Delta all | Delta 11 lamp | Delta 5 no-lamp | frames better | fg PSNR valid | core | ring |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25.1640 -> 24.7232 | **-0.4409** | -0.6145 | -0.0588 | **1/16** | 25.5091 -> 24.8945 | 0.5430 -> 0.5440 | 5.7792 -> 5.7981 |
| 2 | 25.1448 -> 24.6975 | **-0.4473** | -0.6264 | -0.0532 | **1/16** | 25.5081 -> 24.8817 | 0.5430 -> 0.5440 | 5.7792 -> 5.7981 |

The foreground MAE (valid) rises 0.0338 -> 0.0375 and (all) 0.0343 -> 0.0370;
the core and ring change by +0.0010 and +0.0189 (within the 0.05 tolerance),
but the foreground loss is consistent across seeds and large (16 frames:
0004 -0.17, 0016 -0.03, 0028 -0.90, 0041 -0.09, 0054 0.00, 0066 -0.23, 0078
+0.24, 0091 -0.13, 0104 -0.76, 0116 -0.15, 0128 -0.62, 0141 -0.03, 0154
-0.76, 0166 -1.69, 0178 -0.82, 0191 -0.94 dB, seed 1).  Budget line:
**fail** (the +0.10 dB mean is not met under either seed; both groups are
negative; only the core/ring condition holds).

**Reading.**  The round closes.  A cross-pose-shared low-frequency shell
brightness correction, selected only on the native foreground of the 16 build
views, **does not survive the internal validation**: its small training gain
(-0.37% foreground SSE) does not transfer, and the held-out foreground falls
by 0.44 dB on every seed with 15/16 frames worse, while the training
background improves 6.2%.  The step-2 mechanism check had already shown the
target conflict unchanged, so the failure is consistent with the correction
acting as an average/background fit adjustment rather than a material
consistency fix.  The near-lamp rule and the shell are both retained as they
were; the u160 object, the u320 and Head endpoints and the 20 formal test
views are untouched; no object training is started.  The next training budget
still awaits a candidate that clears the two-group internal gate with a
material gain.

### 4.63 Head: fixed object, swapped capture light

**Question.**  On the Head endpoints, with the object (geometry + material)
frozen, does the GS capture light push the foreground prediction away from
the true observation relative to the NeRF capture light?  §4.51 showed a
native surface-albedo swap moves four-camera relight by about 1.90 dB; what is
missing is the upstream readout: on the **same object**, how the two lights
compare against the observation.  This decides whether the next method budget
goes to the object-illumination representation (emitter) or to how light and
material co-adapt in training.

**The 2 x 2 (one candidate reading, no training).**  Two complete Head
endpoints, each object frozen; each row swaps only the light:

| fixed Head object | native forward A | native forward B |
|---|---|---|
| GS-trained object | GS capture light | NeRF capture light |
| NeRF-trained object | GS capture light | NeRF capture light |

Implementation: the object is the SDF grid
(`SamplingIntegrator.sdf.data`) plus the reflectance volume
(`diffuse-bsdf.reflectance.volume.data`); the GS light is the GS environment
checkpoint `results/head_build_180/lp/head_redistributed.pt` (installed with
the pipeline's own `gs_env_checkpoint` path); the NeRF light is the NeRF
endpoint's field (`_model.*`).  Each object is rendered in **its own native
pipeline** (GS object: `head_staircase_v2_gs_bounded/sdf-nerfacto/v1`; NeRF
object: `head_staircase_v2/sdf-nerfacto/v3`), so no object is transplanted and
the SDF warp field is native.  Lights are swapped per cell:
GS object A = the GS pipeline as-is; GS object B = the GS pipeline built with
`gs_env_checkpoint=None` and the NeRF endpoint's model state
(`_model.*`, strict state-dict load) plus the `vmf.*` guiding params copied;
NeRF object A = the NeRF pipeline with `gs_env_checkpoint` set to the GS
light; NeRF object B = the NeRF pipeline as-is.  Both endpoint configs share
the same integrator/config (`diffuse-12-relativemaxl1-hqq`, `warponemis`,
principled mesh, 512^2), so the cells differ only in object and light.

**Cameras and metric.**  The 16 internal training-side frames (0-based
positions 4, 15, 26, 37 per rotation group, the protocol of the earlier
rounds): 0004, 0016, 0028, 0041, 0054, 0066, 0078, 0091, 0104, 0116, 0128,
0141, 0154, 0166, 0178, 0191.  Groups by the observation alone: a frame is
**lamp-visible** when its background has any pixel with linear luminance > 20
(8 frames: 0016, 0041, 0054, 0078, 0091, 0116, 0128, 0178; counts 51-465 px);
the other 8 frames have zero such pixels (0004, 0028, 0066, 0104, 0141, 0154,
0166, 0191).  Renders: native integrator, 512^2, 64 spp, two paired seeds
(1 and 2) for every cell; the same GT masks; the foreground sRGB PSNR/MAE of
the standard forward protocol, per frame and per group.  The comparison is
**within each row**, the same frame and seed across the two lights, so the
object, geometry, material and camera are identical in a pair.

**Entry verification (before reading the swap).**  (a) Light identity: on a
fixed set of 4,096 points/directions under a fixed frame rotation, the GS
light evaluated through the GS host and through the NeRF host must agree to
float32 (max relative deviation <= 1e-3), and the NeRF light through the
NeRF host and through the transplanted GS host must agree to the same
tolerance; a failure stops the round for a fix and is not a judgment on the
lights.  (b) The two native pairs (GS-GS, NeRF-NeRF) are the render-entry
controls; their foreground PSNR/MAE are reported.  The 20 sealed test views
are untouched; no training.

**Decision (locked).**  For each row, the paired delta is
Delta = mean over the 16 frames of (foreground PSNR under the NeRF light -
foreground PSNR under the GS light), computed per seed and reported as the
seed mean (the two seeds must agree in sign; the per-frame majority is
reported).

* If **both** rows have Delta >= **+0.10 dB** (and the 8-frame no-lamp group
  is not negative in either row), the GS light's object-illumination error is
  the dominant one: prioritize the emitter representation, with the NeRF
  light as the diagnostic reference.
* If **Delta(GS object) <= -0.10 dB and Delta(NeRF object) >= +0.10 dB** (each
  object more accurate under its own light), the next method budget goes to
  how light and material co-adapt during training; optimising the light on a
  single frozen object risks a solution tied to that object's current
  material.
* Otherwise (any |Delta| < 0.10 dB, or signs mixed across rows, including
  both rows preferring the GS light) the swap evidence is small or mixed:
  no new light design is supported and the full training budget is retained.

**Entry verification and implementation correction.**  The 4,096-query light
probe (12,288 radiance values; endpoint query settings `max_depth 2`,
`chunk 8192`, and for the GS light the §4.49 ellipse-boundary query) is
**bit-identical across hosts**: the GS light through the GS host (`gs_gs`)
and through the NeRF host (`nerf_gs`) gives max absolute / relative deviation
**0.0 / 0.0**; the NeRF light through the native NeRF host (`nerf_nerf`) and
through the GS host with the NeRF endpoint model state loaded (`gs_nerf`; 52
state-dict keys, no missing or extra) also gives **0.0 / 0.0**.  Probe
radiance means are 0.0929 (GS light, max 12.05) and 0.0781 (NeRF light, max
5.63).

The first four-cell run **did not apply the §4.49 ellipse-boundary query
patch** to the two GS-light cells; its GS-light renders are an implementation
failure (native `gs_gs` foreground 23.68 dB, GS-light deltas +6.5 / +11.3 dB)
and are superseded by the patched re-run below.  The NeRF-light cells are
unaffected (they never use the GS light).  The patch raises the native
`gs_gs` frame 0004 from 15.02 to 21.02 dB and the 16-frame native mean from
23.68 to 28.19 dB.

**Result (patched, endpoint query settings; 16 internal frames, 512^2,
64 spp, seeds 1 / 2).**

| cell | frozen object | light | fg PSNR seed 1 / 2 | fg MAE |
|---|---|---:|---:|---:|
| `gs_gs` | GS | GS | 28.19 / 28.18 | 0.0293 |
| `gs_nerf` | GS | NeRF | **30.17 / 30.17** | 0.0244 |
| `nerf_gs` | NeRF | GS | 27.27 / 27.26 | 0.0353 |
| `nerf_nerf` | NeRF | NeRF | **34.25 / 34.25** | 0.0141 |

Paired within row and seed (Delta = NeRF light - GS light):

| fixed object | Delta seed 1 | Delta seed 2 | 8 lamp frames | 8 no-lamp frames | frames better |
|---|---:|---:|---:|---:|---:|
| GS object | **+1.986** | **+1.985** | +0.813 | +3.159 | 12/16 |
| NeRF object | **+6.975** | **+6.990** | +5.366 | +8.584 | 16/16 |

Per-frame deltas (seed 1, dB): GS object 0004 +3.90, 0016 -0.38, 0028 +2.94,
0041 +2.95, 0054 +1.23, 0066 +4.39, 0078 +4.39, 0091 -1.51, 0104 +3.87, 0116
+1.24, 0128 -7.07, 0141 -1.22, 0154 +0.16, 0166 +6.46, 0178 +5.67, 0191
+4.77; NeRF object 0004 +11.57, 0016 +3.60, 0028 +11.74, 0041 +7.15, 0054
+6.64, 0066 +9.78, 0078 +6.30, 0091 +2.56, 0104 +6.14, 0116 +4.52, 0128
+2.80, 0141 +4.73, 0154 +4.77, 0166 +10.14, 0178 +9.36, 0191 +9.81.  Cell
wall: **975 s** with the patched GS light, **583 s** with the NeRF light
(16 frames x 2 seeds at 512^2 / 64 spp).

**Decision.**  Both rows prefer the NeRF light, with the two seeds agreeing to
0.005 dB and the no-lamp group positive in both rows: **category 1 of the
locked rule**.  The GS light's representation of the object's incident
illumination is the dominant error; the next method budget should target the
emitter representation, with the NeRF light as the diagnostic reference.  The
no-lamp frames (no measurable lamp) carry the same sign, so the difference is
in the illumination field, not in the lamp appearance.  The GS object does
favour its own light on 4/16 frames (0016 -0.38, 0091 -1.51, 0128 -7.07, 0141
-1.22 dB), a co-adaptation trace that does not change the row mean: under the
GS light both objects are confined to 27.3-28.2 dB, while under the NeRF light
they reach 30.2 and 34.3 dB.

**Reading.**  On the same frozen objects, the GS capture light pushes the
foreground prediction away from the observation much more than the NeRF light
does, for both materials and in both view groups; the effect is not a
single-object artefact.  The Head endpoints, the u320 object and the sealed
20 test views are untouched; no training is started.  The next round should
change the emitter's representation of the object-side illumination, with the
NeRF field as the reference, and will need its own pre-registered comparison.

### 4.64 Head: is the NeRF-light gain from lamp-face rays or the rest?

**Question.**  §4.63 showed both frozen Head objects are more accurate under
the NeRF capture light (Delta +1.99 / +6.98 dB; no-lamp group positive).  Is
that gain carried mainly by the query rays that pass through the locked 3D
lamp-face ellipse, or by the rest?  This decides whether the next emitter work
targets the near-lamp representation or the background illumination.

**Setup (reused from §4.63).**  The two frozen objects (GS-trained:
`head_staircase_v2_gs_bounded/sdf-nerfacto/v1`; NeRF-trained:
`head_staircase_v2/sdf-nerfacto/v3`), the 16 internal training-side frames,
the same masks, paired render seeds 1 and 2, 512^2, 64 spp, the endpoint query
settings (`max_depth 2`, chunk 8192) and the §4.49 ellipse-boundary GS-light
entry.  Each object's native host carries **both** lights: the GS host (GS
object) gets the NeRF endpoint model state transplanted (as in `gs_nerf`), and
the NeRF host gets the GS light via `gs_env_checkpoint`.

**Ray classification.**  A query ray is *lamp-face* when, from its actual
origin in the emitter's canonical GL frame (the frame the GS query and the
§4.49 patch use), it crosses the locked ellipse support: with the light meta
`boundary_center`, `boundary_u`, a = 0.03743, b = 0.01451, phi = 1.6415,
inside = (d.u > 0) and (t > 0) and (X/a)^2 + (Y/b)^2 <= 1, where
t = ((cen - o).u)/(d.u), x = o + t d, X = (x - cen).f1, Y = (x - cen).f2.
Every other ray is *rest*.

**Diagnostics per object.**  Two mixed lights:
* `lamp_nerf`: lamp-face rays -> NeRF query, rest -> GS query;
* `rest_nerf`: lamp-face rays -> GS query, rest -> NeRF query;
plus `base` (all GS) and `full` (all NeRF) through the same both-lights entry.
`base` and `full` are rendered for all 16 frames (to confirm the entry
reproduces the §4.63 cells) and saved as linear foreground radiance for the
additivity check; `lamp_nerf` and `rest_nerf` are rendered on all 16 frames x
2 seeds.

**Additivity check (before reading the shares).**  On the linear foreground
radiance of one frame per object (0004, seed 1), the per-pixel identity
L(lamp_nerf) + L(rest_nerf) = L(base) + L(full) must hold up to the sampler
noise measured from the seed pairs; if the residual exceeds that scale the
mixture implementation is wrong and the round stops without a reading.

**Readout.**  Per object, per seed, per group (8 lamp, 8 no-lamp, all 16):
the foreground PSNR of `base`, `full`, `lamp_nerf`, `rest_nerf`; the linear
foreground SSE reductions relative to `base`, Delta_A (lamp_nerf) and
Delta_B (rest_nerf), against Delta_full; the shares **s_A = Delta_A /
Delta_full** and **s_B = Delta_B / Delta_full** (additive in linear); the dB
recovery fractions r_A, r_B = (PSNR_X - PSNR_base)/(PSNR_full - PSNR_base) as
a descriptive companion (dB gains do not add).

**Decision (locked).**
* If **s_B >= 0.5 in both objects** (seed mean, all 16) and **s_B >= 0.5 in
  the no-lamp group of both**, the gain is mainly outside the current
  lamp-face support: the next design change targets the background
  illumination.
* If **s_A >= 0.5 in both objects** and in the no-lamp group of both, the
  gain is mainly inside the support: re-invest in the near-lamp
  representation.
* If the objects disagree (one with s_A >= 0.5, the other with s_B >= 0.5),
  the object dependence is kept as a method constraint and the reverse views
  (e.g., 0128) must be explained; no single priority is declared.
* Otherwise (shares near 50/50 or unstable across seeds) the round is
  ambiguous: no emitter design change is authorized; the training budget is
  retained.
* Caveat recorded: the split only locates the difference inside/outside the
  **current** ellipse; real lamp light outside the ellipse falls into "rest".

**Speed.**  The mixed-light wall at this protocol is measured and recorded;
the next candidate must report both the source of the illumination error and
its cost at the actual query entry.  (Reference: the §4.63 single-cell forward
is 975 s with the GS light and 583 s with the NeRF light, a 1.67x ratio; this
is frozen-evaluation time and says nothing directly about full training wall
clock.)

**Implementation corrections (recorded).**  Two bugs were found and fixed
before the readings: (i) passing a scalar `mi.Bool(True)` as the `active`
argument to the GS emitter's eval is treated as a width-1 mask, so a gathered
subset returned colours only for its first sample; all subset calls now pass
a Python bool.  The checks after the fix: on the 4,096 fixed queries the four
modes give exactly the light identities (base 0.0929 = GS probe, full 0.0781
= NeRF probe, the two mixtures follow the split), and a strided subset eval
matches the full eval on the same rays with maxdiff 0.  (ii) the mode names
`base`/`full` had to be dispatched explicitly (not via the `gs`/`nerf`
aliases).  The additivity check below is the guard that these are correct.

**Result.  16 internal training-side frames x 2 seeds, 512^2 / 64 spp.**

Foreground PSNR (seed 1; seed 2 agrees to <=0.04 dB), per object and group:

| object | group | base (GS) | full (NeRF) | lamp_nerf | rest_nerf |
|---|---|---:|---:|---:|---:|
| GS | all 16 | 28.19 | 30.17 | **30.64** | 28.72 |
| GS | 8 lamp | 30.60 | 31.41 | **31.44** | 30.87 |
| GS | 8 no-lamp | 25.78 | 28.94 | **29.84** | 26.58 |
| NeRF | all 16 | 27.27 | 34.25 | 30.63 | 29.92 |
| NeRF | 8 lamp | 30.42 | 35.78 | 32.38 | 33.30 |
| NeRF | 8 no-lamp | 24.13 | 32.71 | 28.87 | 26.55 |

The lamp-face rays are **7.7%** of the active samples (frame 0004 measure;
the fraction is recorded per frame in the JSON).

**Additivity check (passed).**  On the linear foreground radiance of frame
0004, the per-pixel residual of L(lamp_nerf) + L(rest_nerf) - L(base) -
L(full) has RMS **7.2e-8** (GS object) and **6.7e-8** (NeRF object), against
the seed-noise scale 0.274 / 0.264, ratio **2.6e-7**.  The linear increments
add exactly; dB gains do not (see the shares below).

**Linear shares (pre-registered, SSE reductions over the 16 frames; seeds
agree to <=0.03).**

| object | group | s_A (lamp-face) seed 1 / 2 | s_B (rest) seed 1 / 2 |
|---|---|---:|---:|
| GS | all 16 | 0.916 / 0.918 | 0.151 / 0.154 |
| GS | 8 lamp | 0.916 / 0.917 | 0.151 / 0.154 |
| GS | 8 no-lamp | **1.127 / 1.143** | 0.047 / 0.056 |
| NeRF | all 16 | 0.921 / 0.928 | 0.171 / 0.166 |
| NeRF | 8 lamp | 0.921 / 0.928 | 0.171 / 0.166 |
| NeRF | 8 no-lamp | **0.932 / 0.928** | 0.163 / 0.174 |

Exactly additive first-order decomposition on frame 0004 (projection of the
per-pixel radiance increments on the observation residual): GS object s_A
**0.980**, s_B 0.020 (sum - full = -5.5e-10); NeRF object s_A **0.946**, s_B
0.054 (sum - full = -6.6e-10).  The SSE shares can exceed 1 (GS object,
no-lamp group) because the rest-direction replacement is slightly harmful
there; the first-order shares are bounded and additive.

dB recovery fractions (descriptive only; **dB gains do not add**): GS object
r_A = 1.235, r_B = 0.269; NeRF object r_A = 0.481, r_B = 0.380.  In dB the
NeRF object's rest-direction part looks larger; the additive linear
decomposition puts it at 0.05-0.17.

**Decision.**  The pre-registered category is **lamp-face-main**:
s_A >= 0.5 in both objects, in all three groups (GS object 0.916 all-16,
0.916 lamp, 1.127-1.143 no-lamp; NeRF object 0.921-0.928 all-16, 0.921-0.928
lamp, 0.928-0.932 no-lamp), while s_B stays 0.02-0.17.  The foreground gain
of the NeRF light is carried by the rays through the current lamp-face
support, not by the background directions.  Under the locked rule, **the next
design change should re-invest in the near-lamp representation** (the
chandelier support), not the background illumination.  The GS object's mixed
`lamp_nerf` even exceeds the full swap (30.64 vs 30.17 dB; no-lamp 29.84 vs
28.94), i.e. the GS light is better in the rest directions for that object;
the rest-direction NeRF change is slightly harmful there (s_A > 1).

Reading of s_A: **0.92 means that replacing only the in-ellipse rays alone
recovers about 92% of the full swap's linear SSE reduction.**  The two
separate SSE reductions contain interaction terms and are **not**
error-attribution shares that add to 100%; the strictly additive first-order
decomposition is reported only for frame 0004 (0.980 / 0.946).  The rest
direction has real value in some conditions: the NeRF object's lamp group
gives **33.30 dB** for `rest_nerf` vs **32.38 dB** for `lamp_nerf`, so the
"both groups pass" statement is about the s_A values, not about the rest
direction being worthless.

**Caveats.**  The current ellipse gives the **query range**, not a lower
bound on the true lamp-face contribution: real light outside the ellipse, or
over-enclosed directions inside it, can change the measured gain.  The
experiment replaces the **full radiance query values** on those rays, which
also include the shell's transmitted contribution.  The evidence therefore
locates "the rays through the chandelier support are computed insufficiently
accurately"; it does **not** separately locate the 13 near Gaussians'
emission, opacity or footprint.  The object dependence seen in §4.63 is
still present (the GS object prefers its own light outside the support), so
the next candidate must be checked on both objects.  Speed: each object's
full four-mode set (128 renders at 512^2 / 64 spp) took **54 min** (~25 s per
render; no per-mode separation was recorded).  The next candidate must report
its cost at the actual query entry.

### 4.65 Head chandelier: is the lamp-face radiance error learnable?

**Question.**  For rays through the same lamp-face support, seen from different
positions and directions, does the existing GS lamp radiance error have a
**repeatable regularity that the training images can teach**?  This decides
whether the next candidate should (A) correct the in-plane emission
distribution or (B) add a low-order observation-direction term.  §4.64 located
"the rays through the chandelier support are computed insufficiently
accurately"; it did not separate the 13 local Gaussians' emission, opacity or
footprint.  This round looks only at the lamp's own training images; the NeRF
light is diagnostic only and is not used to estimate any candidate parameter.

**Data and geometry.**  The **180 light-build training frames** of
`head_in_staircase_v2_rotated` (the current Head build is 180 frames, §4.49;
the earlier 164-frame build is superseded), linear HDR EXR, no test frame.
Lamp-local coordinates from the light meta: origin `boundary_center` = cen,
in-plane axes f1/f2 (phi = 1.6415) and normal u; for a ray (o, d),
t = ((cen - o).u)/(d.u), x = o + t d, X = (x - cen).f1, Y = (x - cen).f2.
A ray is lamp-face when d.u > 0, t > 0 and (X/a)^2 + (Y/b)^2 <= 1 (the §4.49
support).  The lamp-face patch is the same support used in §4.64.

**Camera observations.**  Per build frame, a coarse 8-px-stride pass locates
the lamp footprint; a dense pass (stride 1, window = coarse box + 16 px)
casts all pixels there.  Keep rays that are lamp-face and **not occluded**
(the SDF hit distance is not smaller than t).  Record: frame, (X/a, Y/b),
the view direction in the lamp frame (cos theta_v = d.u, phi_v = azimuth of
the view vector in f1/f2), the observed linear luminance (the HDR pixel), and
the GS radiance along the same ray (the §4.49 bounded query with si.p = the
camera origin, si.wi = -d).  The residual is w = ln(obs / GS), restricted to
obs > 0 and GS > 1e-4.

**Models (locked).**  Fitted by least squares on pixel residuals:
* M0: a constant;
* M_pos: a + b X + c Y;
* M_dir: M_pos + [cos theta_v, cos^2 theta_v, cos phi_v, sin phi_v,
  cos 2phi_v, sin 2phi_v];
* M_full: M_pos + the same direction terms (identical forms; M_dir already
  contains position, so the direction term is read as M_dir - M_pos).
Held-out test: **leave-one-rotation-group-out** (4 folds, 135 fit / 45 test
frames); report the held-out residual RMS and the reduction relative to M0
and to M_pos.

**Object-side coverage.**  For both frozen objects (their own SDFs), on the
16 internal frames, sample foreground surface points (every 8th pending mask
pixel) and, from each, the directions to a 7 x 7 grid of lamp-plane points
inside the ellipse; each query gives a (position bin, direction bin) pair.
Coverage = the fraction of these object queries whose (position bin,
direction bin) cell has >= 5 camera observations from >= 3 distinct frames.
Report per object and per group.  The same object queries are evaluated with
the GS and NeRF lights for the diagnostic map of where the GS light is worst
on the object side (NeRF diagnostic only).

**Step-1 decision (locked).**
* If coverage < 0.5 for either object (its own lamp-face queries), or the
  object's most-needed directions have < 5 observations in their cells, stop:
  the training images cannot constrain the required lamp behaviour.
* Else if M_pos reduces the held-out RMS by >= 10% relative to M0 in >= 3/4
  folds and M_dir - M_pos adds < 5%, the error is **position-dominated**:
  the candidate (step 2, locked separately) corrects the in-plane emission of
  the existing 13 local Gaussians.
* Else if M_dir - M_pos adds >= 5% in >= 3/4 folds (with M_pos's own >= 10% or
  not), the error has a **stable direction dependence** at fixed position:
  the candidate adds a low-order observation-direction term to the near lamp.
* Otherwise (neither reproduces across folds), stop; no candidate.

**Step 2/3 (shape, locked before their run).**  One candidate only, estimated
from the training observations.  Acceptance is on the object side: the
native entry, both frozen objects, original vs candidate, lamp and no-lamp
groups reported separately; the full-frame wall per mode measured, including
the ellipse intersection, dispatch and query (7.7% active-sample share is not
a speed proxy).  The candidate must improve the foreground on both objects,
hold both groups, and keep the query cost acceptable before any object
optimization.

**Step 1 result: the observations do not teach a repeatable structure.**
**11,119** lamp-face camera pixels in total, **6,980** after the radiance
filter (obs > 0, GS > 1e-4), from **64 of the 180** build frames (the lamp is
occluded or out of frame in the others); per valid view mean **109.1**
pixels, median 88, min 48, max 269.  Residual w = ln(obs / GS): mean
**-0.93**, std **3.26**.  The per-pixel geometric mean of GS/obs is
exp(0.93) = **2.53**, but the **total-radiance ratio is Sigma GS / Sigma obs
= 1.10** (mean GS / mean obs = 1.10): the per-pixel geometric mean is not a
brightness ratio, and the footprint's total radiation is only about 10% over
the observation.  Position structure: 30 of 36 bins used, between-bin std
**1.42**, mean within-bin std **2.97** - the within-bin variation dominates.

Leave-one-rotation-group-out (135 fit / 45 test frames):

| held-out group | n test px | RMS M0 | RMS M_pos | RMS M_dir | red_pos | red_dir_vs_pos |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,077 | 3.808 | 3.785 | 3.413 | +0.006 | +0.098 |
| 90 | 2,167 | 2.734 | 2.678 | 2.546 | +0.020 | +0.049 |
| 180 | 1,202 | 3.121 | 3.124 | 3.305 | -0.001 | **-0.058** |
| 270 | 1,534 | 3.272 | 3.341 | 3.144 | -0.021 | +0.059 |

M_pos reaches the >= 10% reduction in **0/4** folds; M_dir - M_pos reaches
>= 5% in **2/4** folds and is negative in one.  Neither regularity
reproduces across held-out light poses.  Under the locked rule this is
**neither reproduces: stop**, no candidate.

**Coverage (a sample-count pass, not the binding constraint).**  187 of the
225 observed cells have >= 5 px from >= 3 frames; the object-side lamp
queries (both frozen objects, 7 x 7 grid, every 4th reliable surface point)
fall in covered cells at **0.747** (GS object) and **0.744** (NeRF object);
lamp and no-lamp groups agree to 0.01.  This is a **sample-count threshold**:
the remaining ~quarter of the object queries may carry different shading
contributions, and the within-bin scatter may contain unresolved structure.
Because the baseline lamp was built from all 180 frames, the
leave-one-rotation-group test measures whether the residual **model**
transfers given this lamp, not whether the lamp itself could be rebuilt from
the held-out group.

**NeRF diagnostic.**  On the object-side queries the relative GS-NeRF
difference is large everywhere (mean |gs-nerf|/(|gs|+|nerf|) = **0.92** /
0.92; many cells saturate at 1 where one light is near zero), and the
per-cell Pearson correlation with the camera-observed residual w is
**+0.136** / +0.139 over 165 shared cells.  Caveat: the camera-side w is
**signed** while the object-side ratio is **magnitude-only**, so a weak
correlation does not establish that the two lights' largest disagreements
and the observed errors are in different places; this diagnostic is
inconclusive in either direction, and the stop rests on the 4-fold
validation, not on it.  The NeRF light is diagnostic only; no candidate
parameter was taken from it.

**Reading.**  The lamp-face error is large and position-dependent (1.42
between bins) but dominated by within-bin scatter (2.97) that the locked
low-order position (linear) and direction (cos theta_v up to 2, phi first
harmonics) models do not capture; **neither the tested spatial scale nor the
direction model transfers stably** to a held-out rotation group.  The
pre-registered stop therefore applies: **no candidate, no object-side
acceptance run**.  Two limits are recorded: the models were tested at the
6 x 6 in-plane / low-order direction resolution (a finer per-Gaussian
in-plane model was not tested, though the within-bin scatter leaves little
room for it to explain the bulk), and the observations are 64 views with a
mean of **109 lamp pixels per valid view** (median 88); a high-frequency
texture-like lamp model would need more and closer observations than this
dataset provides.  The §4.64 conclusion (fix the near-lamp support) still
stands; this round only shows the *specific* correction cannot be learned
from these training images with the tested structure.  No training is
started; the Head endpoints and the sealed 20 test views are untouched.
Wall: observation pass 11 s, object passes 30 s each, analysis a few seconds.

### 4.66 Head: cross-pose skin brightness as near-lamp supervision

**Question.**  Can the **same skin patch's brightness changes across capture
light poses** in the training images constrain the near-lamp illumination, and
does a near-lamp correction estimated from **part** of the training poses
predict the brightness change at the same points on **held-out** poses?  The
Head's material is diffuse, so the base colour is shared across poses and the
cross-pose ratio cancels it; this is the object-side supervision that the
lamp's own images (§4.65) could not supply.  Occlusion and indirect light are
left to the native integrator.

**Object and checkpoint.**  The Head GS endpoint (step-2319).  It is the
**only** Head GS checkpoint on disk: the training run kept only the latest
checkpoint (§4.49 checkpoint policy), so a mid-training Head checkpoint would
need a retrain; this feasibility round uses the endpoint and records that
limitation.  The sealed 20 test views are untouched.

**Frames and points.**  36 training frames (every 5th of the 180, 9 per
rotation group); the rotation group is the light pose.  Surface points from
the foreground rays at pixel stride 8, reliable when: mask interior
(distance > 6 px), depth-continuous (3x3 range < 0.03 t), front-facing
(n.(-d) > 0.3).  Points are voxel-matched at 0.01 world units; a matched
point must be reliably observed in at least 3 of the 4 rotation groups.  The
observed brightness per (point, group) is the median over that group's
frames.

**Model.**  Direct-diffuse irradiance at each matched point and group: 64
cosine-hemisphere directions, the GS light query with the group's light
orientation (the §4.49 bounded entry), split into the shell and the 13 local
Gaussians (the local mask |center| < 1.0 in the light file).  The near-lamp
correction is **9 real-SH coefficients (l <= 2, including the constant)**
multiplying the 13 local Gaussians' emission; the proxy returns the nine
near irradiance bases E_near,k(p,g) and the shell E_shell(p,g).  The model
irradiance is E(p,g; a) = E_shell + sum_k a_k E_near,k; the baseline is
a = [1, 0, ...].  The albedo cancels in the cross-group ratios.

**Estimation and test.**  Reference group g0 = group 0.  Residual
y(p,g) = [ln L_obs(p,g) - ln L_obs(p,g0)] - [ln E(p,g; a) - ln E(p,g0; a)].
The nine coefficients are estimated on the three fit groups by least squares
with the E_near,k Jacobian (one direction, one candidate); the held-out group
is then scored by (i) the y-RMS with the estimate vs the uncorrected light
(delta a = 0), and (ii) the **per-point sign agreement** of the predicted vs
observed brightness-change direction.  Leave-one-rotation-group-out (4 folds).

**Constraints and diagnostics.**  Lamp head (core): the correction's
predicted change of the observed lamp-face radiance (the §4.65 camera
observations) must not increase the lamp-face log-residual RMS; the outer
ring is deferred to a candidate's render-based check.  The NeRF light is
diagnostic only; report where its irradiance differs most from GS at the same
points and groups.

**Decision (locked).**
* Transfer succeeds if in **>= 3/4 folds** the held-out y-RMS drops by
  **>= 10%** relative to delta a = 0 **and** the per-point sign agreement
  exceeds 0.5.  Success establishes the basis for a candidate that keeps the
  current query cost (step 2 locked separately: both frozen objects, lamp and
  no-lamp groups, lamp core/ring, wall measured per mode).
* Otherwise the object-derived signal does not transfer across poses: **pause
  the Head near-lamp line**.

**Step 1 result: no transfer, and the split explains why.**  36 training
frames (9 per rotation group); 9,095 voxel-matched surface points observed
reliably in >= 3 groups.  The direct-diffuse proxy gives the near-lamp
irradiance share at these points: **0.01% / 0.08% / 0.05% / 0.06%** (groups
0/90/180/270) of the total; the shell carries **99.9%** of the diffuse
irradiance.  The nine near-lamp SH coefficients are therefore almost
unobservable: the fit Jacobian is numerically rank-deficient (a plain normal
equation is singular), and with the regularised least-squares estimate the
leave-one-group-out folds give:

| held-out group | n test pairs | y-RMS uncorrected | y-RMS corrected | reduction | sign agreement |
|---:|---:|---:|---:|---:|---:|
| 0 | 18,085 | 0.9552 | 0.9552 | +0.000 | 0.000 |
| 90 | 15,211 | 0.9489 | 0.9489 | +0.000 | 0.000 |
| 180 | 20,941 | 0.9363 | 0.9363 | +0.000 | 0.000 |
| 270 | 20,091 | 0.9072 | 0.9072 | +0.000 | 0.000 |

The uncorrected y-RMS itself (0.91-0.96 in log) shows the current shell +
near irradiance predicts the cross-pose brightness ratios poorly; the
correction, constrained to the 13 local Gaussians, moves nothing.

**Reading.**  Under the locked rule the transfer fails: under this supervision
design (the direct-diffuse proxy with 64 cosine hemisphere directions and the
light file's local-mask row split) the object-derived cross-pose signal
cannot move the nine near-lamp coefficients (four folds +0.000).  **This does
not attribute the §4.64 gain to the shell.**  §4.64 splits the *full query
radiance* by whether a ray crosses the ellipse; §4.66 splits the
*diffuse-proxy irradiance* by whether a Gaussian row is in the local mask -
different dimensions, and a small, bright chandelier can be under-sampled by
64 hemisphere directions.  A §4.47-era measurement on another Head light
version and other views found a **40.9%** near-lamp foreground contribution;
the version and samples differ, but the scale gap from 40.9% to < 0.1%
requires a native check of the sampling and row mapping before any budget is
moved between the near lamp and the shell.  Even if the native near share is
small, it describes how much light GS **currently gives**, while §4.64
measures how much the **error improves** when replaced; a small baseline
component can still be the most under-estimated one.  The Head near-lamp
**fit method** is paused; the native decomposition is the next zero-training
step (§4.67).  Limits: the only Head GS checkpoint on disk is the endpoint
(step-2319); the local mask |center| < 1.0 equals rows **4605-4617**, the
build's n_shell = 4605 / n_local = 13 split.  No training is started; the
Head endpoints and the sealed 20 test views are untouched.  Wall:
observation pass 7.6 s, model + folds ~12 s.

### 4.67 Head: native four-class radiance decomposition

**Question.**  In the **native render**, of the rays through the lamp-face
ellipse that reach the skin, how much foreground radiance comes from the
**near-lamp rows** and how much from the **shell rows** - and how much does
the outside-ellipse path contribute?  This is the missing intersection of the
two earlier splits: §4.64 split the *full query radiance* by ray/ellipse;
§4.66 split the *diffuse-proxy irradiance* by Gaussian rows.  A §4.47-era
measurement on another Head light version found a 40.9% near-lamp foreground
contribution, so the sampling and row mapping must be checked natively before
any budget moves between the near lamp and the shell.

**Setup.**  The step-2319 Head GS endpoint, its own light and the validated
§4.49 ellipse-boundary entry; one lamp-visible internal frame (**0016**) and
one no-measurable-lamp frame (**0004**); render seeds 1 and 2; 512^2, 64 spp.
The light query is patched so that each render accumulates only the hits of
one class, with the per-hit transmittance, ordering and opacity unchanged:
class = (ray crosses the ellipse: the §4.49 test on the query ray in the GL
frame) x (row in the near set or the shell set).  Row set: the light build's
n_shell = 4605 / n_local = 13 split, i.e. rows **4605-4617** for the near
lamp (verified equal to |center| < 1.0).  Five renders per frame and seed:
`in_near`, `in_shell`, `out_near`, `out_shell`, and `all`; the sampling
proposal and MIS weights remain the full light's, so the class split acts on
the emitter radiance only.

**Acceptance checks.**
1. Row-set check: |center| < 1.0 equals the build's 13 explicit local rows
   (4605-4617); otherwise stop for a fix.
2. Exactness: the four class images sum per pixel to the `all` render at the
   same seed; report the max and RMS residual on the foreground mask
   (relative to the mean foreground radiance).  A residual above 1e-5
   relative is an implementation failure with no reading.
3. Seed stability: the `in_near` foreground share and the per-pixel
   correlation of the `in_near` image between seeds 1 and 2.

**Readout.**  The foreground linear luminance decomposed into the four
classes (shares of the total foreground radiance, per frame and seed), plus
the inside share (`in_near` + `in_shell`) and the near share (`in_near` +
`out_near`) for context.  These are shares of the **rendered foreground
radiance** (the quantity §4.64 measured on), not of a hemisphere proxy.

**Decision (locked).**
* Checks 1-2 fail -> fix / no reading.
* `in_near` share **>= 1%** and stable across seeds (share difference
  <= 0.2% absolute, per-pixel correlation >= 0.9) -> the near lamp is
  significant in the native render; §4.66 rejected only this supervision
  design, and the near-lamp target stays.
* `in_near` share **< 0.1%** -> record that the ellipse-interior GS radiance
  is mainly shell; then, before choosing what to change, still separate
  "the shell gives the wrong light in that direction" from "the near lamp
  is missing light there" (a follow-up analysis, not decided here).
* **0.1%-1%** -> non-negligible but small; this round alone authorizes no
  budget transfer between the near lamp and the shell.
* The 20 sealed test views are untouched; no training.

**Result: the near lamp is a major native contributor.**  Row check passed:
|center| < 1.0 equals the build's 13 local rows **4605-4617** (n_shell 4605 /
n_local 13).  Class split at 64 spp (two frames, two seeds; the four class
images sum to the `all` render per pixel with relative RMS **1.27e-7 /
1.31e-7** (0016) and **1.95e-7 / 1.90e-7** (0004)):

| frame | group | in_near | in_shell | out_near | out_shell |
|---|---|---:|---:|---:|---:|
| 0016 | lamp | **11.78% / 12.06%** | 0 | 0 | 88.22% / 87.94% |
| 0004 | no-lamp | **73.54% / 73.23%** | 0 | 0 | 26.46% / 26.77% |

`in_shell` and `out_near` are exactly zero by the validated entry's
construction: the local rows have no effect outside the ellipse, and along
inside-ellipse rays the depth-2 ordering reaches the near rows (radius 0.757)
before the shell (radius 1.5), so the shell behind the lamp is not sampled by
the query.  At 64 spp the seed-stability thresholds were narrowly missed
(share range 0.28% / 0.31%; per-pixel correlation 0.816 / 0.318 - the
near-class image is sampling-noise dominated).  The 256-spp repeat (in_near
and all only, seeds 1/2) gives:

| frame | in_near share (256 spp) | seed share range | per-pixel seed correlation |
|---|---:|---:|---:|
| 0016 | 11.887% / 11.969% | **0.081%** | **0.987** |
| 0004 | 73.401% / 73.348% | **0.053%** | **0.915** |

Both frames pass the locked stability criteria at 256 spp (share range
<= 0.2%, correlation >= 0.9).  These are **per-frame shares**: on 0016 the
near lamp is measurable and stable (11.9%), on 0004 it is dominant (73.4%);
one frame each is not the group-average rule (the lamp and no-lamp groups have
eight frames each, of which only these two were audited).  Decision: the
`in_near` share is **>= 1% and stable** on both audited frames - the near lamp
is a **significant native contributor**.  §4.66 rejected only the
diffuse-proxy supervision design (its < 0.1% near share came from the
64-direction hemisphere proxy, not from the native query); the **near-lamp
target stays**.  The earlier "the gain is shell-carried" attribution is not
supported: the ellipse-interior radiance in the native entry is the near
rows' emission (the shell behind the lamp is beyond the depth-2 cut).  The
supervision question stays **open**: §4.66 showed the 64-direction proxy
barely sees the near lamp, and whether the real skin observations can
supervise the near-lamp emission has not been tested; §4.67 supplies the
native entry (P = full render, N = near-lamp contribution) to test it.  Next:
separate, on this basis, whether the near rows' emission, opacity or
footprint is wrong, with a supervision that survives the §4.66 failure (the
cross-pose signal cannot see the near rows; the lamp's own images did not
teach a transferable low-order structure).  Wall: 64-spp pass 611 s (20
renders), 256-spp repeat 974 s (8 renders).  No training; endpoints and the
sealed 20 test views untouched.

### 4.68 Head: near-lamp emission error along the native contribution (diagnostic, pre-registration)

**Question.**  With geometry, opacity and footprint frozen, does scaling the
**13 near-lamp rows' emission** along the native near-lamp contribution lower
the foreground error in the direction the real observation needs?  This is a
diagnostic, not a gain candidate.

**Data (no new renders beyond §4.67).**  The §4.67 256-spp native images for
frames **0016** (lamp) and **0004** (no-lamp), seeds 1/2: P = `all` (full
light), N = `in_near` (the near-lamp contribution); Y = the observed linear
foreground luminance on the **same mask** (from the dataset EXR).  Multiplying
the near-lamp emission by (1 + delta) with the geometry, opacity and footprint
fixed gives the linear prediction P + delta N.

**Statistic.**  Per frame and seed: delta* = <Y - P, N> / <N, N>; the recovered
SSE = <Y - P, N>^2 / <N, N>; its fraction of the baseline foreground SSE
||Y - P||^2; the sign and magnitude of delta*.  Cross-seed: estimate delta* on
seed 1 and score the SSE on seed 2 (and vice versa); report the transfer.

**Readout.**  The per-frame delta*, the recovered SSE (absolute and relative),
the sign; whether the two frames need the same or opposite sign; the seed
transfer.  This is explicitly a **per-frame optimal** diagnostic and does not
claim a global multiplier.

**Decision (locked).**
* Emission adjustment has **measurable value** if, in at least one audited
  frame, the recovered SSE at delta* is **>= 1%** of that frame's foreground
  SSE **and** the sign is consistent across seeds (seed-1 and seed-2 delta*
  agree in sign, and the cross-scored recovery is at least half of the
  in-sample recovery).  Otherwise the emission amplitude has little
  recoverable error at this protocol.
* If measurable: proceed to the **13-row native contribution maps**, one
  non-negative emission correction selected on training-side poses and tested
  on held-out poses (foreground plus lamp core/ring); if the rows' responses
  are highly similar, record how many independent directions the observations
  actually constrain.
* If negligible: deprioritize the emission amplitude; the next suspects are
  opacity/footprint, which cost more (ordering/query path).
* The two frames' signs may disagree; a single global multiplier then cannot
  fit both, and the per-row follow-up is the test.  NeRF stays a reference; no
  training; the sealed 20 test views are untouched.

**Result: the emission has measurable recoverable error, mainly on the no-lamp
frame.**  Using the §4.67 256-spp images (P = `all`, N = `in_near`; Y = the
observed linear foreground luminance on the same mask):

| frame | seed | delta* | recovered SSE | fraction of baseline SSE | cross-seed recovery |
|---|---:|---:|---:|---:|---:|
| 0016 | 1 | -0.0471 | 0.0159 | **0.099%** | 0.152% (delta s1 -> s2) |
| 0016 | 2 | -0.0588 | 0.0255 | **0.158%** | 0.093% (delta s2 -> s1) |
| 0004 | 1 | -0.1488 | 55.93 | **11.04%** | 9.51% (delta s1 -> s2) |
| 0004 | 2 | -0.1361 | 45.82 | **9.59%** | 10.96% (delta s2 -> s1) |

Both frames ask for a **dimmer** near lamp (delta* < 0), but the magnitude
differs (about -5% on the lamp frame, -14% on the no-lamp frame).  On 0004 the
per-frame optimal multiplier recovers **~10-11%** of that frame's foreground
linear SSE, stable across seeds and in cross-scoring; on 0016 the recoverable
fraction is only **0.1-0.2%**.  The locked rule's condition (at least one
frame >= 1%, same sign across seeds, cross >= half of in-sample) is **met**:
the emission adjustment has measurable value at this protocol, driven by the
no-lamp frame.  This remains a **per-frame optimal diagnostic**, not a global
gain candidate: a single multiplier is direction-consistent (both frames
dimmer) but the magnitudes differ, so whether one non-negative per-row
correction can fit both is the open question.  No new renders were made; the
input is the §4.67 256-spp set.  Next: the 13-row native contribution maps and
one non-negative per-row emission correction, selected on training-side poses
and tested on held-out poses with the lamp core/ring (pre-registered below).

### 4.69 Head: one non-negative per-row near-lamp emission correction (pre-registration)

**Question.**  With the geometry, opacity and footprint fixed, can **one
non-negative per-row emission correction** of the 13 near rows, selected on
training-side poses, lower the foreground error on held-out poses without
degrading the lamp core/ring, at the same query cost?

**Fit data.**  Four fit frames from the 180 training frames **excluding the 16
internal frames** (two lamp-visible and two no-mask-lamp by the background
>20 rule); per fit frame: P (full light) and the 13 row-wise near contribution
maps N_j, rendered at 64 spp, seed 1, through the same class-split query
(mode = row j, inside the ellipse only).

**Selection.**  Minimise sum over fit-frame foreground pixels of
||Y - P - sum_j delta_j N_j||^2 with delta_j >= -1 (non-negative emission),
one ridge-regularised solution.  The corrected light multiplies the 13 rows'
emission by (1 + delta_j); geometry, opacity, footprint and the query path are
unchanged.

**Held-out test.**  The 16 internal frames, seeds 1/2, the original vs the
corrected light (renders at 64 spp); the foreground PSNR/MAE for the 8
lamp-visible and 8 no-mask-lamp groups separately; the lamp core (>20) and
15 px ring from the same renders.  Budget line: internal foreground mean
**>= +0.10 dB** under both seeds with both groups holding and the core/ring
not degrading.

**Row-response diagnostic.**  The 13 N_j maps' correlation matrix and the
singular values of the stacked [N_j] matrix: report how many independent
adjustment directions the observations actually constrain.  If the rows are
nearly collinear, record that the correction is effectively a low-dimensional
change and say so.

**Cost and scope.**  Fit renders ~4 x 14 x 64 spp (~30 min), test renders
32 x 64 spp (~16 min), measured per mode; no training; the sealed 20 test
views are untouched; the NeRF light stays a reference.

**Amendment (locked before the fit run).**  Fit frames, chosen deterministically
from the **164 non-internal training frames** (the 16 internal and the 20
sealed test frames excluded): **0002** (group 0, lamp), **0050** (group 90,
lamp), **0100** (group 180, no-lamp), **0151** (group 270, no-lamp), where
"lamp" means any background pixel with linear luminance > 20 (59 lamp / 105
no-lamp of the 164).  Per-frame weights 1 / SSE0(fit frame) so the lamp and
no-lamp frames contribute equally in relative terms; equal pixel weights
within a frame; the 13 columns of the stacked [N_j] system are scaled to unit
norm for conditioning (delta mapped back afterwards); ridge lambda = 1e-3 x
mean diagonal of the weighted J^T J; bounds delta_j >= -1; rows with zero
emission (the early redistribution) are fixed at delta_j = 0 and reported.
The same-sampling consistency check is run on fit frame 0002: the candidate
light rendered natively (64 spp, seed 1) against P + sum_j delta_j N_j on the
mask.  The internal test re-renders **both lights** (64 renders, the strict
accounting) so the core/ring come from the same renders; the original renders
must reproduce the §4.63 `gs_gs` foreground PSNRs (the entry check).  After a
pass, the same locked candidate is installed in the **NeRF object's** pipeline
for the co-adaptation cross-check (32 new renders; the original-light side is
the §4.63 `nerf_gs` record), and that cross-check runs without further
instruction.  A fail closes the "four-frame supervision, per-row emission
multiplier" correction.

**Result: the correction passes the budget line (GS object).**  Row check:
only **5 of the 13** near rows have non-zero emission (the early
redistribution zeroed eight): rows **4607, 4610, 4611, 4613, 4614**, with
emission luminances 157.94, 2005.0, 2147.1, and two more; the dead rows are
excluded (delta = 0).  Fit delta on the live rows: **+3.522** (4607),
**-0.528** (4610), **+0.186** (4611), **-0.102** (4613), **-0.923** (4614)
(ridge 1e-3, per-frame weights 1/SSE0, column-normalised; the five live rows'
normalised singular values are 1.78 / 0.94 / 0.65 / 0.54 / 0.47, condition
~3.8, i.e. reasonably independent).  The same-sampling consistency check on
fit frame 0002: the native candidate render matches P + sum delta N with
relative residual **1.5e-7** - the linear prediction is the actual render.

Held-out test, 16 internal frames, both lights re-rendered at 512^2 / 64 spp:

| seed | fg all (orig -> cand) | Delta all | Delta 8 lamp | Delta 8 no-lamp | frames better | core | ring |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.187 -> **28.646** | **+0.460** | +0.172 | +0.748 | 13/16 | 5.449e5 -> 5.244e5 (**-3.8%**) | 3529 -> 3090 (**-12.4%**) |
| 2 | 28.184 -> **28.648** | **+0.464** | +0.220 | +0.708 | 13/16 | 5.440e5 -> 5.230e5 (**-3.9%**) | 3419 -> 2993 (**-12.5%**) |

Core/ring definition (needed for the acceptance wording): both columns are the
**SSE against the observation** - mean over the fixed observation masks of
(render luminance - observed luminance)^2, the same masks as the §4.61
selection (core: background observation > 20; ring: its 15 px dilation on the
background).  The -3.8% / -12.4% are therefore **distance-to-observation'
reductions**, i.e. both the lamp core and the ring move closer to the
observation and pass.  (If the columns had been predicted-integral levels,
the predicted/observed ratios of both lights would have to be listed to read
the direction; that is not the case here.)

MAE all: 0.02929 -> 0.02763 (seed 1), 0.02925 -> 0.02762 (seed 2).  The
original-light renders reproduce the §4.63 `gs_gs` foreground per frame with
**max |diff| 0.0000** (the entry is identical).  Budget line: **pass** (mean
>= +0.10 dB under both seeds, both groups positive, core/ring improved, not
degraded).

Per-frame deltas (seed 1): 0004 +1.39, 0016 +0.26, 0028 +1.05, 0041 +0.06,
0054 +0.00, 0066 +1.33, 0078 +0.41, 0091 +0.01, 0104 -0.08, 0116 -0.95, 0128
+0.09, 0141 -0.12, 0154 +0.00, 0166 +1.59, 0178 +1.49, 0191 +0.82 dB.  The
gains concentrate on the no-lamp frames (four of them +1.0 to +1.6 dB); the
lamp group is mildly positive on average with 0116 at -0.95 dB.

**Reading.**  A four-frame supervision (2 lamp, 2 no-lamp, one per rotation
group) with only five adjustable rows produces a single emission-only
candidate that transfers to the 16 held-out frames: **+0.46 dB mean**, both
groups positive, and the lamp core/ring SSE both fall.  The large
redistribution (4607 x4.5, 4614 x0.08) is the fitted answer; the per-frame
spread and the four frames' limited coverage remain the caveats.  Query path,
geometry, opacity and footprint are unchanged, so the cost is the light
values only.  Wall: fit 1705 s (56 renders), each eval ~980-1010 s (32
renders).

**NeRF-object cross-check (the same locked candidate).**  The candidate light
installed in the frozen **NeRF-trained object's** pipeline, the 16 internal
frames, seeds 1/2; the original-light side is the §4.63 `nerf_gs` record (the
NeRF object under the original GS light, same entry):

| seed | fg all (orig -> cand) | Delta all | Delta 8 lamp | Delta 8 no-lamp | frames better |
|---|---:|---:|---:|---:|---:|
| 1 | 27.272 -> **27.923** | **+0.650** | +0.391 | +0.910 | 15/16 |
| 2 | 27.264 -> **27.911** | **+0.647** | +0.412 | +0.882 | 16/16 |

The candidate also improves the NeRF-trained object, slightly more than the
GS object (+0.65 vs +0.46 dB), with both groups positive.  This does not
support the "the correction only compensates the current GS material"
hypothesis: the emission change transfers across the two frozen objects.  The
candidate's lamp core/ring on the NeRF host are 4.99e5 / 443 (0016) and
6.01e5 / 1410 (0116) - absolute values only, since the §4.63 `nerf_gs` record
did not store render-based core/ring.  Wall 977 s (32 renders).

### 4.70 Head: post-endpoint paired material update (pre-registration)

**Question.**  With the §4.69 candidate light locked and the SDF/geometry
frozen, does fitting the training photos under the candidate light recover a
**skin albedo that is also more accurate after relighting** (the common
environment XML), compared with the albedo fitted under the original light?

**Setup (recorded as a post-endpoint correction).**  The Head GS step-2319,
SDF/geometry frozen, only `diffuse-bsdf.reflectance.volume.data` updated; two
arms differing only in the capture light (A = original GS light, B = the §4.69
locked light), the same 180 training frames, the same image/sampling order
(same seed), the same LR schedule (the endpoint's final albedo LR) and the
same update count.  The endpoint-protocol step cost is **10 m 26 s** (the
training log), so the paired fine-tune uses a **reduced but identical** fit
protocol for both arms: `camera_res_scale_factor 0.5` (256^2) and
`spp_per_batch 64`; this is a declared deviation from the endpoint training
protocol, identical for A and B, so the A/B contrast isolates the light.
**N = 70 updates** (the §4.52 analog).

**Cost amendment (before the A/B run).**  The 3-update probe measured about
**4.3 min per update** at this reduced protocol (the trainer table's 7 m 2 s
includes the first-step overhead; the whole probe, load + 3 updates, took
15 min), so N = 70 would cost ~5 h per arm.  N is reduced to **10 updates per
arm** (~45-50 min each); the same reduced protocol, seed, frames and LR for
both arms.  Probe checks: the checkpoint resumes, the diffuse albedo changes
(max 0.035) and the SDF drifts only by its maintenance step (mean 5.4e-5,
max 0.0033), identical across arms and therefore a shared, non-differential
confound.  The reduced N lowers the statistical power; this is recorded.

**Primary readout.**  The pre-selected common-environment relight: the
**lythwood** XML (the §4.50/4.51 choice), relight cameras **0000/0006/0012/0018**,
256 spp, the foreground PSNR on the GT masks, for three objects: the
pre-update endpoint (step-2319, no albedo update), A and B.  Condition: B
better than A and better than the pre-update endpoint, paired per camera.

**Secondary readout.**  The capture-light internal foreground: the 16 internal
frames, 2 seeds, 64 spp, for A and B, split lamp/no-lamp, against the
pre-update endpoint records (§4.69 `orig69` / `cand69`).

**Continuation condition (locked).**  Full training budget only if B's relight
is better than **both** A and the pre-update endpoint (paired mean) **and** the
capture-light foreground gain is retained.  If A's update degrades and B
degrades less, that is not progress.  If the gain stays only under the capture
light, §4.69 is recorded as an effective endpoint light correction.

**Record and cost.**  Post-endpoint correction: the §4.69 multipliers used the
u320 object; a "same 320 updates" claim requires re-executing the locked fit
rule on the mid-training object available then.  Cost accounting includes the
measured **28 min 25 s** light correction (1705 s); the emission values write
back to the existing query path.  The Head end-to-end speed advantage still
needs same-protocol timing.

### 4.70 Result — post-endpoint paired material update

**Protocol actually run.**  Both arms resume step-2319 with the SDF learning
rate zeroed in every stage (`diffuse-12-relativemaxl1-hqq-alb`), update only
`diffuse-bsdf.reflectance.volume.data`, `camera_res_scale_factor 0.5`,
`spp_per_batch 64`, `load_scheduler` on, `steps_per_save 10`, final
checkpoint `step-000002328`.  A = original GS light, B = the §4.69 locked light
(`head_light_row69.pt`).  Wall: A 19:39:32 -> 20:41:32 (62 min), B
20:41:47 -> 21:43:44 (62 min), i.e. about **6.9 min per update** including
load.

**Update-count accounting (from the logs).**  `max_num_iterations 2329` with
`load_step 2319` executes trainer steps **2320-2328 = nine updates**, because
the trainer loop stops at `max_num_iterations - 1`; the checkpoint is
step-2328.  Both arms ran exactly nine steps (the nine `SDF step 320-328`
log lines, counter offset 2000), and the protocol probe (`max_num_iterations
2322`) executed **two** updates (SDF step 320-321, 14.3 min including load;
the cost amendment's "3 updates / 15 min" counts the configured iterations,
not the executed ones).  The pre-registered "N = 10" is therefore one more than
executed; A and B are identical in count, so the paired contrast is unaffected.

**Geometry-freeze accounting (measured from the checkpoints).**
`SamplingIntegrator.sdf.data` is 256^3 in all three checkpoints.  Absolute
differences: pre -> A max **3.619e-3**, mean 1.486e-4; pre -> B max
**3.619e-3**, mean 1.500e-4; A -> B max **1.972e-3**, mean 7.08e-6.  The SDF
learning rate is logged as 0.0 at every step; the only non-zero SDF update is
the first step's maintenance update (per-step log stats mean 1.13e-6, max
3.76e-5), whose magnitude differs slightly between arms because its gradient
depends on each arm's own light and albedo.  The control is therefore "albedo
update with a zero-SDF-LR maintenance step", not bit-identical geometry; the
residual A/B SDF divergence (max 2e-3, mean 7e-6) is two orders of magnitude
below the albedo change (pre -> A max 0.1238, mean 1.75e-3; pre -> B max
0.1201, mean 1.72e-3; A -> B max 0.1528, mean 5.7e-5).


**Primary readout — common-environment (lythwood) relight.**  Four
pre-selected cameras, 256 spp, foreground sRGB PSNR on the GT masks:

| camera | pre-update endpoint | A (original light) | B (§4.69 light) | B-A | B-pre |
|---|---|---|---|---|---|
| 0000 | 26.7221 | 22.8158 | 23.3571 | +0.5412 | -3.3651 |
| 0006 | 23.6020 | 21.9572 | 22.3130 | +0.3558 | -1.2890 |
| 0012 | 25.2730 | 20.3189 | 20.9486 | +0.6298 | -4.3244 |
| 0018 | 26.6443 | 21.4632 | 22.1588 | +0.6955 | -4.4856 |
| **mean** | **25.5604** | **21.6388** | **22.1944** | **+0.5556** | **-3.3660** |

Paired deltas: B-A +0.5556 dB (min +0.3558, max +0.6955, **4/4 cameras**);
A-pre -3.9216 dB; B-pre -3.3660 dB (**0/4 cameras**).  Foreground MAE:
0.0417 / 0.0649 / 0.0609 (pre / A / B).

**Secondary readout — capture-light internal foreground.**  16 internal
frames, seeds 1/2, 64 spp, lamp8 / no-lamp8 split:

| quantity | seed 1 | seed 2 |
|---|---|---|
| §4.69 gain (cand69 - orig69), all | +0.4598 | +0.4640 |
| — lamp8 / no-lamp8 | +0.1716 / +0.7479 | +0.2197 / +0.7084 |
| A - orig69, all (frames better) | -0.9048 (4/16) | -0.8945 (4/16) |
| — lamp8 / no-lamp8 | -1.4672 / -0.3424 | -1.4521 / -0.3369 |
| **B - cand69**, all (frames better) | **-0.9805** (2/16) | **-0.9755** (2/16) |
| — lamp8 / no-lamp8 | -1.3237 / -0.6374 | -1.3351 / -0.6159 |
| B - A (frames better) | +0.3840 (14/16) | +0.3830 (14/16) |
| — lamp8 / no-lamp8 | +0.3152 / +0.4529 | +0.3367 / +0.4294 |
| B - orig69, all (frames better) | -0.5208 (6/16) | -0.5114 (6/16) |
| — lamp8 / no-lamp8 | -1.1520 / +0.1105 | -1.1153 / +0.0925 |
| ratio (B - A) / (cand69 - orig69), all | 0.835 | 0.825 |
| — lamp8 / no-lamp8 | 1.84 / 0.606 | 1.53 / 0.606 |

Foreground PSNR means, all 16 frames: orig69 28.1865 / 28.1838, cand69
28.6463 / 28.6479, A 27.2817 / 27.2894, B 27.6658 / 27.6724.

**Reading against the locked condition.**  B beats A in both readouts (4/4
cameras; 14/16 frames; both groups, both seeds).  After the update B still
holds about **83% of the light-to-light gap** that §4.69 measured
(B-A 0.384/0.383 dB against cand69-orig69 0.460/0.464 dB), so the light
choice's effect survives the update in the same direction.  The absolute level
is nevertheless below the starting point under the same corrected light:
**B - cand69 = -0.9805 / -0.9755 dB** (2/16 frames better; lamp8 -1.32/-1.34,
no-lamp8 -0.64/-0.62), i.e. the nine-step albedo update loses about 0.98 dB
under the very light it was fitted with.  The best capture-light internal
version of this round is therefore the un-updated `cand69` (28.6463/28.6479 dB
against B 27.6658/27.6724 dB).  B also does **not** beat the pre-update
endpoint: -3.37 dB relight (0/4 cameras, worst -4.49) and -0.52 dB capture
light (lamp8 -1.12 to -1.15; no-lamp8 +0.09 to +0.11).  The conjunctive
continuation condition fails.  Per the pre-registered rule, **§4.69 is
recorded as an effective endpoint light correction**; no full training budget
is spent on this route.

**What failed.**  The nine-update, 0.5-res/64-spp albedo fit itself degrades
both readouts (A: -3.92 dB relight, -0.90 dB capture light; B: -3.37 / -0.52).
This paired design can therefore not demonstrate net progress — "A degrades
and B degrades less is not progress" (pre-registered).  The degradation is
localised to this short update protocol; with two arms differing only in the
light and no protocol sweep, this experiment cannot say which training setting
(resolution, spp, update count, LR schedule) causes it.  The light's
cross-environment transfer is nevertheless real at this protocol: B-A is
positive on every relight camera and is larger than the fixed-object
capture-light gain (+0.56 vs +0.46 dB), and under the capture light it
survives in both groups.  Whether a full-protocol albedo fit would hold the
pre-endpoint relight quality is untested; this experiment does not support
spending that budget.

**Caveats.**  Post-endpoint correction: the multipliers were fitted on the
u320 object, so a "same 320 updates" claim still requires re-executing the
locked rule on a mid-training object.  The reduced protocol is identical for
A and B but a declared deviation from endpoint training; nine executed updates
lower power.
Relight covers 4 pre-selected cameras at 256 spp; capture-light covers 16
internal frames at 64 spp with 2 seeds.

**Cost (measured, no de-duplication).**  28 min 25 s (1705 s) light
correction + 2 x 62 min arm training + 3 relights (5.8 / 7.3 / 7.6 s) +
2 x 16.3 min capture-light evaluations (977.2 s and 975.6 s) = **184.9 min,
about 3 h 05 m** of GPU time for the round.  The two-update protocol probe
(19:22:46 -> 19:37:05, 14.3 min including load) is separate; including it the
round is about 3 h 19 m.

### 4.71 Head: formal novel-view acceptance of the §4.69 light (pre-registration)

**Question.**  Do the five training-selected near-row emission multipliers
(§4.69, `results/head_row_69/head_light_row69.pt`) carry the **+0.46 dB**
internal capture-light foreground gain to the **formal novel-view protocol**?
This is the acceptance readout for §4.69 after the §4.70 material route was
closed.

**Setup (one render, locked assets).**  The locked u320 object
(`head_staircase_v2_gs_bounded`, step-2319 checkpoint) and the §4.49 endpoint
entry: the boundary-patch launcher `tools/head_gs_bounded_eval.py` before the
pipeline is built, so the query operator is the validated one (max_depth 2,
candidate 305, local rows zero outside the lamp ellipse).  Only the GS light
changes: original `results/head_build_180/lp/head_redistributed.pt` (the
31.2491 dB baseline) vs `head_light_row69.pt`; the query path, geometry,
opacity and footprint are unchanged by construction (emission coefficients
only).  The 20 sealed test frames are rendered exactly as in §4.49:
`render.py eval --spp 256 --spp-per-batch 64 --primal_spp_mult 1
--output-format images --image-format exr --denoise True --hide_emitters
False`, scored by `experiments/exr_novel_metric.py` (official foreground
metric, `eval_use_mask=True`).

**References (already recorded, not rerun).**  Novel, 20 frames (PSNR / SSIM
/ LPIPS): GS u320 **31.2491 / 0.9788 / 0.0359**; complete Head NeRF
**34.9472 / 0.9799 / 0.0330**.  Common-environment relight stays the original
object's §4.49 value, **26.9634 dB**, and is not re-rendered for this round.

**Pre-registered pass rule.**  Pass if the mean foreground novel PSNR is at
least **31.2491 + 0.10 dB** (the project's budget line), with the per-frame
signs reported (no frame-level threshold is imposed; the mean is primary).
SSIM/LPIPS are reported for direction.  Secondary: the transfer ratio
(novel gain / +0.46 dB internal gain) is recorded, not a pass condition.

**Reading rules.**  If pass, the five multipliers are validated as a formal
novel-view light correction at the unchanged query path, and the Head GS
endpoint becomes 31.2491 + gain with the relight value unchanged.  If it does
not pass, §4.69 remains an internal-validation-only endpoint correction and no
test-view-driven tuning follows.  The sealed test frames are read once; the
correction cost remains the measured **28 min 25 s** and belongs in any
end-to-end accounting.

**Cost.**  One novel render at the §4.49 rate (~37.5 min) plus scoring
(~2 min), about **40 min** of GPU time.

### 4.71 Result — formal novel-view acceptance

**Run and parity checks.**  Render 23:49:40 -> 00:29:31 (**39 min 51 s**)
plus ~2 min scoring.  The render log confirms the same entry as the 31.2491
baseline: checkpoint `head_staircase_v2_gs_bounded/.../step-000002319.ckpt`,
`candidate_k 64 -> 305` (k_req 305, k_bin 388), `max_depth=2`, chunk 8192,
4,618 Gaussians, 20 EXRs.  The two configs differ only in the
`gs_env_checkpoint` path (verified by diff), and both score with the same
metric (`eval_use_mask=True`).

**Novel views, 20 sealed frames, 256 spp + denoise (PSNR):**

| arm | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|
| GS u320, original light (§4.49) | **31.2491** | 0.9788 | 0.0359 |
| GS u320, §4.69 light | 30.5886 | 0.9790 | 0.0354 |
| difference | **-0.6605** | +0.0001 | -0.0005 |

Per-frame PSNR (original / §4.69 / delta): 0009 38.63/38.39 (-0.23), 0019
36.82/35.93 (-0.88), 0029 29.01/27.60 (-1.41), 0039 27.18/28.35 (+1.17), 0049
27.24/26.23 (-1.02), 0059 27.12/27.10 (-0.03), 0069 34.74/35.15 (+0.41), 0079
25.05/25.18 (+0.14), 0089 32.23/32.22 (-0.01), 0099 32.82/33.04 (+0.21), 0109
25.58/23.13 (-2.45), 0119 31.66/30.91 (-0.75), 0129 29.41/27.30 (-2.11), 0139
33.93/33.93 (+0.00), 0149 26.50/24.13 (-2.37), 0159 32.91/31.36 (-1.55), 0169
30.89/30.20 (-0.69), 0179 35.04/34.59 (-0.45), 0189 32.45/30.93 (-1.52), 0198
35.77/36.11 (+0.33).  Six of 20 frames improve; the largest gain is 0039
(+1.17 dB), while the weakest baseline frame is 0079 (25.05 dB, +0.14).  The
largest losses are 0109, 0149, 0129, 0159, 0189 (-1.5 to -2.5 dB).

**Reading against the pre-registered pass rule.**  The rule required
>= 31.2491 + 0.10 dB (31.3491); the measured change is **-0.6605 dB**, so
§4.71 **fails** by 0.7605 dB.  The five training-selected multipliers do not
carry the +0.46 dB internal capture-light gain to the formal novel protocol:
the transfer ratio is **-1.44**, while SSIM moves +0.0001 and LPIPS -0.0005
(small but in the good direction; reported alongside).  Per the reading rules,
**§4.69 remains an internal-validation-only endpoint correction**; the Head GS
endpoint stands at **31.2491 dB novel / 26.9634 dB relight**, and no
test-view-driven tuning follows.  Per-frame PSNR rises on some frames and
falls on others, so the error change is view-dependent; the sign of the PSNR
increment alone cannot say whether the predicted brightness also changes sign
with view.  The internal readout (512^2, 64 spp) and the formal one (256 spp +
denoise) differ in rendering protocol as well as in views, so **-1.44 is
recorded only as a descriptive ratio of the two increments, not as an
explanation of the sign flip**.  The 16-frame internal set does not represent
the sealed novel frames.

**Scope of this round.**  The frozen-object swaps (§4.63, §4.69) tested
material dependence, not novel-view generalisation: both the +0.46 dB (GS
object) and +0.65 dB (NeRF object) results used the same 16 training-side
cameras.  They show the five multipliers keep their gain across two different
objects; §4.71 gives the more direct boundary - the same multipliers do not
improve the formal novel views.  §4.64's finding that the lamp-support
direction has correction value stands; the specific four-frame, five-multiplier
correction derived from it is closed here.

**Budget decision.**  The five-multiplier correction line is closed and the
original light is retained.  For a materially different future light
candidate, the screening changes: before opening the sealed test set, run one
final internal paired check **on pre-locked training-side views at the formal
256 spp + denoise protocol scored with the official foreground metric**, and
state explicitly whether those views participated in object or baseline-light
training.  This separates the rendering-protocol change from the view change
before the test set is read.  No further training budget is spent on
explaining this negative result.

**Caveats.**  One render per arm at 256 spp + denoise (the denoiser is
deterministic; no seed variation exists in this protocol).  The 20 sealed
frames are now read once and cannot serve as further selection data.  The
internal +0.46 dB was measured at 512^2 / 64 spp on training-side internal
frames; that protocol difference is part of the transfer question, not a
confound for the pass rule, because both arms use the identical baseline
protocol.  The 28 min 25 s light-correction cost remains in the end-to-end
accounting.

### 4.72 Head: does the shoulder/chest penumbra justify one more light DOF? (pre-registration)

**Question and budget framing.**  This is a **zero-training** check whose main
deliverable is a **budget judgment**: can the shoulder/chest penumbra select a
light correction that transfers across poses?  A zero-training shadow round is
funded now; full object training only after it passes.  If it fails, the next
quality budget goes to a DiffReg-style cross-view material-similarity prior
(applied identically to the GS and NeRF objects, with the prior preprocessing
timed), which targets the §4.51 albedo difference rather than the light.

**Frame set and split.**  Training-side internal frames only (the 16 frames at
positions 4/15/26/37 of each rotation group: 0004, 0016, 0028, 0041, 0054,
0066, 0078, 0091, 0104, 0116, 0128, 0141, 0154, 0166, 0178, 0191).  No sealed
test frame is rendered or scored in §4.72.  For any parameter selection the
split is **by whole rotation group**: groups 0 and 180 are the fit side,
groups 90 and 270 are the confirm side; the confirm side never selects
anything.  Step 1 (regional accounting) may pool all 16 frames because it
selects no parameter.

**Step 1 — how much is the region worth (this round).**  Render the §4.64
paired modes on the GS host at 64 spp (modes `base`, `full`, `lamp_nerf`;
seed 1; the existing §4.64 two-seed frame-0004 arrays serve as the stability
check).  Per pixel in linear luminance: `Y` observed, `X_gs = full`,
`X_mix = base + lamp_nerf` (only the lamp face swapped to the NeRF emitter),
`L_gs = full - base`.  Region labels (all within the foreground mask):
- exclude a 5 px silhouette band, observed-gradient pixels above the 90th
  percentile of `|grad Y|` (garment/material edges), and pixels whose 9x9
  observed local std is below 2% of the mean (low contrast);
- `L_ref` = 95th percentile of `L_gs` over the body; `L_n = L_gs / L_ref`;
- **penumbra** = `0.1 < L_n < 0.9` within 15 px of the `L_n = 0.5` contour;
- **full-lit** = `L_n >= 0.9`; **shadow** = `L_n <= 0.1`; everything else
  (including the exclusions) is **other**.
Reported per frame and pooled: pixel counts and shares, the per-region mean of
`dSSE = (Y - X_gs)^2 - (Y - X_mix)^2`, the regional share of the total
foreground `dSSE`, and the dB-equivalent of the total.  **Stop rule
(locked):** if the whole foreground improves substantially but the penumbra
shows neither a measurable `dSSE` gain nor a stable boundary displacement
(the GS-vs-NeRF 0.5 contour signed offset does not keep its sign across frames
and groups), the shadow direction ends immediately.

**Step 2 — one DOF, only if step 1 passes.**  With the chandelier centre,
shell, object and per-row relative emission fixed, test the lamp-face
**out-of-plane tilt** (the plane normal has been fixed to the localisation
direction since §4.43; only in-plane axes/rotation were optimised there).  In
native Mitsuba, render one +/- small tilt pair and compare the observed vs
rendered penumbra midpoint and 10%-90% transition width, plus the
camera-visible lamp spot.  Measure once on each frozen geometry (GS and NeRF
objects) to bound the geometry-error influence; the NeRF light is diagnostic
only.  **Locked stop rule:** if the inferred tilt direction flips between the
two geometries or between held-out rotation groups, there is no basis to
update the light.

**Step 3 — pass condition aimed at §4.71.**  Fit and confirm are separated by
whole rotation group (0/180 fit, 90/270 confirm); the confirm side selects
nothing.  First, on one fixed set of training-side views, compare the 64 spp
conclusion against the formal **256 spp + denoise with the same foreground
scoring** on the same frames, so the protocol change is separated from the
view change.  The candidate must then improve **both** the penumbra and the
full foreground on held-out poses, hold both the lamp-visible and the
no-measurable-lamp groups, and reach the existing **+0.10 dB** budget line.
The 20 revealed formal views take no part in selection.  Only if this passes
is one pre-locked cross-scene confirmation run on Hotdog (the paper also
reports projection problems there).

**Speed enters the verdict.**  Reportable now: the two historical complete
Teapot runs, **12.50 h vs 14.29 h**; Head has no same-protocol complete NeRF
wall, and the §4.63 frozen forwards give the GS light entry **975 s** vs the
NeRF light **583 s**.  Any candidate should write back existing lamp
parameters where possible; measure the query and backward time on the same
GPU and spp, and count extra light-build time in the total.  If the main cost
is the ellipse-boundary query, evaluate the existing Mitsuba emitter volume
primitives and the EAG-PT tracer before deciding whether a new implementation
is warranted.

### 4.72 Result (step 1) — the penumbra carries no selectable signal

**Run.**  All 16 internal training-side frames, GS host, 64 spp, seed 1, modes
`base` (GS light), `shellgs` (lamp-face rays zeroed) and `lamp_nerf` (only the
lamp face swapped to the NeRF emitter); 1,456 s.  Per pixel:
`L_gs = base - shellgs`, `X_gs = base`, `X_mix = lamp_nerf`,
`dSSE = (Y - X_gs)^2 - (Y - X_mix)^2`.  Regions and exclusions exactly as
pre-registered.

**Per-frame accounting** (`pen/clean` = penumbra share of the clean-region
dSSE; `pen px` = penumbra share of body pixels; `ratio` = penumbra per-pixel
gain / clean-body per-pixel gain; `offset` = GS-vs-NeRF 0.5-contour signed
offset with per-light normalisation):

| frame | group | sRGB d (dB) | clean dSSE | pen dSSE | pen/clean | pen px | ratio | offset (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0004 | 0 | +5.93 | 1370 | 73.3 | 0.053 | 0.206 | 0.17 | +1.85 |
| 0016 | 0 | -0.37 | -0.16 | -0.16 | 0.984 | 0.063 | 13.0 | -0.01 |
| 0028 | 0 | +4.35 | 57.4 | 14.8 | 0.258 | 0.404 | 0.48 | -27.79 |
| 0041 | 0 | +0.27 | -0.10 | -0.04 | 0.431 | 0.045 | 6.23 | -0.48 |
| 0054 | 90 | +0.30 | -0.10 | -0.006 | 0.059 | 0.010 | 4.72 | -0.01 |
| 0066 | 90 | +6.75 | 435 | 50.2 | 0.115 | 0.235 | 0.36 | -0.26 |
| 0078 | 90 | +1.29 | 2.58 | 0.044 | 0.017 | 0.064 | 0.20 | +0.74 |
| 0091 | 90 | -0.37 | -0.25 | -0.11 | 0.446 | 0.050 | 7.59 | -0.37 |
| 0104 | 180 | +3.89 | 54.5 | 18.0 | 0.330 | 0.394 | 0.58 | -52.13 |
| 0116 | 180 | +1.53 | 4.85 | 3.42 | 0.706 | 0.157 | 3.62 | +0.11 |
| 0128 | 180 | +0.12 | 1e-5 | -2e-10 | 0.000 | 0.004 | 0.00 | -1.57 |
| 0141 | 180 | +0.10 | -0.04 | 0.003 | -0.069 | 0.006 | -10.3 | +0.09 |
| 0154 | 270 | -0.01 | -3e-4 | -2e-9 | 0.000 | 0.008 | 0.00 | -2.80 |
| 0166 | 270 | +5.51 | 37.1 | 16.4 | 0.443 | 0.287 | 0.93 | -20.37 |
| 0178 | 270 | +3.98 | 20.5 | 7.69 | 0.376 | 0.269 | 0.98 | -8.89 |
| 0191 | 270 | +5.98 | 200 | 32.8 | 0.164 | 0.196 | 0.67 | -7.08 |

(Clean = body minus the 5 px silhouette band, the top-decile observed
gradient, and the low-contrast pixels; the `ratio` column is only meaningful
where the gain is positive.)

**Reading.**  Four statements carry the decision:
1. **The penumbra usually gains less per pixel than the clean body, with one
   clear exception.**  In the positive-gain frames the ratio is 0.17-0.98
   (median about 0.5), except **0116: clean dSSE +4.85, penumbra +3.42,
   ratio 3.62** — a genuine enrichment, but it is about 1.6% of the pooled
   penumbra dSSE.  The pooled penumbra share is **216.34 / 2,181.28 = 9.92%**
   of the clean-region gain.  So the region is occasionally enriched but has
   no cross-frame consistency.
2. **The boundary displacement is not estimable.**  The pre-registered shared-
   normalisation offsets are -0.1 to -52.8 px with 3/16 frames positive and
   group means -15.8 / -1.65 / -1.15 / -13.2; with per-light normalisation the
   signs remain mixed (+1.85, -0.01, -27.8, -0.48, -0.01, -0.26, +0.74, -0.37,
   -52.1, +0.11, -1.57, +0.09, -2.8, -20.4, -8.9, -7.1).  The largest offsets
   occur where the lamp level is weakest (`L_ref` 0.03-0.19), i.e. where the
   0.5 contour is shallow and its midpoint ill-conditioned.  Moreover the
   offset compares the **GS and NeRF** contours, not either one against the
   true observation, so it cannot say which way a tilt should go.
3. **The raw pooled linear SSE is outlier-driven; the per-frame sRGB gain is
   not.**  The pooled dSSE (713,760) is 99.6% from frames 0041 and 0054
   (283k + 428k), whose sRGB gains are only +0.27 / +0.30 dB: a few object-edge
   pixels emit extreme GS radiance (`X_gs` max 14.3 against an observed max
   0.75) and the lamp-face swap removes them.  But the equal-weight per-frame
   sRGB gain is **+2.45 dB over 16 frames, 13/16 positive**, and **+2.76 dB
   over the other 14 frames**.  §4.64's finding that the chandelier direction
   affects the illumination stands; what closes is the specific route of
   estimating a tilt from the shoulder/chest penumbra.
4. **The edge extremum is an anomaly record only.**  A single seed's extreme
   value (14.3 vs 0.75) does not justify redirecting the next round to
   emission clipping; it is noted as a candidate for a later robustness check.

**Locked stop rule.**  Its letter requires the penumbra to show *neither*
measurable gain nor stable displacement; a measurable gain (9.92% of the clean
gain, one enriched frame) exists, so the letter is **not** triggered and this
is recorded.  The purpose condition is nonetheless not met: the region has no
cross-frame consistency and no estimable displacement, so a tilt fitted on it
would fit noise.  **Decision: the shadow direction ends at step 1; step 2's
tilt render is not run, no light is updated.**  The next quality budget goes
to the DiffReg-style cross-view material prior (GS and NeRF objects, same
prior, preprocessing timed), as pre-agreed.

**What would reopen it.**  A frame set where the penumbra's per-pixel gain
exceeds the body average consistently across rotation groups, with a signed
offset measured against the observation rather than between two lights.

**Cost.**  1,456 s render plus analysis; zero training.

### 4.73 Head: can a DiffReg-style material prior reproduce across illumination? (pre-registration)

**Question and budget framing.**  This is a **zero-training** check of the
prior itself, whose single most valuable deliverable is: does the same patch
of skin, moving from shadow into light across rotation groups, still get the
same material-similarity decision, while a genuine material boundary
(lip-skin) stays dissimilar?  If it cannot, a training round is saved.  If it
can, the prior earns its place in the normal 320-step optimisation.  §4.70 is
the warning: ten-step post-endpoint material updates degrade even the
original-loss control, so short fine-tunes must not be used to screen a new
method.

**Prior under test.**  The DiffReg material-similarity relation: a diffusion
model predicts material auxiliary maps from the photographs, and the physical
optimiser constrains surfaces predicted to be similar; the base-colour values
stay determined by the observations and the renderer.  The authors report
+0.80 dB mean relight on Synthetic4Relight with IRGS.  **Only the official
prior qualifies**; if its weights cannot be obtained or run on this machine,
the round reports that and returns the budget — no substitute prior is
silently swapped in.

**Step 1 — does the similarity relation survive the illumination change?**
Training-side images only (the 180 training views; no sealed frame).  Using
the existing SDF to establish common surface visibility, fix a batch of
surface point pairs **before looking at any prior prediction**:
- **skin pairs** whose visibility spans shadow and light across rotation
  groups (chosen from the existing renders and lamp geometry);
- **boundary pairs** across clear material boundaries (lip-skin, and
  eye-skin if the pixels are stable), and
- **control pairs** of skin at matched surface distance, with ordinary
  smoothness (`w = 1` below that distance) as the comparison.
For each pair and view, project the two points into the image and read the
prior's similarity; aggregate per rotation group.  Leave-one-group-out: the
relation measured on three groups must predict the fourth.
**Continue rule (locked):** recognised as the same material in all four
groups for the skin pairs, **and** below the dissimilarity threshold for the
boundary pairs in all four groups, **and** better on the boundary pairs than
the smoothness control.  A prior that calls the whole face similar is a false
high-consistency result and fails.

**Step 2 — speed accounting.**  Time, separately: prior extraction per image,
cross-view correspondence, caching, and one forward+backward of the
regulariser on a training batch.  GS and NeRF read the same training-image
prior, and each end-to-end account includes its generation cost.  Report the
added minutes; the 107 min is the difference between the two historical
Teapot runs, and the Head margin is not yet measured.

**Step 3 — only if steps 1-2 pass.**  Introduce only the base-colour
similarity regulariser, with the original light and the original training
schedule; compare GS and NeRF each with and without the prior (four
combinations).  The confirm set is separated by whole rotation group (or a
whole camera-azimuth segment) and scored with the formal protocol.  The two
questions are answered separately: does GS itself improve, and after both
arms use the same prior, does the GS-NeRF quality gap shrink.  Report new
views, the three-environment relight and the complete wall clock.

### 4.73 Status — prior runs, cross-view correspondence not yet established

**Prior availability.**  The released DiffReg pipeline uses the NVIDIA
Cosmos DiffusionRenderer (7B): `model.pt` is **28.9 GB**, the vendor
recommends >=48 GB VRAM (16 GB only with offload), and on this Windows
machine the native TF-free path needs the whole FP32 checkpoint in commit
space (total commit 38.2 GB, about 14.5 GB free).  The download reached
6.5 GB before being stopped; with hf-mirror at ~5.8 MB/s a full fetch is
~83 min, but the commit limit makes the 27 GB load the binding constraint.
**Declared substitution:** the academic **official DiffusionRenderer**
(`nexuslrf/diffusion_renderer-inverse-svd`, 6.3 GB, SVD UNet) was downloaded
and run instead; it is the named predecessor model, not the DiffReg paper's
exact prior, so its results are a **lower bound on feasibility**, not the
paper's setting.  The one code change is local: `inference_svd_rgbx.py` loads
the CLIP image encoder/feature extractor from the local weights folder
instead of the Hub (this machine cannot reach huggingface.co; hf-mirror is
reachable).

**Prior runs.**  The 16 internal frames were exported as sRGB PNGs (linear
EXR -> sRGB) and grouped into four 4-frame clips.  `inference_svd_rgbx.py`
(20 steps, 512^2, `cond_mode=skip`, `chunk_mode=first`) produced
basecolor/metallic/roughness/normal/depth for all 16 views: **17.3 s per
4-frame clip for five passes** (3.6 s for one pass), 69 s total plus a
~15 s model load.  Extrapolated to the 180 training views that is about
**13 min of one-off prior extraction**, shared by the GS and NeRF arms; the
per-batch regulariser forward/backward could not be timed here because the
PBIR side of the official code needs its custom Mitsuba fork, the irtk
submodules and the permutohedral-lattice CUDA extension, none of which is
built on this machine.

**Correspondence diagnostic (the requested limited check).**  The root cause
of the earlier failures was the entry: the correct forward path is
`pipeline.sdf_object` with `sensor.sample_ray` (the entry used by §4.50 and
§4.66), not the integrator's `Grid3d` instance.  With that entry, on 0016
(worst earlier alignment) and 0141 (best):
1. *Original-frame hits*: hit-vs-observed-mask **IoU 0.995 / 0.996**,
   precision 1.000 / 0.999, recall 0.995 / 0.997; hit-vs-render-alpha IoU
   **0.997 / 0.998**, and render alpha vs observed mask IoU 0.994 / 0.996.
   The geometry, the render and the stored masks are the same object.
2. *Original-frame reprojection*: the fitted pinhole is
   `u = -256 X + 256`, `v = -256 Y + 256` with **rms 0.00 px** on every hit
   (the negative X coefficient is the sensor convention that earlier
   projection code had wrong); the prior input PNG matches the sRGB EXR at
   the same pixels to max 0.002 (8-bit rounding).  Both the 3D->camera and
   camera->prior-pixel stages are closed.
3. *Cross-frame visibility*: all 16 views' first hits were exported.  With
   camera-space depth (ray `t` is parametric and cannot be compared across
   views), the same-group pairs are dense (0091->0054: **94.5%** of A's hits
   depth-consistent, 0.4 px round-trip median; 0166->0178: 93.5%), while the
   best cross-rotation-group pair is only **18.3%** (0028->0191, depth error
   median 0.045, round-trip median 2.27 px).  Cross-group common visible
   surface is therefore ~10k points per pair, not the tens of thousands a
   full-frame pair would suggest.

**Consequence for the pair study.**  The correspondence chain is now
established and quantified: same-group matches are sub-pixel, cross-group
matches exist but are sparse (8-18%) and coarser (2 px median round trip).
Two limits follow: (a) the illumination-change test can only use the shared
~10k points per cross-group pair; (b) the lip-skin boundary is weak on this
asset - the observed red excess is 0.12-0.20 at the median over the whole
skin, and a simple threshold flags 35k-87k pixels, so the boundary must be
defined locally (relative to the surrounding skin) or the test needs a more
frontal frame; this is a property of the mannequin and datasets, not of the
correspondence.

**Next.**  With the chain verified, fix the surface point pairs (skin pairs
spanning light to shadow, plus locally defined material-boundary pairs),
read the prior's basecolor distance per group, and run the four-fold
leave-one-group-out selection with the video clips separated by fold.  The
existing 16 frames are the pre-registered validation scale; extending to 180
frames follows only if this passes.

### 4.73 Result (16-frame four-fold) — no boundary advantage, no expansion

**Reading 1 - effective coverage per fold.**  Frame pairs with >= 500
depth-consistent matches, and the matched points labelled skin / lip side
(observed interior, local red-excess lip label):

| held-out | training group | frame pairs | matches | skin pts | lip pts |
|---|---|---:|---:|---:|---:|
| 0 | 90 | 7 | 9,995 | 6,572 | 95 |
| 0 | 180 | 2 | 1,213 | 564 | 12 |
| 0 | 270 | 12 | 25,855 | 17,289 | 668 |
| 90 | 0 | 6 | 9,646 | 6,717 | 88 |
| 90 | 180 | 6 | 19,437 | 8,387 | 949 |
| 90 | 270 | 6 | 5,984 | 4,752 | 113 |
| 180 | 0 | 2 | 1,262 | 635 | 0 |
| 180 | 90 | 6 | 19,517 | 11,811 | 960 |
| 180 | 270 | 9 | 20,756 | 5,386 | 1,001 |
| 270 | 0 | 10 | 23,852 | 16,035 | 811 |
| 270 | 90 | 6 | 5,859 | 4,605 | 214 |
| 270 | 180 | 9 | 27,208 | 4,498 | 1,076 |

All four folds have connected training groups, but the lipped evidence is
small (0-1,076 labelled points, mostly near the profile silhouette).

**Reading 2 - skin consistency under the illumination change.**  Pairs of
different surface points (3D spacing 4-20 mm) matched between a training and
a held-out frame; `dB` is the prior basecolor distance in units of the
released pos_std 0.02; "big" = observed luminance ratio > 1.5, "small" < 1.2:

| held-out <- train | dB big (n) | dB small (n) | light ratio median |
|---|---:|---:|---:|
| 0 <- 90 | 0.73 (199) | 0.92 (309) | 1.35 |
| 0 <- 270 | 0.59 (412) | 0.85 (658) | 1.17 |
| 90 <- 0 | 0.92 (203) | 1.14 (266) | 1.39 |
| 90 <- 180 | 1.93 (23) | 0.59 (821) | 1.11 |
| 180 <- 90 | 0.71 (30) | 0.62 (717) | 1.14 |
| 180 <- 270 | 2.19 (41) | 0.71 (726) | 1.15 |
| 270 <- 0 | 0.73 (237) | 0.68 (519) | 1.13 |
| 270 <- 180 | 0.86 (30) | 0.60 (588) | 1.16 |

Most of the cross-group pairs see only a modest luminance change (median
ratio 1.06-1.39), so the strict "big" population is small (8-412 pairs per
fold-group).  Where it is well populated the prior distance is at or below
the small-change distance (0.59-0.92), i.e. the skin relation is not
inflated by the light change; two fold-groups with tiny samples (90<-180,
180<-270) show the opposite (1.9-2.2) and cannot be read.

**Reading 3 - boundary preservation at matched distance (the deciding
readout).**  All pairs are 4-20 mm apart, but the two classes' distance
distributions are not identical; the distance-smoothing control is therefore
**measured on the same pair populations** from the recorded 3D distances
(medians 10.7-13.9 mm), giving its own AUC and its own skin recall at a 10%
lip false-merge rate.  Pooled ROC of the prior (skin-under-big-change vs
lip-skin, distances compared):

| held-out | prior AUC | prior recall at 10% lip | control AUC | control recall at 10% lip |
|---|---:|---:|---:|---:|
| 0 | **0.374** | 0.137 | 0.485 | **0.157** |
| 90 | 0.504 | 0.062 | 0.446 | **0.190** |
| 180 | 0.485 | 0.278 | 0.423 | 0.165 |
| 270 | **0.330** | 0.186 | 0.487 | 0.126 |

**Reading.**  The two readings hold together.  At the single 10% working
point the prior is above a random reference in three folds (0.137, 0.278,
0.186 for 0/180/270; only 90 degrees, 0.062, is below); but against the
**measured** distance-smoothing control it is above in only two folds
(180: 0.278 vs 0.165; 270: 0.186 vs 0.126) and below in two (0: 0.137 vs
0.157; 90: 0.062 vs 0.190).  The 270-degree fold has the most lip pairs of
the four (269); 180 degrees has the fewest (14, so one pair is about 7.1
percentage points).  **The full ranking shows no stable boundary
discriminability**: AUC is 0.374 / 0.504 / 0.485 / 0.330, at or below chance
in three folds, and the working-point gain does not cover all poses.  The
criterion - keep the lip boundary and beat distance smoothing at the same
false-merge rate across all folds - is therefore **not met**; a single
working point with gains in two of four poses is not a stable material
similarity relation.  Skin consistency alone is not enough (calling the whole
face one material passes it), and the light-change population is weak
(median luminance ratio ~1.1-1.4).

**Budget decision.**  No expansion to 180 frames, no training budget spent.
The regulariser forward/backward timing was therefore not measured.  This is
a negative result for the academic DiffusionRenderer prior at 20 steps on
this asset; the DiffReg-released Cosmos 7B prior was not run (28.9 GB / commit
limit), so the paper's exact setting remains untested.

**Caveats.**  (a) The prior is the official academic SVD model, not the
DiffReg Cosmos model, a declared substitution.  (b) Lip labels are weak on
the mannequin (local red-excess criterion, 14-269 judged pairs per fold).
(c) The illumination change across rotation groups is modest by
construction; only 8-412 pairs per fold-group exceed a 1.5x luminance ratio.
(d) Matches are ~2 px accurate across groups, so lip pairs within a few
pixels of the boundary were excluded; the surviving boundary sample is
small.

### 4.74 Head: protocol bridge for the §4.69 gain (pre-registration)

**Question.**  The same candidate light gains **+0.46 dB** on the 16 internal
frames at 64 spp sRGB foreground PSNR but loses **-0.66 dB** on the formal
20-frame novel views at 256 spp + denoise with the official metric.  Two
things changed at once: the views and the rendering/scoring protocol.  This
round isolates the protocol: render and score **the same 16 internal views**
under the formal protocol (256 spp + OptiX denoise + official foreground
metric) for both lights and compare the per-frame paired delta with the
existing 64 spp delta.

**Setup (locked).**  u320 object checkpoint step-2319; original light
`head_build_180/lp/head_redistributed.pt` vs §4.69 `head_row_69/
head_light_row69.pt`; the §4.49 boundary entry; the 16 internal frames; no
sealed test frame.  Two protocols per light: (a) 64 spp, no denoise, the
existing sRGB foreground PSNR (replay of §4.69); (b) 256 spp, spp_per_batch
64, OptiX denoise, scored by `NerfactoModel.get_image_metrics_and_images`
with `eval_use_mask` (the §4.71 formal metric).  The same frames, masks and
object for every cell.

**Readouts.**  Per-frame official PSNR for both lights and both protocols;
the paired delta (candidate - original) at 64 spp and at 256 spp+denoise,
split lamp / no-lamp; and the replay check that the 64 spp sRGB numbers
reproduce §4.69.

**Decision rules (screening calibration only; the §4.69 formal rejection
stands unchanged).**  If the 256-protocol delta remains clearly positive
(mean >= +0.10 dB and both groups positive), the internal screening is
representative of the protocol and future candidates should improve the
**held-out view representativeness** rather than the rendering protocol.  If
the delta vanishes or flips, internal screening at 64 spp is not evidence of
formal quality and the internal screen must be unified with the formal
256 spp + denoise protocol before any further training budget.

**Cost.**  16 frames x 2 lights x (64 spp replay + 256 spp + denoise); at
the §4.69/§4.71 rates about 20 min for the replay and 60-70 min for the
formal protocol.

### 4.74 Result — the internal gain is a 64-spp phenomenon

**Run and protocol caveat.**  Two scoring mistakes were found and fixed
before the valid run: (a) `eval_config.yml` ships `eval_use_mask: false`,
while the formal §4.71 scorer sets it true; the first bridge run therefore
scored the whole image (e.g. 0016: official 18.6 vs foreground 33.2) and was
discarded; (b) the pipeline's denoise path uses a box filter and the plain
OptiX denoiser (`denoise_no_gbuffer`), not the albedo/normal-guided one.
The final run enables `eval_use_mask` explicitly and clones the batch for
the metric.  **Replay check:** the 64 spp sRGB foreground PSNR reproduces
§4.69 exactly (max abs diff 4.5e-7).

**Per-frame paired delta (candidate - original), same 16 frames:**

| frame | d64 (sRGB) | d256 (official) |
|---|---:|---:|
| 0004 | +1.390 | +0.439 |
| 0016 | +0.259 | +0.031 |
| 0028 | +1.054 | +1.450 |
| 0041 | +0.063 | +0.062 |
| 0054 | +0.002 | -0.011 |
| 0066 | +1.327 | +0.023 |
| 0078 | +0.413 | +0.287 |
| 0091 | +0.009 | -0.003 |
| 0104 | -0.075 | **-3.016** |
| 0116 | -0.952 | **-1.719** |
| 0128 | +0.088 | +0.005 |
| 0141 | -0.120 | -0.201 |
| 0154 | +0.004 | -0.009 |
| 0166 | +1.585 | +1.606 |
| 0178 | +1.491 | +1.609 |
| 0191 | +0.818 | -0.125 |
| **mean** | **+0.4598** | **+0.0268** |
| lamp8 | +0.1716 | +0.0327 |
| no-lamp8 | +0.7479 | +0.0209 |

**Reading against the decision rule.**  The 256-protocol delta is
**+0.027 dB**, far below the +0.10 dB line, and the two groups are both only
+0.02-0.03 dB; the per-frame signs are mixed, with losses up to -3.0 dB
(0104) and -1.7 dB (0116) and gains up to +1.6 dB (0166, 0178).  The
pre-registered branch is therefore the second one: **the internal 64 spp
gain does not survive the formal protocol**; internal screening at 64 spp
is not evidence of formal quality and must be unified with the formal
256 spp + denoise + official-metric protocol before any further training
budget.

Along the comparison path the two segments are, descriptively:
- **same 16 internal frames, 64 spp -> formal protocol**: +0.4598 -> +0.0268,
  a drop of **0.4330 dB** - enough on its own to turn the internal candidate
  from pass to fail;
- **same formal protocol, internal frames -> the 20 test frames**:
  +0.0268 -> -0.6605, a drop of **0.6873 dB**.

The protocol change therefore explains the internal pass-to-fail switch, but
the formal test-set negative still involves the view difference; the two
segments cannot be attributed further because the sampling count, denoiser
and views differ together.  Per frame under the formal protocol, 0166 and
0178 still gain about +1.6 dB each while 0104 grows to -3.02 dB: the five
multipliers' defect is that the gain is **view-dependent**, and the formal
average is not enough to deploy.  §4.69's formal rejection stands unchanged.

**Screening rule fixed for later rounds.**  64 spp stays for cheap gradient
checks and early debugging only.  Before any object-training budget, a
candidate and the original light must run the same internal frames through
the complete 256 spp + formal denoise + official foreground mask and scoring
script.  As a cheap guard against the scoring mistakes of this round, each
batch should first replay one frame with a known official foreground score
before the full render.

**Cost.**  One invalid run (unmasked metric, ~100 min across both lights)
plus the valid run (~80 min); the invalid outputs are not used.

### 4.75 Head: sampling efficiency for the compact chandelier (pre-registration)

**Question.**  With the Head original light, the u320 object and the original
loss all fixed, does an **explicit chandelier-ellipse light sampler combined
by multiple importance sampling (MIS) with the existing distribution** reduce
the sampling variance enough to (a) converge to the same brightness at high
sample counts and (b) produce base-color gradients closer to the high-spp
reference at equal wall clock?  This is an equal-time comparison, not a
causal claim: §4.74 did not show that sampling variance causes the GS/NeRF
gap; §4.64 showed the chandelier direction matters for object illumination,
and §4.63 measured the GS-light frozen forward at 975 s vs the NeRF light's
583 s, so a sampler that is both faster and better-conditioned is worth one
round.

**Setup (locked).**  Original light `head_build_180/lp/head_redistributed.pt`,
u320 object (step-2319), original loss `diffuse-12-relativemaxl1-hqq`; only
the environment-light sampling strategy differs between the two arms.  Arm A
is the existing sampler (vMF GS bridge, depth 2, candidate_k 305, chunk
8192).  Arm B adds an explicit sampler over the chandelier ellipse (the
§4.49 support) and combines it with the existing distribution via MIS using
the standard balance heuristic; emission values, geometry, opacity and the
query path are unchanged.  Same seeds and frames.

**Readouts.**
1. **High-sample convergence.**  Render the same frames at a high sample
   count with A and B; the two images must converge to the same brightness
   (per-frame mean and per-pixel relative difference reported, with the
   difference decreasing as spp grows).  If B does not converge to A, the
   MIS weights or the ellipse measure are wrong and the round stops.
2. **Equal-wall-clock gradient quality.**  At a fixed wall-clock budget,
   compute the base-color gradient with each sampler and compare it with a
   high-spp reference gradient (cosine similarity and relative error).
   B must be closer to the reference than A at the same time.

**Decision.**  Enter object training with B only if both readouts pass (same
converged brightness; B's equal-time gradients closer to the high-spp
reference).  Otherwise stop and report; the existing sampler stays.

**Cost.**  Forward and gradient timing at fixed spp plus the high-spp
reference renders; no training.

**Status — forward timing anchor (0016, original light, u320).**  One frame
at 64 / 256 / 1024 spp on the existing sampler: **30.4 s / 120.9 s /
484.0 s** (linear in spp, about 0.47 s per spp), foreground mean luminance
**0.036066 / 0.036029 / 0.036047** (stable to about 0.1%).  The frame mean
therefore already converges by 64 spp; the discriminating signal for the
two samplers will be in the per-pixel difference fields and in the
base-color gradients, not in the mean brightness.  The high-spp reference
for the convergence readout is the 1024-spp render; the equal-wall-clock
arm will compare gradients computed within the same time budget (for
example 64 spp of A vs 232 spp of B if B is 2.75x cheaper per sample, or
A at the budget vs B at the same budget, decided after the sampler
implementation is timed).

**Status — arm B implementation and reading 1.**  Arm B (near-lamp MIS)
samples with probability 0.5 from the full 64-cluster guiding mixture and
0.5 from a restricted mixture over the clusters whose guiding weight
exceeds 10x the median (**16 of 64** clusters for this light), and
`pdf_direction` returns the balance-heuristic mixture pdf; emission,
geometry, opacity and the query path are unchanged.  The hook runs after
the guiding parameters are loaded from the checkpoint (at eval the proposal
is not rebuilt).  **Timing:** this near-lamp sampling change did **not**
shorten the equal-spp wall time, nor reduce the cost of reaching a similar
image error (64 spp: 30.5 vs 30.4 s; 1024 spp: 484.4 vs 484.0 s).  That is
all this frame can say; §4.63's **975 s vs 583 s** are two complete entry
times, and this experiment cannot locate where the time goes (Gaussian
queries, ordering, boundary tests or elsewhere).

Reading 1 (convergence), frame 0016:

| arm | 64 spp vs own 1024 (mean / p95 rel) | 256 spp vs own 1024 | 1024 mean lum |
|---|---|---:|---:|
| A (existing) | 9.32% / 23.2% | 4.44% / 11.0% | 0.036047 |
| B (near MIS) | 9.39% / 23.3% | 4.50% / 11.0% | 0.036073 |

A vs B at 1024 spp: mean relative difference **1.24%** (p95 3.58%), which
is the noise scale of a 1024-spp render itself.  **Within that noise scale
no systematic brightness difference between the arms was detected**; the
finite-sample consistency supports that the implementation is correct, but
"MIS is unbiased" is a stronger statement than this experiment establishes.
The noise-versus-spp curve is essentially identical between the arms: the
near-lamp mixture did not reduce the 64 spp image noise on this frame.
Reading 2 (base color gradients against a 16x64 spp reference) is the
remaining test; if it shows no advantage, the sampler line stops without a
training budget.

### 4.75 Result — no sampling advantage, sampler line closed

**Reading 2 — equal-wall-clock base-color gradients.**  Reference: arm A,
16 x 64 spp averaged gradient (1798 s).  Arms: one 64 spp forward+backward
each (A 112 s, B 118 s).  Agreement with the reference gradient (diffuse
reflectance volume, luminance):

| arm | cosine | relative L2 | top-5% magnitude IoU |
|---|---:|---:|---:|
| A (existing) | **0.7469** | 0.797 | 1.00 |
| B (near MIS) | 0.7460 | **0.726** | 1.00 |

**Reading.**  The two metrics disagree in the second decimal place: B's
relative L2 is about 9% lower, but its cosine is marginally below A's, and
both arms pick exactly the reference's top-5% gradient voxels.  Neither is
a consistent advantage, and the single-seed difference is at the noise
level of one 64-spp gradient (the reference itself is a 16-seed average and
both arms sit at cosine ~0.75 against it).  Combined with reading 1 -
no systematic brightness difference detected within the 1024-spp noise
scale, identical noise-versus-spp slope, and no equal-spp timing change -
the pre-registered condition ("both readouts pass; B's equal-time
gradients closer to the reference") is **not met**.

**Decision.**  **The sampler line closes; no object training is entered and
the existing sampler stays.**  The near-lamp MIS changes the sampling
distribution without reducing the variance, so the §4.63 forward-time
difference (GS light 975 s vs NeRF light 583 s) is not explained by the
near-lamp direction being under-sampled in this mixture, and §4.74 gave no
reason to believe sampling variance is the cause of the quality gap.  The
one-frame, one-seed scope is recorded: a different frame or a much tighter
near set could change the variance readout, but this round found no signal
worth the next budget.

**Cost.**  Forward matrix and gradient arm: about 22 min (A/B at
64/256/1024 spp) plus 33 min (reference and two arm gradients).

### 4.76 Teapot: quality versus training wall clock on the original GS trajectory (pre-registration)

**Question.**  On the original GS Teapot run, how much quality do the last
70 updates buy?  From u250 to u320 the run spent **7 h 25 m**, about **59%**
of the **12.50 h** total; whether capture-light and relight quality are still
rising over that stretch decides where the next budget goes.

**Setup (locked).**  The same trajectory's saved checkpoints in
`teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320`: step-2160
(u160), step-2250 (u250) and step-2319 (u320); original light
`results/teapot_light_estimate_s16/snap_2000.pt`; the 16 internal frames
(positions 4/15/26/37 of each rotation group, the §4.61/§4.62 set); the
formal protocol: **256 spp, box filter, OptiX denoise (no gbuffer), official
foreground metric with `eval_use_mask=True`**, plus sRGB foreground MAE.
No sealed test view is rendered; the formal test set stays for final
acceptance.

**Wall clock (from the training log).**  Run start 15:58:48 (u160, step
2160); step 250 at 18:46:13; step 319 at 02:11:08.  Segments: u160 -> u250
**2 h 47 m 25 s**, u250 -> u320 **7 h 24 m 55 s**, u160 -> u320 **10 h
12 m 20 s**; the u0 -> u160 stretch is the remainder of the 12.50 h total.

**Readouts.**  Per segment (u160->u250, u250->u320, u160->u320): the added
wall clock, the paired per-frame delta PSNR (mean, and split by rotation
group) and the delta MAE, all under the formal protocol at the fixed
original light.  Capture-light only; the relight readout uses the already
recorded §4.4x results (u160 and u320) as a **post-hoc** explanation and is
not re-rendered.

**Decision rules.**  If both capture-light quality (measured here) and the
post-hoc relight both still rise clearly over the last 7 h, the next
engineering budget goes to accelerating late-stage per-update cost.  If the
capture light keeps improving while the relight stalls or degrades, the next
method budget goes to how base colour absorbs capture-light error during
training.

**Cost.**  3 checkpoints x 16 frames at 256 spp + denoise, about 90-100 min
(new renders); no training.

### 4.76 Result — the last 70 updates carry the whole gain

**Levels (16 internal frames, formal protocol, original light):**

| checkpoint | PSNR | MAE |
|---|---:|---:|
| u160 (step 2160) | 26.5237 | 0.027262 |
| u250 (step 2250) | 26.3462 | 0.027530 |
| u320 (step 2319) | **29.5765** | **0.019828** |

**Segments:**

| segment | wall clock | dPSNR (mean, range, wins) | dMAE | per-group dPSNR |
|---|---|---:|---:|---|
| u160 -> u250 | 2 h 47 m 25 s | **-0.178** (-1.53, +2.19, 5/16) | +0.00027 | -0.52 / +0.45 / +0.41 / -1.05 |
| u250 -> u320 | 7 h 24 m 55 s | **+3.230** (+1.60, +4.79, **16/16**) | **-0.0077** | +3.96 / +3.39 / +2.56 / +3.02 |
| u160 -> u320 | 10 h 12 m 20 s | +3.053 (+0.98, +6.80, 16/16) | -0.0074 | +3.44 / +3.83 / +2.97 / +1.98 |

**Reading.**  Within the measured interval, the last 70 updates (u250 ->
u320) - **59% of the 12.50 h total** - buy **+3.23 dB** and a clear MAE drop
on the internal frames, with **16/16 frames better in every rotation group**
(groups +2.6 to +4.0 dB).  The preceding segment (u160 -> u250, **90
updates**, 2 h 47 m) shows no net gain on this protocol: the endpoint mean
falls 0.178 dB, only 5/16 frames improve, and the groups split in sign; it
may still have provided the initialisation the later optimisation needed.
The sampling points are three, so the curve is **flat at u160 -> u250 and
strongly rising at u250 -> u320**; "almost all of the gain" is a statement
about this measured interval, not about the whole schedule.

**Relight (post-hoc, no new renders).**  The recorded three-environment
relight mean is 24.2874 dB at u160 and 27.3344 dB at u320
(**+3.047 dB** over the same window); no u250 relight exists, so the last-70
segment cannot be isolated in relight.  The capture-light gain over
u160 -> u320 (+3.05 dB) and the relight gain (+3.05 dB) coincide in
magnitude, but the middle segment's flat capture light means relight could
in principle have behaved differently there; what the data support is:
**the last segment clearly improves the capture light, and relight improves
in the same direction over the longer u160 -> u320 window.**

**Decision (pre-registered branch).**  Capture-light quality clearly rises
over the last 7 h, and the available relight window rises in the same
direction; the "capture light improves while relight stalls" branch is not
what the data show.  The justified next step is to **keep and accelerate
the late-stage per-update cost** (7 h 25 m for 70 updates).  The 70-step
gain does **not** extrapolate beyond u320: deciding whether further
training could close the NeRF gap would need denser quality readings inside
the last segment, which this round does not provide.

**Caveats.**  Internal frames only (no sealed test view).  The relight
comparison is post-hoc, at the earlier eval protocol, and lacks u250.  The
wall-clock segments come from the training log (step 2160 at 15:58:48,
step 250 at 18:46:13, step 319 at 02:11:08) and the 12.50 h total.

### 4.77 Teapot: where do the 7 h 25 m go? (pre-registration)

**Question.**  Only one question: where is the time of the expensive tail
spent?  The engineering basis is fixed (7 h 25 m for 70 updates, 59% of
12.50 h; +3.230 dB on the internal capture light, 16/16 frames, MAE
0.02753 -> 0.01983), and the aim is to turn "keep the speed advantage" into
an allocatable time budget.  The formal gaps remain Teapot relight ~1.77 dB
and novel ~2.00 dB.

**Step 1 — reconstruct the end-segment schedule from the logs.**  Stages by
the actual resolution / spp / enabled optimiser parameters; per stage, the
step count, the median per-step wall time and the cumulative wall time.
Preliminary read from `tools/gs_u320_train.log`: the run rescales from 0.25
to **0.5 at trainer step 2255/2256** (SDF step 255/256), so u250 -> u320
contains **5 steps at 0.25 (548 s total)** and **64 steps at 0.5**; the 0.5
stage runs at **~408 s/step** (256->280 408 s, 280->300 407 s, 300->319
408 s, from the step timestamps), i.e. **~26,150 s = 97.9% of the segment**.
The 0.25 stage in the earlier segment runs at ~112 s/step (160->250: 90
steps in 2 h 47 m 25 s).  The 7 h 25 m therefore is almost entirely the
0.5-resolution stage, not the rescale or the 0.25 steps.

**Step 2 — replay one complete update in the largest stage.**  Fixed
checkpoint (the 0.5-stage entry, step 2256 or a later 0.5 checkpoint), fixed
view, seed and effective query configuration; after warmup record the
whole-step wall time, then attribute it to forward shading, the GS query
and its related backward, the SDF/material backward, and the optimiser
update.  GPU phase timings must be synchronised and compared against the
**uninstrumented whole-step time**, so asynchronous waits are not counted
twice.  This measures the **Teapot training entry**; the Head 975 s vs
583 s figures are another scene's frozen forward and do not substitute.

**Step 3 — one equivalent optimisation of the largest changeable item.**
Paired same-input checks of the forward, the loss, the base-colour and SDF
gradients, and the parameter change after one step; the gain is reported as
**seconds saved per step x actually benefited steps** (e.g. 1 min/step over
70 steps = 70 min; if only one stage benefits, only that stage is counted).

**Decision.**  If a clean equivalent optimisation exists for the dominant
item, report the per-step saving and the total for the end segment and hand
it to the next engineering budget; if the dominant item is not safely
reducible without changing the update result, record the breakdown and stop.

**Cost.**  Two short trainer replays (2-3 steps each) plus the paired
one-step checks; no full training.

### 4.77 Result — the two phases, and an attribution that does not add up

**Step 1 (schedule).**  The u250 -> u320 segment contains **5 steps at
scale 0.25 (548 s)**, the rescale and first 0.5 step (458 s), and **63 steps
at scale 0.5 at ~408 s/step (25,690 s)**; the 0.5 stage is **98% of the
7 h 25 m**.  Step 1 therefore identifies the 0.5-resolution stage as the
target, not the rescale or the 0.25 steps.  **Step accounting:** the log
timestamps are written when each step completes; from step 2250 (18:46:13)
to step 2319 (02:11:08) there are **69 updates = 5 + 1 + 63**, and
548 + 458 + 25,690 = 26,696 s agrees with the 26,695 s segment total to
within 1 s of timestamp rounding.  Until that convention is re-verified,
speed gains are extrapolated from the **63 measured regular updates**, not
from a nominal 70.

**Step 2 (instrumented replay of the 0.5 stage).**  Three-step replay from
step 2260 with `PAIR_TIMING=1` (the built-in phase timers; peak memory
3.23 GB, so memory is not the constraint):

| step | render | backward | total (loss part) | full step (from log) |
|---|---:|---:|---:|---:|
| 261 | 236.10 s | 152.66 s | 392.41 s | ~408 s |
| 262 | 235.73 s | 152.83 s | 392.01 s | ~408 s |

Each step issues **30 GS query calls with 259.58 M rays** (active ~equal).
The optimizer update and parameter write-back are the ~16 s residual.
**Forward render ~58%, backward ~38%, optimizer/rest ~4%.**

**Query microbenchmark (standalone, synchronised).**  Real rays captured
from the same query path (16.77 M rays, candidate mean ~215 vs the
training's ~208) timed through `gs_env_op`: 2.31 / 4.63 / 18.56 s at 2.1 /
4.2 / 16.8 M rays — **perfectly linear at ~1.105 s per Mray** with no fixed
overhead; forward+backward 48.6 s at 16.8 M (backward ~30.1 s, ~1.79
s/Mray).

**The attribution does not close.**  Scaled by the step's 259.58 M rays, the
standalone numbers imply **~287 s of query alone in the forward and ~465 s
in the backward** — both larger than the measured whole phases (236 s /
153 s).  The standalone measurement therefore overestimates the query's
in-situ cost by a factor of at least ~1.2x forward and ~3x backward; the
likely causes are ray-distribution differences between the eval capture and
the training batches, the custom op's backward doing more work than the
frozen-light training backward, and the absence of overlap in the
sync-per-call benchmark.  Per the pre-registered rule (GPU phase numbers
must be compared against the uninstrumented whole-step time), this
standalone number **cannot be used as an additive attribution**; what the
data support is the phase split (forward ~236 s, backward ~153 s) and that
the query path is plausibly the dominant component inside both, without a
defensible exact share.

**Step 3 (not executed).**  Without an additive query share no single
"largest changeable item" can be nominated under the pre-registered rule,
and no equivalent optimisation was attempted.  The next step, if this line
continues, is an **in-situ** measurement: CUDA events inside the custom op
(forward and backward) accumulated per step and compared with the
uninstrumented step, or a working profiler on this torch version (CUDA-only
activities fail to start here; the CPU+CUDA profiler OOMs during the
backward).  Only after that can a candidate optimisation be checked for
equivalence and its saving counted as seconds/step x benefited steps.

### 4.78 Teapot: in-situ query timing on one pre-warmed update (pre-registration)

**Question and deliverable.**  One pre-warmed 0.5-stage update, fixed
checkpoint (step 2260), camera and seed, to decide whether the next
engineering effort goes to the **forward query**, the **backward query**, or
another part of the integrator.  The deliverable is that concrete choice,
accepted only if an equivalent implementation is paired and the whole-step
saving is measured.

**Check 1 — do the microbenchmark and the training do the same work?**  Per
whole step and per phase, record the `gs_env_op` call count, input and
active ray counts, which gradients are actually requested, and whether the
backward re-executes the forward query.  From the op source: the forward
runs in 65,536-ray chunks; the backward **re-executes `query_indexed` in
32,768-ray chunks** and requests `(dL/do, dL/dd)` plus `dL/dsh` only when
the light is trainable (`gs.sh.requires_grad`), which is false in this
frozen-light training.  The denominator is checked before any per-million-ray
comparison.

**Check 2 — how much device time does the query take in the real run?**
Paired CUDA events on the submitting stream around the forward query and
around the backward chunk loop, recorded **without per-call synchronisation**
and read once after the step; the phase and stream id are kept.  If the
intervals overlap, both the cumulative duration and the overlap are
reported.  Event intervals can contain interleaved work and are not directly
savable wall time.

**Check 3 — does instrumentation change the update?**  The same step with
events on and off: whole-step wall time, loss, and the one-step parameter
change (SDF and albedo tensors at the end) must agree.  The original
evaluation boundaries are kept; Dr.Jit defers and fuses computation and is
asynchronous by default, so no per-reading sync is introduced.

**Decision.**  Choose the largest item that is safely reducible without
changing the update; implement the equivalent version; accept by the
**whole-step seconds saved x the 63 measured regular updates** (e.g. 30 s
per step over 63 steps = 31.5 min).  If no item qualifies, record the
breakdown and stop.

**Cost.**  Two short replays (events off/on), 2-3 steps each; no training.

### 4.78 Result — the forward query is the item

**Check 1 (same work?).**  In situ, one 0.5-stage step issues **30 forward
query calls / 259.58 M rays** (identical to the `q_calls` / `q_rays`
counters) and **6 backward query calls / 51.9 M rays**; the backward
requests `(dL/do, dL/dd)` only (`gs.sh.requires_grad` is False with the
frozen light).  The backward re-executes the forward query in 32,768-ray
chunks, but on only a subset of the forward rays (51.9 M of 259.6 M), which
is consistent with `render_aggregate` keeping the gradient only through the
last render batch.  Per million rays the in-situ forward query costs
**1.111 s/Mray** against the standalone benchmark's **1.105 s/Mray**
(0.5% apart): the two measure the same work.

**Check 2 (device time in the real run).**  Paired CUDA events on stream 0,
one stream, no overlap, read after the step:

| phase | calls/step | rays/step | device time/step | share of 408 s step |
|---|---:|---:|---:|---:|
| forward query | 30 | 259.58 M | **288.4 s** | 70.7% |
| backward query | 6 | 51.9 M | **93.2 s** | 22.8% |
| everything else (SDF sampling, shading, optimizer) | - | - | ~26 s | ~6.4% |

The earlier paradox (scaled standalone 287 s > "render 236 s") is
resolved: the `[timing]` render is a CPU wall time that does **not wait for
GPU completion**, so the query's device work extends past the render window
into the backward window.  The event totals (288.4 + 93.2 = 381.6 s) are
therefore cumulative device time on one stream, not savable wall; they sum
to 94% of the 408 s step.

**Check 3 (inertness).**  Events on vs off, same checkpoint/steps/seeds:
render 237.26 / 236.02 s vs 236.10 / 235.73 s, backward 153.30 / 152.80 s vs
152.66 / 152.83 s; the one-step parameter change agrees to max 1.77e-5 (SDF)
and 2.81e-5 (base colour).  Those residuals are at GPU run-to-run
nondeterminism level; an off-vs-off control would be needed to prove
bit-equality, but the instrumentation neither forces synchronisation nor
changes the loss path.

**Choice (deliverable).**  The **forward query** is the single largest item
(288.4 s/step, 70.7%), followed by the backward query (93.2 s, 22.8%); the
integrator's other work is ~26 s.  The next engineering turn should target
the forward query, with the equivalent-implementation check accepted by
whole-step seconds saved x 63 regular updates.  To pick a safely reducible
sub-op inside the query, the next measurement is a second level of paired
events around the query's own stages (candidate selection, top-k ordering,
support/hit and density evaluation, gather/emission), since the chunked
forward already shows no fixed-overhead component (standalone scaling is
linear at 1.105 s/Mray).

### 4.79 Teapot: one equivalent speedup inside the forward query (pre-registration)

**Question.**  Deliver one actual speedup inside the GS forward query with
the numerical behaviour preserved (same candidate set, depth-2 hit order,
tie handling; no change to the light representation).  This is a time
budget, not a PSNR claim: even a successful equivalent optimisation cannot
be recorded as a quality improvement; its value is the wall clock left for
a later real improvement.

**Budget arithmetic.**  The forward query costs 288.4 s/step; saving 30 s
per step needs a **10.4%** reduction of it, and 30 s over the **63 measured
regular updates** is **31.5 min**.  If a sub-item holds a quarter of the
forward query and is halved, the saving is about **36 s/step, 38 min** over
63 steps.  Actual gains are accepted only from the whole-step replay.

**Step 1 — split the query by its real code boundaries.**  The query module
already exposes `GS_QUERY_PROFILE` with paired events at its natural
boundaries: `select` (candidate index), `prep` (rotation matrices, gathers,
support/hit, density/alpha), `sort` (top-k ordering) and `loop` (emission
gather and composition), plus `fallback`.  Measure on the captured real
training rays at the effective **candidate_k 297, max_depth 2** and the
production chunking; then confirm the most expensive item inside a full
update with the §4.78 event scheme.

**Step 2 — change only the measured most expensive item that preserves
behaviour.**  If the cost is in repeatedly building frozen-Gaussian
scale/rotation/opacity quantities, check whether they can be precomputed
once per light file and pose; if it is in candidate filtering or ordering,
check duplicate indexing and intermediate tensor movement.  The candidate
set, the depth-2 hit order and tie handling stay exactly as they are, so a
speedup cannot hide a change of the light representation.

**Step 3 — accept with a full update.**  Fixed checkpoint, camera and seed;
compare per-ray radiance, the gradients with respect to the ray origin and
direction, and the one-step base-colour and SDF changes.  Two replays of the
**unmodified** implementation estimate the natural run-to-run variation;
the optimised version is judged against that band.  Report the **paired
uninstrumented whole-step wall time** and the gain over the 63 verified
regular updates.

**Cost.**  The sub-stage profile on the captured batch plus a few paired
replays; no full training.

### 4.79 Result (in progress) — quaternion rotation, bit-identical, 15%

**Sub-stage split of the forward query** (paired events at the module's own
boundaries, server-session totals over the captured-ray benchmark at
candidate_k 297 / depth 2):

| stage | device time (session) | share |
|---|---:|---:|
| select (candidate index) | 37.5 s | 17.0% |
| prep_gather (rot build + cg/sg/rg/og gathers) | 20.2 s | 9.1% |
| prep_shg (all-candidate emission coefficients) | 1.9 s | 0.9% |
| **prep_einsum (ray -> Gaussian local frame)** | **78.9 s** | **35.7%** |
| prep_hitdensity (support/hit + density/alpha) | 34.6 s | 15.7% |
| sort (top-k) | 6.5 s | 2.9% |
| loop (emission gather/composition) | 32.5 s | 14.7% |
| gather total (sum of the chunk stages) | 182.7 s | - |

The largest item is the local-frame contraction, not the all-candidate
emission gather: dropping `sh[idx]` (the lazy-shg idea) would save only
1.9 s and was rejected.

**Equivalent candidates tested on the captured real rays** (16.77 M rays,
effective candidate count ~208; base run 18.64 s):

| variant | time | ratio | per-ray difference |
|---|---:|---:|---:|
| einsum (base) | 18.64 s | 1.000 | - |
| batched `bmm` form | 22.66 s | 1.225 | bit-identical (max 0) |
| cached rotation matrix per query | 17.81 s | 0.955 | bit-identical (max 0) |
| **quaternion rotation of the candidate vector** | **15.84 s** | **0.850** | **bit-identical (max 0)** |

The quaternion form replaces the per-candidate 3x3 rotation-matrix gather
(9 floats) with the local quaternion (4 floats) and two cross products,
using the conjugation of `quat_to_matrix`'s convention (`v^T M = M^T v`);
it reproduces the base output exactly over all 16.8 M rays.  At 15% of the
forward query it is worth about 43 s per step and 45 min over the 63
regular updates if the full-step replay confirms it.  The full-step
acceptance (two unmodified replays and one quaternion replay from step
2260, same camera/seed) is running.

### 4.79 Result — accepted: -62 s per step, -15.2%, bit-identical

**Full-step paired replay** (step 2260, same camera/seed; `PAIR_TIMING`
phase timers; two unmodified replays vs one quaternion replay):

| run | render | backward | loss part | peak mem |
|---|---:|---:|---:|---:|
| off1 | 236.10 / 235.70 s | 152.71 / 152.78 s | 392.35 / 391.93 s | 3.23 GB |
| off2 | 235.93 / 236.05 s | 152.87 / 152.90 s | 392.28 / 392.38 s | 3.23 GB |
| **quat** | **199.91 / 199.77 s** | **127.29 / 127.32 s** | **330.73 / 330.53 s** | **2.87 GB** |

Natural run-to-run variation (off1 vs off2) is ~0.2 s; the quaternion run
is **36.1 s faster in the forward, 25.5 s in the backward, ~61.7 s in the
loss part**, i.e. **~62 s per full step (~408 -> ~346 s, -15.2%)** once the
unchanged optimizer/residual (~16 s) is added.  Peak memory also falls from
3.23 to 2.87 GB.  Over the **63 measured regular updates** this is about
**65 min** of the 7 h 25 m end segment.

**Equivalence.**  Per-ray output on 16.77 M real training rays is
bit-identical (max |dL| = 0).  One-step parameter changes (step 2262):
SDF max 2.15e-5 (ref-quat) versus 4.11e-5 (ref-off) and 4.11e-5 (off-quat);
base colour max 2.81e-5 versus 2.81e-5 and 2.14e-5 - the quaternion run
sits inside the natural run-to-run band, and the off-off diff is the same
order as off-quat.  The candidate set, depth-2 hit order and tie handling
are unchanged; only the algebra of the same local-frame contraction
changed.

**Adoption.**  The implementation is `GS_QUAT_ROT=1` in
`gs_env/query.py` (default off, so existing runs are untouched); for the
next Teapot end-stage training it should be enabled.  This is a time
budget only: it cannot be recorded as a PSNR gain, and the formal quality
numbers (Teapot relight 27.3344, novel 27.7021; gaps 1.77 / 2.00 dB) are
unchanged.  Its value is the wall clock (about an hour of the tail) that a
later quality change can spend.

### 4.80 Teapot: ten extra updates at the recovered budget (pre-registration)

**Question and budget.**  Continue the original trajectory from u320 to
**u330** with the same method, enabling only the quaternion query.  At
346 s/step ten updates cost about **57 min 40 s**, inside the ~65 min
released by §4.79.  §4.76 measured +3.23 dB over u250 -> u320 but says
nothing about the marginal return after u320; that slope is not
extrapolated.

**Setup (locked).**  Resume from the u320 run's `step-2319` state
(optimizer, LR schedule via `load_scheduler: true`, and the same
`get_param_dict` export path as u320 - no EMA is configured and
`load_mean_step` 30511 is not reached).  The light, loss, 0.5 resolution
and sampling settings stay as in the end stage; only `GS_QUAT_ROT=1` is
enabled.  Ten updates take the run to `max_num_iterations 2330`.

**Readouts.**  One pre-selected endpoint (u330), not a scan of intermediate
steps.  First, the fixed internal views paired against u320 under the
formal **256 spp + denoise + foreground mask** protocol, split into the
lamp-visible and no-measurable-lamp groups, against the existing **+0.10
dB** internal budget line.  Only if that passes: the locked formal novel
views and the three-environment relight.  Report the **measured gain of the
ten steps** and the **projected whole-trajectory wall clock** separately;
the latter needs a normal-prefix run before it can be claimed.

**Decision.**  The final judgement is centred on relight.  If both the
capture light and relight rise, this is the project's first direct
demonstration of turning query acceleration into an equal-budget quality
gain.  If only the capture light rises, or both plateau, the extra-steps
line ends and the ~1 h margin goes to material recovery.  Formal baseline
stays relight **27.3344**, novel **27.7021**.

**Cost.**  Ten training updates (~58 min) plus the internal render; formal
novel/relight only on pass.

### 4.80 Result — the +10 steps are invalid: the schedule changes at mi_step 320

**Run.**  Ten updates from step-2319 to `step-000002329` with `GS_QUAT_ROT=1`
(SDF steps 320-329, ten updates).  Per step the loss part is **331.1 s**
(render 200.1 s, backward 127.6 s, peak memory 2.87 GB), and the
step-to-step interval is **331.7 s**; the run started 21:39:26, the first
update completed 21:45:05 and the last at 22:34:50, i.e. **55 min 24 s
including load**.  The 347 s/step pre-registration estimate (58 min) was
slightly conservative; the 16 s residual assumed there is about 0.5 s in
this replay, because the original trajectory's 408 s average also carries
periodic evaluation/checkpoint overheads that a ten-step continuation does
not.  The internal evaluation took about 35 min.

**Internal evaluation (16 frames, formal protocol, u330 vs u320):**

| | u320 | u330 | delta |
|---|---:|---:|---:|
| PSNR | 29.5765 | 25.6873 | **-3.889** |
| MAE | 0.01983 | 0.03114 | +0.01131 |
| lamp-visible (11 frames) | - | - | **-3.306** |
| no-measurable-lamp (5 frames) | - | - | **-5.172** |

**0 of 16 frames improve; every rotation group degrades.**  The budget line
is missed by a wide margin.

**Cause (from the run log).**  The learning-rate schedule has a **stage
boundary at mi_step 320**, which is exactly where the original run ended.
The update at step 320 used SDF LR 5.081e-5; after it the schedule assigned
step 321 onwards SDF **1e-3** (**x19.7, about 1.29 orders of magnitude**),
base colour 0.02 -> 0.015, roughness 0.02 -> **4.05e-4** (x0.02).  All three
learning-rate groups changed together, so the observed -3.889 dB **cannot
be attributed to the SDF learning rate alone**; the parameter step sizes in
the log (tail ~5e-9 vs ~2.8e-4 here) reflect the learning rate together
with gradient magnitudes and optimiser state, not a pure ratio.  What the
evidence establishes is that steps 321-329 ran in a different optimisation
regime from the endpoint, so this was not a same-method continuation: the
method's schedule was defined to stop at 320.

**What this experiment does and does not say.**  It confirms the
acceleration (331 s/step measured, matching the projection) and shows that
a naive "+10 steps" at the next stage's learning rates destroys the
reconstruction (-3.89 dB, all frames and groups).  It **does not** answer
the marginal-return question: a faithful continuation must hold the
step-319 learning rates (SDF 5.081e-5, base colour 0.02, roughness 0.02)
constant for the extra steps.  That corrected run would cost another
~50 min training plus ~35 min internal evaluation, which is beyond the
65-min budget already spent on this invalid attempt.

**Decision status.**  Neither pre-registered branch applies: this is a
protocol failure, not a plateau.  Options: (a) authorise one corrected
constant-LR continuation and its internal evaluation, then apply the
+0.10 dB line and relight check as pre-registered; or (b) end the
extra-steps line here and keep the acceleration budget for material
recovery.  Formal baseline unchanged: relight 27.3344, novel 27.7021.

### 4.80 correction — constant endpoint-LR extension (authorised)

**Design.**  Option (a) was authorised.  The corrected run resumes from the
original `step-000002319`, keeps the optimiser state, step numbering and
sampling, and holds the **endpoint learning rates constant** for the ten
updates: SDF **5.081e-5**, base colour **0.02**, roughness **0.02**, with
`GS_QUAT_ROT=1`.  It is recorded as "endpoint-LR constant ten-step
extension", a new policy, not as the original schedule.  A per-update
assertion (`SDF_PIN_LR`) checks the three effective learning rates before
every optimiser update and stops at the first mismatch; the run also logs
`spp_per_batch` and the three applied rates at every step, so the
resolution/spp/trainable-parameter check is visible from the first update
instead of after ten steps.

**Readout.**  Only the pre-selected u330 endpoint is evaluated, on the same
16 internal frames under the formal 256 spp + denoise + foreground-mask
protocol, against the **+0.10 dB mean line with both lamp groups held**.
Formal novel views and the three-environment relight follow only on pass;
otherwise the extra-steps branch ends.  The cost of this run and of the
invalid §4.80 attempt both count in the research budget.

### 4.80 Result (corrected) — extra steps do not pay: -0.68 dB

**Run.**  All ten updates (mi_step 320-329) passed the pinned-LR assertion:
SDF 5.081e-5, base colour 0.02, roughness 0.02, `spp_per_batch` 256;
per-step loss part 331.6 s, peak 2.87 GB; 09:48:25 -> 10:43:56, **55 min
31 s including load**, checkpoint `step-000002329`.

**Internal evaluation (u330 pinned vs u320, formal protocol):**

| | u320 | u330-pinned | delta |
|---|---:|---:|---:|
| PSNR | 29.5765 | 28.8933 | **-0.6832** |
| MAE | 0.01983 | 0.02205 | +0.00222 |
| lamp-visible (11 frames) | - | - | **-0.5230** |
| no-measurable-lamp (5 frames) | - | - | **-1.0356** |

Only **2 of 16** frames improve (0078 +0.076, 0178 +0.225); every other
frame and both lamp groups lose.  The +0.10 dB line is missed by
0.78 dB.  The naive-§4.80 result was -3.889 dB, so the schedule boundary
accounted for most of that damage, but the constant-endpoint-LR extension
is still clearly negative.

**Decision.**  The extra-steps branch **ends**, with the reading tightened:
**under the locked ten-step constant-LR extension, u320 is better than
u330** - not a general claim that u320 is a local optimum.  Comparing the
two continuations, holding the learning rates recovered about **3.21 dB**
of the naive run's loss, so the schedule switch dominated the first result.
Only two endpoints were compared and the three learning-rate groups changed
together, so the experiments cannot locate a best intermediate step or
attribute the difference to the SDF learning rate alone.  The quaternion
acceleration stands independently.  No formal novel/relight is run (only on
pass), so no "same-wall-clock gain" claim can be made; the accelerated
query's ~1 h is released to the material line instead.  Total
research-budget accounting: the invalid naive attempt (~55 min training +
~35 min eval) and the corrected attempt (~56 min training + ~35 min eval)
both count.

### 4.81 Teapot: base-colour spatial distribution versus global scale (pre-registration)

**Question.**  On Teapot, how much of the relight gap can be recovered by
the **spatial distribution** of the base colour, and how much by its
**global per-channel means**?  §4.14 showed a diagnostic value for a global
gain; §4.37-38 showed the training rule cannot reliably pick that scale;
the native albedo-swap evidence (1.90 dB) comes from Head.  If Teapot's
recoverable gain depends mainly on the global scale, designing local
material regularisers has no basis.

**Four cells (zero training).**  Two existing endpoints: GS u320
(`teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320`, step-2319,
256^3 base colour) and the complete NeRF Teapot
(`teapot-unirough-0.2_bedroom_v2`, step-2010, 64^3 base colour).  GS
geometry and roughness stay fixed; the environment is the common lythwood
relight; only the diffuse base colour changes.  At the GS surface points
the per-channel means are `mean_gs`, `mean_nerf`; the spatial factor is the
per-point colour divided by its own mean.  Cells:

| cell | spatial | mean |
|---|---|---|
| A | GS | GS (identity, closure) |
| B | GS | NeRF (global scale/tone only) |
| C | NeRF | GS (spatial only, GS mean held) |
| D | NeRF | NeRF (full swap) |

B = GS grid x (mean_nerf / mean_gs); C = transferred NeRF grid x (mean_gs /
mean_nerf), where the transferred grid is built by the §4.51 SDF
correspondence onto the GS geometry.  The primary readouts are **C - A and
D - B** (spatial at fixed mean); B - A and D - A are secondary.

**Protocol.**  Four fixed lythwood relight cameras (0000/0006/0012/0018,
the §4.50/§4.51 set), 256 spp, seeds 0/1, the same foreground masks and
metric.  Zero training; the NeRF base colour is a diagnostic only; the
four cells are not assumed additive.

**Decision.**  If C - A and D - B both improve stably across the
pre-selected cameras, the next material budget goes to methods that
constrain the local base colour with training observations.  If mainly
B - A improves, the problem is material scale.  If even D - A shows no
material gain, the Head-to-Teapot material assumption must be revisited.
Formal Teapot scores stay 27.3344 relight / 27.7021 novel.

**Cost.**  The transfer plus four cells x four cameras x two seeds at
256 spp, about 60-70 min of rendering.

### 4.81 Result — with the stored 64^3 material asset, only the global scale helps

**Provenance correction (added after §4.84).**  The 64^3 NeRF-side asset is
**not** the complete Nov-13 endpoint: it is `step-000002010` written by the
Nov-15 07:27 `teapot_fixed_nerflight` run at **scale 0.125 after 10
Mitsuba updates** (config mtime 2026-11-15 07:27:52, checkpoint 07:37).  The
four cells below therefore measure **the stored 64^3 material asset**, and
the attribution to the complete NeRF base colour is **retracted**.  The
A-E scores, the C-E control and the GS self-64^3 control stand as measured;
the mechanism statements are scoped to that asset and these four cameras.

**Means and gains.**  Surface band 683,351 voxels, 683,116 valid (99.95%);
`mean_gs = [0.664, 0.634, 0.371]` (identical to the §4.49 recorded GS albedo
band means), `mean_nerf = [0.648, 0.642, 0.407]`.  Cell gains per channel:
B x [0.9757, 1.0131, 1.0984], C x [1.0249, 0.9871, 0.9104].

**Per-camera PSNR (mean of seeds 0/1, lythwood relight, 256 spp):**

| camera | A (GS/GS) | B (GS/nerf mean) | C (nerf spatial/GS mean) | D (full swap) | C-A | D-B | B-A | D-A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0000 | 26.659 | 26.731 | 25.619 | 25.486 | -1.040 | -1.245 | +0.072 | -1.173 |
| 0006 | 26.395 | 26.864 | 23.144 | 22.211 | -3.251 | -4.653 | +0.469 | -4.184 |
| 0012 | 24.621 | 24.879 | 24.090 | 23.695 | -0.531 | -1.184 | +0.258 | -0.926 |
| 0018 | 27.526 | 27.735 | 26.221 | 25.893 | -1.305 | -1.842 | +0.209 | -1.633 |
| **mean** | **26.300** | **26.552** | **24.768** | **24.321** | **-1.532** | **-2.231** | **+0.252** | **-1.979** |

**Reading against the decision rule.**  The primary spatial readouts are
**negative on all four cameras**: C-A **-1.53 dB**, D-B **-2.23 dB**.  The
full swap is **-1.98 dB** relative to the GS albedo, so on Teapot **the
stored 64^3 material asset** transferred onto the GS geometry is **worse**,
not better - the Head result (+1.90 dB) does not transfer to this scene
under this protocol for this asset (the complete-endpoint attribution is
retracted above).  The only cell better than A keeps the **GS spatial distribution and swaps in
the NeRF channel means** (B-A **+0.252 dB, 4/4 cameras**); the same mean
change applied to the NeRF spatial distribution goes the other way
(**D-C = -0.447 dB, 0/4 cameras**), a **0.699 dB** difference between the
two spatial worlds.  The **0.252 dB** is therefore the only combination
better than A on these four diagnostic views and this GS object; its gain
`x[0.9757, 1.0131, 1.0984]` also changes the tone, is a different
intervention from §4.14's uniform x1.10, and is neither a gain obtained
from training observations nor a quantitative "calibration share" of the
1.77 dB formal gap.

**GS self-resampling control (added).**  To separate the transfer/resolution
effect from the NeRF distribution, cell **E** passes the GS's own base
colour through the same 64^3 representation (downsample to 64^3, upsample
back with the same interpolation, restore the GS channel means on the same
band) and is rendered at the same four cameras.  Its hit-point means are
also read back on the commonly visible surface points, since the locked
means are near-surface **voxel** means while rendering samples **hit
points**.  If E loses close to C-A, part of the swap degradation is
reproducible by resolution and transfer; if E stays near A, the GS local
base colour is kept and the next diagnostic turns to **roughness/specular**
on Teapot (learned roughness vs the known uniform 0.2, GT only as a
mechanism reference).

**Budget decision (now fixed).**  The quaternion acceleration is kept, the
local base-colour regulariser is deferred, and RGB gain scanning stops.
Cell E decides whether the ~1 h training margin goes to specular material
recovery.

### 4.82 Result — the 64^3 path itself costs -0.57 dB; the stored asset adds ~-0.96

**Provenance note.**  The NeRF-side grids are the same stored 64^3 asset as
§4.81 (Nov-15 `teapot_fixed_nerflight`, 10 updates, scale 0.125); the
attribution is retracted there.  The GS self-roundtrip control below is
independent of that asset.

**Cell E.**  The GS base colour sampled to 64^3 (`mean64 = [0.6556, 0.6272,
0.3774]`), upsampled at the GS band and re-scaled to the GS means (gain
[1.0128, 1.0109, 0.9824]), rendered at the same four cameras/seeds:

| camera | A | E | C | E-A | C-A |
|---|---:|---:|---:|---:|---:|
| 0000 | 26.659 | 26.410 | 25.619 | -0.249 | -1.040 |
| 0006 | 26.395 | 24.927 | 23.144 | -1.469 | -3.251 |
| 0012 | 24.621 | 24.423 | 24.090 | -0.198 | -0.531 |
| 0018 | 27.526 | 27.172 | 26.221 | -0.354 | -1.305 |
| **mean** | 26.300 | **25.733** | **24.768** | **-0.567** | **-1.532** |

**Reading.**  The most useful comparison is **C - E**: both cells pass
through the 64^3 path and both restore the GS voxel-band channel means, so
the only difference is the spatial distribution, and the NeRF distribution
still degrades **all four cameras by -0.965 dB on average**.  That is enough
to pause the "NeRF-style local base colour improves Teapot" route.  The
GS's own roundtrip reproduced about **37%** of the original PSNR drop
(E-A -0.567 against C-A -1.532); the remaining **0.965 dB** is the measured
difference between the two constructions and still contains cross-surface
transfer and visible-region colour changes, so it cannot all be attributed
to local texture.  The **B-A +0.252 dB remains valid as the rendering result
of that intervention**; the hit-point/voxel-mean difference limits its
interpretation - the RGB gain derived from NeRF voxel means works on the
four diagnostic cameras, but no training-side rule can independently select
it.  **The base-colour branch closes here.**

**Hit-point versus voxel means.**  On the commonly visible hit points of
the four cameras the rendered base colours are, per channel (R,G,B):

| grid | 0000 | 0006 | 0012 | 0018 |
|---|---|---|---|---|
| A | .788/.744/.295 | .727/.683/.277 | .729/.683/.275 | .764/.717/.282 |
| E | .765/.722/.300 | .663/.633/.333 | .716/.671/.283 | .744/.698/.286 |
| C | .681/.650/.320 | .622/.596/.379 | .687/.653/.321 | .680/.650/.323 |
| D | .664/.659/.352 | .607/.604/.416 | .670/.662/.353 | .664/.659/.354 |

The locked band means `[0.664, 0.634, 0.371]` are **voxel** means; the
rendered **hit-point** means of A are substantially redder/brighter in R
(.73-.79) and darker in B (.28-.30), so B's gain `x[0.9757, 1.0131,
1.0984]` is defined on a different population than the one the renderer
uses.  This does not create a positive spatial direction, but it means the
0.252 dB cannot be treated as a calibrated scale either.

**Budget outcome.**  Keeping the quaternion acceleration; the local
base-colour regulariser stays deferred; the ~1 h margin is best spent on
the remaining material lever, **roughness/specular** (learned roughness vs
the known uniform 0.2, GT as a mechanism reference), since base colour has
no positive direction on Teapot after this control.

### 4.83 Teapot: does the truth roughness improve specular and the foreground? (pre-registration)

**Question.**  With the same GS geometry, base colour and common lighting,
does replacing the learned roughness with the asset's truth **0.2** make
specular more accurate, and does that gain carry the official foreground
PSNR?

**Single change.**  A keeps the learned roughness (the GS endpoint's
constant volume reads **0.3097**); B sets the same BSDF `roughness`
parameter to the constant **0.2**.  A's hit-point roughness is recorded as
p10/median/p90 (constant by construction) and B's read-back is confirmed to
be 0.2 before rendering.

**Paired renders.**  Four lythwood cameras (0000/0006/0012/0018), 256 spp,
two paired seeds, identical entry, filter and scoring to §4.81; A is
re-rendered in the same session so that the bright/rest masks use the same
images.

**Readouts.**  Per camera and seed, the official foreground **ΔPSNR and
ΔMAE**.  Auxiliary: a fixed mask of the top 10% observed foreground
luminance (linear), with the bright-region and rest-of-foreground error
changes reported separately; the mask measures bright-area behaviour and
may include bright diffuse regions.

**Decision.**  Only if the bright-region error falls **and** the full
foreground improves stably across most cameras and both seeds does the next
step study "shared roughness estimated from training observations only".
If only the bright region improves, the result is recorded as a specular
diagnostic.  If even the truth replacement gives no overall gain, this
single-intervention line ends.  In all cases **0.2 is not used as a formal
method input**.

**Cost.**  Sixteen renders (two cells x four cameras x two seeds) at
256 spp, about 35 min; zero training.

### 4.83 Result — truth roughness fixes specular but not the foreground

**Setup check.**  Learned roughness **0.3097** (constant volume; hit-point
p10/median/p90 all 0.3097); cell B's read-back confirmed **0.2000** before
rendering.

**Per camera, per seed (B - A; negative PSNR = worse, negative MAE =
better):**

| camera | dPSNR (s0/s1) | dMAE | dBright-MAE | dRest-MAE |
|---|---:|---:|---:|---:|
| 0000 | -0.239 / -0.230 | +0.00071 / +0.00066 | **-0.00382 / -0.00396** | +0.00122 / +0.00118 |
| 0006 | -0.455 / -0.447 | +0.00210 / +0.00208 | -0.00181 / -0.00179 | +0.00253 / +0.00251 |
| 0012 | -0.307 / -0.305 | +0.00187 / +0.00183 | -0.00205 / -0.00203 | +0.00231 / +0.00225 |
| 0018 | -0.142 / -0.136 | +0.00018 / +0.00013 | -0.00151 / -0.00154 | +0.00037 / +0.00032 |

**Reading.**  The truth roughness **improves the bright-region error on all
four cameras and both seeds** (Bright-MAE down, by up to ~37% on 0000:
0.0105 -> 0.0066), i.e. the specular diagnosis is real.  But the **official
foreground PSNR falls on every camera and seed** (mean **-0.28 dB**, 0/4
wins) and the rest-of-foreground MAE rises on every camera, so the gain
does not carry the whole foreground.  Equal-weight recomputation over
cameras and seeds: the bright 10% MAE falls by **0.00231** while the other
90% rises by **0.00159**; the area-weighted full MAE increases by
**0.00120**, which matches the measured mean dMAE (0.00120).  The local
bright improvement is therefore **offset by degradation over the larger
area**.  Per the pre-registered branches this is the
**specular-diagnostic-only** outcome: the shared-roughness study is not
started, and **0.2 is not used as a formal method input**.  This experiment
cannot distinguish whether the learned 0.3097 compensates for base colour,
normals or other shading errors.

**Budget outcome.**  The roughness single-intervention line ends.  The ~1 h
training margin is not spent here; the tested **endpoint base-colour swap,
smoothing and constant roughness replacement** have not produced a
deployable overall improvement (not a claim that every material lever is
exhausted).  Formal Teapot scores remain 27.3344 relight / 27.7021 novel.

### 4.84 Teapot: the complete NeRF endpoint on the same four cameras (pre-registration)

**Question.**  How much of the project's 1.77 dB formal relight gap is
actually carried by the four diagnostic lythwood cameras used in
§4.81-83?  The GS reference on those cameras is **26.300 dB**, but the
target gap is a three-environment formal mean; without a same-camera NeRF
number the diagnostic images cannot be tied to the gap.

**Setup.**  The complete Teapot NeRF endpoint
(`teapot-unirough-0.2_bedroom_v2`, step-2010; its own geometry, base colour
(64^3) and roughness) rendered at the **same four cameras (0000/0006/0012/
0018), 256 spp, seeds 0/1, same lythwood XML, entry, filter and scoring**
as the GS A cell.  This is a reference measurement only; no training and no
change to either endpoint.

**Readouts.**  Per-camera PSNR/MAE of the NeRF endpoint and the paired
NeRF - GS difference (GS A from §4.81, 26.300 dB mean).

**Decision.**  If the NeRF lead on these four cameras is small or
concentrated on one camera, stop using this image set to search for the
project bottleneck and keep the mechanism conclusions.  If the NeRF leads
stably under the same protocol, the next discriminating comparison holds
the complete material fixed and compares the two geometries under the
common light, using an identity transfer to measure the material-mapping
cost; the existing GT mesh and geometry metrics then test whether the small
geometry difference actually changes image scores.  Until this same-protocol
gap is known, the quaternion acceleration is kept and the ~1 h training
margin is held.

**Cost.**  Eight renders (NeRF endpoint x four cameras x two seeds) at
256 spp, about 20 min.

### 4.84 Result — the same-camera NeRF reference is not recoverable from the archive

**Asset check.**  The complete Teapot NeRF endpoint's checkpoint is **not on
disk**: §3.7 already records that the Nov-13 run's step-2319 and step-2023
files no longer exist, so the requested same-trajectory pairing cannot be
run.  The surviving `step-000002010` is written by the **Nov-15 07:27
`teapot_fixed_nerflight` run** (config mtime 2026-11-15 07:27:52,
checkpoint 07:37, **scale 0.125, mi_step 0-10, ten Mitsuba updates**), not
the complete endpoint.  Rendered under the §4.84 protocol on the four
lythwood cameras it scores **20.384 dB** (per camera 20.616 / 20.033 /
20.341 / 20.563), **5.92 dB below the GS A cell (26.300)** - the opposite
sign from the formal +1.77 dB complete-NeRF lead.  Its identity is therefore
established by run provenance and the ten-update count, and **20.384 dB is
kept as the early-model diagnostic reading**, not as the endpoint.  The
Nov-13 run's relight metric.json stores only the aggregate: **lythwood mean
28.876 vs GS 27.1927 (+1.68 dB)**, **three-environment mean 29.0995 vs
27.3344 (+1.77 dB)**; no per-camera relight scores or relight EXRs are
saved.

**Outcome (decision (b) recorded).**  The four diagnostic cameras' share of
the 1.77 dB formal gap **remains unknown**, and the work of using these four
cameras to explain the formal gap **ends here**.  A ~14 h retrain of the
NeRF endpoint would create a new reproducible baseline but could not
recover the Nov-13 run's per-frame results, so it is not worth the current
budget.  The complete-attribution retraction for the 64^3 material cells
(§4.81-82) follows from this provenance.  If the "where does NeRF win"
question is reopened, **use Head**: both complete endpoints exist there with
same-camera, same-protocol, native-render paired evidence.  The quaternion
acceleration is kept and the ~1 h training margin stays unspent.  Formal
Teapot scores remain 27.3344 relight / 27.7021 novel.

**Cost.**  Two reference render passes on the stale checkpoint (smoke 8
spp + 256 spp, ~20 min); no training.

## Artefacts

**Caveats.**  The transfer is a §4.51-style SDF projection (residual and
displacement recorded; the NeRF albedo is 64^3), the cell outside the
near-surface band keeps the GS albedo, and the four cells are not assumed
additive.  Four diagnostic cameras only; formal Teapot scores remain
27.3344 relight / 27.7021 novel.

## Artefacts

* `experiments/lightval_scalar_audit.py`;
  `results/lightval/scalar_audit.json` - §4.21.
* `experiments/lightval_lamp_occlusion.py`;
  `results/lightval/lamp_occlusion.json` - §4.22.
* `experiments/lightval_ray_trace.py`;
  `results/lightval/{ray_trace_scan.json, ray_trace.json}` - §4.23.
* `experiments/lightval_sphere_validate.py`; `results/lightval/validate/`
  (`env_uniform.exr`, `env_spot.exr`, `check_*.json`) - §4.30.
* `experiments/lightval_native_sphere.py`,
  `results/lightval/native_sphere_pos0_posL_posR_posN.json`,
  `results/lightval/native/` (five EXRs per position, calibration maps) -
  §4.31.
* `experiments/lightval_analytic_check.py`,
  `experiments/lightval_analytic_check2.py` ... `_check6.py`;
  `results/lightval/validate/analytic_check.json` - §4.31 analytic fixes.
* `experiments/lightval_ceiling_rays_32.py`;
  `results/lightval/ceiling_rays_32.json` - §4.32 table 1 (camera aim,
  per-view patch histograms, held-out ceiling cells).
* `experiments/lightval_q_hybrid_32.py`;
  `results/lightval/q_hybrid_32.json`, `results/lightval/native/qhyb_*` -
  §4.32 table 2 (P/Q/ceiling-only/rest-only hybrids, two seeds).
* `experiments/lightval_up_views_33.py`;
  `results/lightval/up_views_33.json`, `results/lightval/images_extra_up/`
  (six corrected EXRs and overlays) - §4.33 framing fix, frozen hashes and
  coverage acceptance.
* `experiments/lightval_fit_qprime_34.py`, `results/lightval/gs_light_Qp.pt`,
  `results/lightval/fit_Qp.json` - §4.34 single Q' fit.
* `experiments/lightval_qprime_eval_34.py`,
  `results/lightval/qprime_eval_34.json` - §4.34 training-camera and
  object-position readouts.
* `experiments/lightval_qprime_sphere_34.py`,
  `results/lightval/native_qprime_34.json`, `results/lightval/native/q34_*` -
  §4.34 native sphere and per-seed paired differences.
* `experiments/teapot_coverage_camera_35.py`;
  `results/teapot_coverage_35/{camera_coverage.json, camera_coverage.npz,
  camera_coverage_depth2.json, camera_coverage_depth2.npz}` - §4.35
  per-Gaussian camera coverage at depth 8 (diagnostic) and depth 2 (formal).
* `experiments/teapot_coverage_object_35b.py`;
  `results/teapot_coverage_35/object_contribution_depth8.json`,
  `results/teapot_coverage_35/objdump_*` - §4.35 object-side contribution by
  coverage bucket and the per-path Le closure (depth-8 diagnostic).
* `experiments/teapot_dump_depth2_36.py`,
  `results/teapot_coverage_35/objdump2_005_*` - §4.36 depth-2 reference dump.
* `experiments/teapot_query_depth_36.py`,
  `results/teapot_coverage_35/query_depth_36.json` - §4.36 entry lock,
  operator validation, depth-2/8 impact and the corrected depth-2 table.
* `third_party/nerf-emitter-main/results/.../u320/../novel256/render.log`,
  `novel256/stale/render_defaultquery.log` - the formal (depth 2) and stale
  (depth 8) novel-render records used by §4.36.
* `experiments/teapot_scale_identifiability_37.py`;
  `results/teapot_scale_identifiability/summary.json` - §4.37 class-resolved
  residual sensitivity and cross-pose scale transfer.
* `results/teapot_capture_inspect/frame_{0000,0055,0090,0145}.png`,
  `data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated/transforms.json`
  - §4.38 reference audit (frame metadata and tone-mapped scene inspection).
* `results/head_bright_audit.json`, `results/teapot-unirough-0.2_bright_audit.json` -
  §4.39 per-frame bright-background statistics for the cross-scene
  light-rule audit; Head light provenance in `results/head_env_final_near.pt`
  and `experiments/build_gs_light_final.py`.
* `experiments/cross_scene_lamp_40.py`;
  `results/cross_scene_lamp_40/{teapot,head}.json` - §4.40 unchanged-rule
  localisation and geometry selection on both scenes.
* `experiments/head_rule_light_fit_40.py`,
  `results/head_rule_light_40/{head_rule_light.pt,fit.json}` - §4.40 Head
  radiance fit (snap_2000 protocol).
* `experiments/head_rule_forward_40.py`,
  `results/head_rule_light_40/forward.json` - §4.40 frozen-object forward
  comparison (NeRF reference vs rule-built light).
* `experiments/head_light_split_41.py`,
  `results/head_light_split_41/{split.json, lamp_extent.json}` - §4.41
  near/shell split and observed lamp angular extents.
* `experiments/head_local_lamp_fit_41.py`,
  `results/head_local_lamp_41/{head_local_light.pt, fit.json}` - §4.41 local
  lamp-face fit.
* `experiments/head_local_forward_41.py`,
  `results/head_local_lamp_41/forward.json` - §4.41 local-lamp forward and
  query timing.
* `experiments/head_lamp_profile_42.py`,
  `results/head_lamp_profile_42/{profile.json, near_*.npz}` - §4.42 centroid
  offset / edge width / ring diagnostics.
* `experiments/head_bounded_lamp_fit_42.py`,
  `results/head_bounded_lamp_42/{head_bounded_light.pt, fit.json}` - §4.42
  bounded-support fit.
* `experiments/head_bounded_forward_42.py`,
  `results/head_bounded_lamp_42/forward.json` - §4.42 bounded-support forward
  acceptance.
* `experiments/head_geom_split_43.py`,
  `results/head_geom_split_43/{split.json, head_split_light.pt}` - §4.43 true
  164/16 split, disk light and validation frame list.
* `experiments/head_disk_projection_43.py`,
  `results/head_disk_projection_43/{disk_projection.json, near_*.npz}` -
  §4.43 disk projection, visibility-corrected overlap and ring partition.
* `experiments/head_ellipse_geometry_43.py`,
  `results/head_ellipse_geometry_43/geometry.json` - §4.43 oriented-ellipse
  geometry fit and held-out comparison.
* `experiments/head_ellipse_fit_44.py`,
  `results/head_ellipse_light_44/{head_ellipse_light.pt, fit.json}` - §4.44
  ellipse-arm radiance fit on the 164-view split.
* `experiments/head_ellipse_forward_44.py`,
  `results/head_ellipse_forward_44/forward.json` - §4.44 paired frozen-object
  forward (disk vs ellipse).
* `experiments/head_ring_budget_45.py`, `experiments/head_ring_budget_render_45.py`;
  `results/head_ring_budget_45/{budget.json, budget_render.json}` - §4.45
  four-class ring energy budget (query and rendered, with the 3.000 closure
  factor).
* `experiments/head_split_verify_46.py`,
  `results/head_split_verify_46/verify.json` - §4.46 full = near + shell
  verification (luminance closure and RGB/luminance aggregation).
* `experiments/head_near_gain_46.py`, `experiments/head_near_gain_forward_46.py`;
  `results/head_near_gain_46/{interval.json, head_ellipse_g091.pt,
  forward.json}` - §4.46 training-side gain interval and the g=0.91
  validation.
* `experiments/head_local_contrib_47.py`;
  `results/head_local_contrib_47/contrib.json` - §4.47 per-local-Gaussian
  core/ring/foreground contributions and the shell split.
* `experiments/head_shell_floor_48.py`,
  `results/head_shell_floor_48/floor.json` - §4.48 fixed-shell positive
  excess floor (Y, S, S+N, mean[max(S-Y,0)]) on the 8 training and 16
  internal-validation frames.
* `experiments/head_redistribute_48.py`, `experiments/head_redistribute_forward_48.py`;
  `results/head_redistribute_48/{lp.json, head_redistributed.pt,
  forward.json}` - §4.48 training-selected per-Gaussian multipliers and the
  paired candidate validation.
* `experiments/head_build180_*.py`, `results/head_build_180/` - §4.49
  180-frame formal build (ellipse geometry, NNLS, g interval, multipliers,
  final light).
* `experiments/head_entry_preflight_49.py`,
  `results/head_entry_preflight_49/preflight.json` - §4.49 entry-vs-query
  and boundary-gradient verification.
* `tools/train_head_bounded.py`, `tools/head_gs_bounded_train.log` - §4.49
  Head u320 full-budget training launcher and log.
* `tools/head_gs_bounded_eval.py`, `tools/run_head_gs_u320_relight.sh`,
  `tools/run_head_gs_u320_relight_vis.sh` - §4.49 endpoint evaluation
  launchers (same bounded query as training, reference novel/relight flags).
* `outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml`,
  `results/head_gs_u320/novel256/` (`0009-0198.exr`, `official.json`),
  `results/head_gs_u320/relight/{lythwood,ballroom,cathedral_prerotate}/metric.json`,
  `results/head_gs_u320/relight_floats/` (linear float dumps, both arms),
  `results/head_gs_u320/figures/` (`novel_compare.png`,
  `relight_lythwood.png`, `relight_ballroom.png`) - §4.49 endpoint scores and
  same-frame same-tone visualisations.
* `experiments/head_endpoint_figs_49.py`,
  `experiments/head_relight_figs_49.py` - §4.49 figure scripts.
* `experiments/head_material_decomp_50.py`,
  `experiments/head_uniform_control_50.py`,
  `experiments/head_swap_metric_50.py`,
  `experiments/head_decomp_figs_50.py`,
  `experiments/head_albedo_lookup_check_50.py` - §4.50 material/geometry
  decomposition, uniform-light visibility control, official-metric swap,
  figures and the gridvolume-vs-trilinear lookup check.
* `results/head_material_decomp_50/` (`report_gs.json`, `report_nerf.json`,
  `report_uniform_gs.json`, `report_uniform_nerf.json`,
  `swap_metric_50.json`, `uniform_env.exr`, per-camera `orig/const/albedo/
  normal/uni` EXRs and PNGs, `figures/decomp_{gs,nerf}_cam{0000,0006}.png`)
  - §4.50.
* `experiments/head_albedo_swap_51.py`,
  `experiments/head_albedo_swap_metric_51.py`,
  `experiments/head_albedo_swap_figs_51.py`,
  `experiments/head_grid_lookup_check_51.py`;
  `results/head_albedo_swap_51/` (`report_gs.json`, `report_nerf.json`,
  `metric_51.json`, `{gs,nerf}_{ident,cross}_albedo.pt`, per-camera rendered
  EXRs under `{arm}/{ident,cross}/`, `figures/swap_{gs,nerf}_cam{0000,0006}.png`)
  - §4.51 native surface-albedo swap, identity closure, correspondence
  statistics, official scores, figures and the world->grid lookup calibration.
* `configs/teapot_alb_srgb_{a,b}_u320.yml`, `configs/teapot_alb_srgb_probe.yml`;
  `tools/make_teapot_alb_srgb_cfgs.py`, `tools/run_teapot_alb_srgb_train.sh`,
  `tools/run_teapot_alb_srgb_pair.sh`, `tools/run_teapot_alb_srgb_monitor.sh`,
  `tools/run_teapot_alb_srgb_eval.sh` - §4.52 fork configs, launchers,
  monitors and endpoint evaluation driver.
* `nerfstudio/pipelines/mitsuba_sdf.py` (`ALB_SRGB`, `ALB_SRGB_START`,
  `ALB_SRGB_KEYS` env-gated branch; helper `_dr_linear_to_srgb`,
  `_read_train_mask`) - §4.52 base-colour sRGB gradient branch.
* `outputs/synthetic/teapot_alb_srgb_{a,b}_u320/`,
  `results/teapot_alb_srgb_{a,b}/` (novel EXRs + `official.json`, relight
  `metric.json` per environment), `results/teapot_alb_srgb_summary.json`,
  `results/teapot_alb_srgb_summary_fig_0009.png` - §4.52 endpoints,
  paired summary and the GT / A / B comparison image.
* `experiments/teapot_albedo_smooth_53.py`,
  `experiments/teapot_capture_views_53.py`,
  `experiments/teapot_smooth_summary_53.py`,
  `experiments/teapot_smooth_figs_53.py`;
  `tools/run_teapot_capture_53.sh`, `tools/run_teapot_smooth_eval.sh`;
  `outputs/synthetic/teapot_alb_smooth_a1_u320/` (smoothed checkpoint +
  `smooth_report.json`), `results/teapot_alb_smooth_a1/` (novel/relight
  endpoints), `results/teapot_alb_smooth_53/` (`capture_views_{a0,a1}.json`,
  `summary_53.json`, per-view npz, `figures/smooth_view0090.png`) - §4.53
  mean-preserving 1-voxel base-colour smoothing, internal capture-light
  views, endpoint pair, error figure and processing time.
* `experiments/teapot_light_audit_54.py`;
  `results/teapot_light_audit_54/` (`audit.json`, per-frame npz) - §4.54
  fixed-split audit of the current 51-near-Gaussian light (core/ring/frozen
  foreground).
* `experiments/teapot_lamp_geo_54.py`; `results/teapot_lamp_geo_54/lamps.json`
  - §4.54 strict lamp points, support counts, observed blob radii and offsets.
* `experiments/teapot_bounded_light_54.py`;
  `results/teapot_bounded_light_54/` (`teapot_light_original.pt`,
  `teapot_light_bounded.pt`, build metadata) - §4.54 original/bounded light
  fits on the 164 build views.
* `experiments/teapot_bounded_forward_54.py`;
  `results/teapot_bounded_forward_54/` (`original.json`,
  `bounded_nobound.json`, `bounded.json`) - §4.54 frozen forward comparison
  and the failed explicit-boundary variant.
* `tools/make_teapot_bounded_timing_cfg.py`,
  `tools/train_teapot_bounded_timing.py`,
  `configs/teapot_bounded_timing.yml`, `tools/teapot_bounded_timing.log` -
  §4.54 one-update training-entry timing with the bounded light.
* `experiments/teapot_fg_decomp_55.py`,
  `experiments/teapot_fg_decomp_analysis_55.py`;
  `results/teapot_fg_decomp_55/` (`{original,candidate}_<stem>.npz` with the
  per-pixel near/shell predictions, render and observation; `analysis.json`)
  - §4.55 near-lamp vs shell foreground-error decomposition.
* `experiments/teapot_shell_swap_56.py`,
  `experiments/teapot_shell_swap_analysis_56.py`;
  `results/teapot_bounded_light_54/{teapot_light_shellswap.pt,
  shellswap_report.json}` (row-mapping verification and the swapped light),
  `results/teapot_bounded_forward_54/shellswap.json`,
  `results/teapot_fg_decomp_55/shellswap_*.npz`,
  `results/teapot_shellswap_analysis.json` - §4.56 zero-fit shell-radiance
  swap, its forward row and per-pixel squared-error check.
* `experiments/teapot_near_refit_57.py`,
  `experiments/teapot_near_refit_analysis_57.py`;
  `results/teapot_bounded_light_54/{teapot_light_nearrefit.pt,
  nearrefit_report.json}`, `results/teapot_bounded_forward_54/nearrefit.json`,
  `results/teapot_fg_decomp_55/nearrefit_*.npz`,
  `results/teapot_nearrefit_analysis.json` - §4.57 frozen-shell near-lamp
  re-estimation, its forward row, linear-error check and the two-stage build
  wall.
* `experiments/teapot_near_direction_58.py`,
  `experiments/teapot_near_direction_analysis_58.py`;
  `results/teapot_near_direction_58/{teapot_light_neardir.pt, direction.json,
  analysis.json}`, `results/teapot_bounded_forward_54/neardir.json`,
  `results/teapot_fg_decomp_55/neardir_*.npz` - §4.58 51-Gaussian
  near-direction QP from the object's training shading paths, its internal
  forward row and linear-error check.
* `experiments/teapot_native_train_check_59.py`,
  `experiments/teapot_native_train_analysis_59.py`;
  `results/teapot_native_train_59/{original.json, neardir.json,
  analysis.json}` - §4.59 native-render check of the §4.58 direction on the
  same 72,047 training foreground pixels (pooled linear SSE and per-view).
* `experiments/teapot_mid_native_corr_60.py`;
  `results/teapot_mid_corr_60/{midcorr.json, teapot_light_midcorr.pt}`,
  `results/teapot_bounded_forward_54/{mid_original.json,
  mid_candidate.json}` - §4.60 u160 native foreground gradient, paired finite
  difference, 1% candidate and its independent-seed internal validation.
* `experiments/teapot_mid_step_61.py`,
  `experiments/teapot_mid_step_check_61.py`;
  `results/teapot_mid_step_61/{step.json, check.json}`;
  `tools/run_teapot_mid_step_61_val.sh` (not executed: no feasible alpha) -
  §4.61 fixed-direction step selection on u160, the alpha grid on the 16 build
  views, the direction-cosine correction and the core/ring diagnostic.
  (`step.json` keeps the invalid 2.544 cosine field; `check.json` supersedes
  it.  After the run the scripts were hardened: both assert the cosine
  operand shapes, and the selection script checks the pre-clamp emission
  e = 0.5 + C0 sh with tolerance 1e-6 for the original's six float32-zero
  rows; no rerun was needed and the outcome is unchanged.)
* `experiments/teapot_shell_pose_62.py`,
  `experiments/teapot_shell_corr_62.py`,
  `experiments/teapot_shell_analysis_62.py`;
  `results/teapot_shell_pose_62/{step1_original.json, step1_candidate.json}`,
  `results/teapot_shell_corr_62/{step2.json, teapot_light_shell62.pt,
  analysis_step3.json}`; `tools/run_teapot_shell_62_val.sh` - §4.62 cross-pose
  base-colour conflicts, the SH l<=2 low-frequency shell correction and the
  two-seed internal validation.
* `experiments/head_light_swap_63.py`, `experiments/head_swap63_analysis.py`;
  `results/head_light_swap_63/{gs_gs.json, gs_nerf.json, nerf_gs.json,
  nerf_nerf.json, probe_identity.json, analysis.json, probe_*.npz}`;
  `tools/run_head_swap63_probes.sh`, `tools/run_head_swap63_cells.sh` - §4.63
  fixed-object / swapped-light native forward (GS light entry with the §4.49
  ellipse-boundary patch).
* `experiments/head_mixed_light_64.py`, `experiments/head_mixed64_analysis.py`;
  `results/head_mixed_light_64/{gs64.json, nerf64.json, linear_gs64.npz,
  linear_nerf64.npz, additivity.json, analysis.json}`;
  `tools/run_head_mixed64.sh` - §4.64 mixed-light lamp-face / rest
  diagnostics, the linear additivity check and the shares.
* `experiments/head_lamp_obs_65.py`, `experiments/head_lamp_obj_65.py`,
  `experiments/head_lamp65_analysis.py`;
  `results/head_lamp_learn_65/{camera_obs.npz, camera_obs.json,
  object_gs.npz, object_nerf.npz, object_gs.json, object_nerf.json,
  analysis.json}` - §4.65 lamp-face observation dataset (180 build frames),
  object-side coverage / NeRF diagnostic and the learnability analysis.
* `experiments/head_crosspose_66.py`;
  `results/head_crosspose_66/{crosspose_obs.npz, crosspose_model.npz,
  analysis.json}` - §4.66 cross-pose skin brightness as near-lamp
  supervision (step 1, no transfer; near-lamp irradiance share < 0.1%).
* `experiments/head_native_split_67.py`;
  `results/head_native_split_67/{report.json, linear_classes.npz,
  report_hi256.json, linear_classes_hi256.npz}` - §4.67 native four-class
  radiance decomposition (rows 4605-4617 vs shell; inside/outside ellipse),
  the exact per-pixel sum and the 256-spp stability repeat.
* `experiments/head_emission_probe_68.py`;
  `results/head_emission_probe_68/report.json` - §4.68 delta* emission
  diagnostic (reuses the §4.67 256-spp images; no new renders).
* `experiments/head_row_fit_69.py`, `experiments/head_row_eval_69.py`,
  `experiments/head_row_analysis_69.py`,
  `experiments/head_row_nerf_cross_69.py`;
  `results/head_row_69/{fit.json, fit_arrays.npz, head_light_row69.pt,
  eval_orig69.json, eval_cand69.json, analysis.json, eval_nerf_cand69.json,
  nerf_cross.json}` - §4.69 four-frame per-row emission fit, the locked
  candidate, the 16-frame internal validation and the NeRF-object
  cross-check.
* `experiments/head_relight70.py`, `experiments/head_alb70_analysis.py`,
  `experiments/head_alb70_int.py`; `results/head_relight70/{pre70.json,
  a70.json, b70.json, analysis70.json}` - §4.70 pre-update and arm relight
  readouts; `results/head_row_69/{eval_albA70.json, eval_albB70.json,
  analysis70_int.json}` - the arm capture-light evaluations;
  `configs/head_alb70_{a,b,probe}.yml`,
  `third_party/nerf-emitter-main/outputs/synthetic/head_alb70_{a,b}/` (the
  two 10-update albedo-only arms), `tools/run_head_alb70_eval.sh` and the
  `tools/head_alb70_*.log` run logs.
* `tools/run_head_novel71.sh`,
  `third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config_row69_71.yml`,
  `results/head_row_69/novel256_71/` (20 EXRs + `official.json`),
  `tools/head_novel71_{render,score,driver}.log` - §4.71 formal novel-view
  acceptance of the §4.69 light on the locked u320 object.
* `experiments/head_mixed_light_64.py` (extended: `--lin-frames`, `shellgs`
  mode), `experiments/head_penumbra_72.py`,
  `experiments/diag_penumbra72_robust.py`;
  `results/head_mixed_light_64/{linear_p72.npz, p72.json, penumbra72.json,
  penumbra72_robust.json, diag72_*.png}`;
  `tools/run_head_penumbra72.sh` and its logs - §4.72 step 1 penumbra
  accounting.
* `experiments/export_head_prior_73.py`,
  `experiments/head_surface_73.py`,
  `experiments/register_surface_73.py`,
  `experiments/head_surface_hits_73.py`,
  `experiments/probe_head_scene_73{,b,c,d}.py`,
  `experiments/probe_sensor_73.py`,
  `experiments/probe_rays_73{,b}.py`,
  `experiments/debug_render_73.py`,
  `experiments/debug_sdf_ray_73.py`;
  `results/head_prior_73/{input/, clips/, prior_out/, hits_*.npz,
  hits_73.json, masks/, cameras_73.json, surface_73.npz,
  surface_73_reg.npz, hitov_*.png}` - §4.73 prior feasibility, the 16-view
  G-buffer run and the correspondence diagnostics.
* `experiments/head_rayhits_73.py`, `experiments/head_rayhits_all_73.py`,
  `experiments/head_crosscheck_73.py`, `experiments/head_overlap_73.py`,
  `experiments/head_paircheck_73.py`;
  `results/head_prior_73/{rayhits_*.npz, rayhits_73.json,
  rayhits_all_73.json, overlap_73.json, crosspairs_73.json}` - §4.73
  primary-ray first hits from the official forward entry, the three
  diagnostic readings and the pairwise overlap table.
* `experiments/head_prior_folds_73.py`;
  `results/head_prior_73/prior_folds_73.json` - §4.73 16-frame four-fold
  coverage, light-invariance distances and the boundary ROC.
* `experiments/head_bridge_74.py`, `experiments/head_bridge_analysis_74.py`,
  `experiments/probe_{mask,metric,metric2,metric3,metric4}_74.py`;
  `results/head_bridge_74/{orig74.json, cand74.json, analysis74.json}`,
  `tools/run_head_bridge74.sh` and its logs - §4.74 protocol bridge (64 spp
  replay vs the formal 256 spp + denoise protocol, same 16 internal frames
  and lights).
* `experiments/head_sampling_75.py`, `experiments/probe_timing_75.py`,
  `experiments/head_sampling_compare_75.py`, `experiments/head_grad_75.py`,
  `experiments/head_grad_compare_75.py`;
  `results/head_sampling_75/{A,B}_{64,256,1024}.npy, mask.npy,
  convergence_75.json, grad_{ref,A64,B64}.npy, grad_compare_75.json}`;
  `tools/run_head_sampling75.sh`, `tools/run_head_grad75.sh` and logs -
  §4.75 sampling efficiency (near-lamp MIS arm, convergence and equal-time
  gradient readouts).  Code: `GS_NEAR_MIS` / `enable_near_mis` in
  `differentiable-sdf-rendering/python/emitters/vMF.py` and the hook in
  `nerfstudio/pipelines/mitsuba_sdf.py`.
* `experiments/teapot_curve_76.py`,
  `experiments/teapot_curve_analysis_76.py`;
  `results/teapot_curve_76/{u160,u250,u320,smoke}.json, analysis76.json}`;
  `tools/run_teapot_curve76.sh` and logs - §4.76 Teapot quality versus
  training wall clock (u160/u250/u320 on the original GS trajectory, formal
  protocol).
* `experiments/micro_query_77.py`, `configs/teapot_prof77.yml`;
  `tools/teapot_prof77_train{2,3,4}.log`, `tools/teapot_rays_capture.log`,
  `results/teapot_prof77/query_bench.json`,
  `results/real_rays_diag.pt` - §4.77 end-stage profiling (schedule
  reconstruction, phase timers, query microbenchmark).  Instrumentation
  added in `mitsuba_sdf.py` (`PAIR_PROFILE_SKIP`, `PAIR_PROFILE_CUDA_ONLY`,
  per-step query counters) and `vMF.py` (optional query-input capture).
* §4.78 in-situ query events: `GS_EVENTS` / `GS_EVENTS_OUT` instrumentation
  in `differentiable-sdf-rendering/python/emitters/gs_env_op.py`;
  `tools/teapot_prof77_events.log`,
  `results/teapot_prof77/{events_on.json, ckpt_off/step-000002262.ckpt}` -
  forward/backward query device times and the events on/off check.
* §4.79 query sub-stages and the quaternion optimisation:
  `experiments/eq_test_79.py`, `configs/teapot_prof79_{off,quat,bmm}.yml`,
  `tools/run_teapot_prof79.sh`, `tools/teapot_prof79_{off1,off2,quat}.log`,
  `results/teapot_prof77/{qprof_fwd.json, qprof_fwd2.json}`.  Code in
  `D:/projPaperNew/gs_env/query.py`: finer `prep_*` profiler marks,
  `GS_QUERY_BMM`, `GS_ROT_CACHE`, and **`GS_QUAT_ROT`** (the accepted
  equivalent quaternion rotation, default off).
* §4.80 ten-update continuation: `configs/teapot_u330_quat.yml`,
  `tools/teapot_u330_quat.log`, `tools/teapot_u330_eval.log`,
  `results/teapot_curve_76/{u330.json, analysis80.json}`,
  `experiments/teapot_u330_analysis_80.py` (lamp/no-lamp split by observed
  background maximum > 50).  Corrected constant-LR run:
  `configs/teapot_u330_pin.yml`, `SDF_PIN_LR` / `SDF_PIN_LOG`
  instrumentation in `mitsuba_sdf.py`, `tools/teapot_u330_pin.log`,
  `tools/teapot_u330_pin_eval.log`,
  `results/teapot_curve_76/{u330pin.json, analysis80_u330pin.json}`.
* §4.81 four-cell base-colour decomposition: `experiments/teapot_albedo_decomp_81.py`,
  `experiments/teapot_decomp_analysis_81.py`,
  `results/teapot_decomp_81/{cells81.json, analysis81.json}`,
  `tools/teapot_decomp81*.log`.
* §4.82 GS self-64^3 control: `experiments/teapot_decomp_82.py`,
  `experiments/teapot_decomp_analysis_82.py`,
  `results/teapot_decomp_81/{cellE82.json, analysis82.json}`,
  `tools/teapot_decomp82*.log`.
* §4.83 roughness control: `experiments/teapot_rough_83.py`,
  `experiments/teapot_rough_analysis_83.py`,
  `results/teapot_rough_83/{rough83.json, analysis83.json}`,
  `tools/teapot_rough83*.log`.
* §4.84 same-camera NeRF reference attempt: `experiments/teapot_nerf_ref_84.py`,
  `results/teapot_rough_83/nerf_ref84.json`, `tools/teapot_nerf_ref84*.log`
  (stale step-2010 only; complete checkpoint missing).
  Weights and environments: `third_party/cache_diffreg/{svd/,
  tokenizer/}`, `third_party/env_drsvd/`, `third_party/DiffReg-PBIR/`,
  `third_party/_dl_diffreg/{dr/, cosmos/}`; the local-only inference patch is
  in `third_party/_dl_diffreg/dr/inference_svd_rgbx.py`.
* `experiments/lightval_ceiling_check.py`, `experiments/lightval_extra_views.py`,
  `experiments/lightval_fit_ceiling.py`, `experiments/lightval_ceiling_fit_eval.py`;
  `results/lightval/{ceiling_check.json, extra_views.json, images_extra/,
  gs_light_Q.pt, ceiling_fit_eval.json, incident/posN.exr}` - §4.29.
* `experiments/lightval_floor_value.py`, `experiments/lightval_sphere_patch_brdf.py`;
  `results/lightval/{floor_value.json, sphere_patch_brdf.json}` - §4.28.
* `experiments/lightval_background_patches.py`;
  `results/lightval/background_patches.json` and the updated
  `sphere_decompose.json` (residual MAE) - §4.27.
* `experiments/lightval_make_dataset.py`, `experiments/lightval_nerf_query.py`,
  `experiments/lightval_sphere_decompose.py`;
  `results/lightval/{dataset/, sphere_decompose.json, nerf_query.json}` and
  `outputs/lightval/lightval_room/` - §4.26.
* `experiments/lightval_gloss_sphere.py`;
  `results/lightval/gloss_sphere.json` and the corrected `gs_light_B.pt`
  (`gs_light_B_old.pt` kept) - §4.25.
* `experiments/lightval_ray_fix_verify.py`;
  `results/lightval/{ray_fix_verify.json, gs_light_P_old.pt, pave_eval_old.json}`
  and the corrected `gs_light_P.pt` / `pave_eval.json` - §4.24.
* `experiments/lightval_pave_eval.py`; `results/lightval/{gs_light_P.pt,
  fit_P.json, pave_eval.json}` - §4.20.
* `experiments/lightval_weight_map.py`;
  `results/lightval/{weight_map.json, figure_weight.png}` - §4.19.
* `experiments/lightval_ray_audit.py`; `results/lightval/ray_audit.json` -
  §4.18.
* `experiments/lightval_fit_arm.py`, `experiments/lightval_compare_AB.py`;
  `results/lightval/{gs_light_A.pt, gs_light_B.pt, fit_A.json, fit_B.json,
  compare_AB.json, figure_AB.png}` - §4.17.
* `experiments/lightval_scene.py`, `experiments/lightval_fit.py`,
  `experiments/lightval_compare.py`; `results/lightval/` (scene renders,
  incident maps, `gs_light.pt`, `fit.json`, `compare.json`) - §4.16.
* `experiments/teapot_scalecouple_render.py`,
  `experiments/teapot_scalecouple_analyze.py`;
  `results/teapot_light_scale/{light_09091.pt, meta.json}` and
  `results/teapot_scalecouple/{C,D}/` + `summary.json` - §4.14.
* `experiments/teapot_pose_observed.py`, `experiments/teapot_pose_split_render.py`;
  `results/teapot_light_split/{pose_observed.json, pose_split_render.json}` -
  §4.13.
* `experiments/teapot_light_split.py`, `tools/make_seed_dumps2.py`;
  `results/teapot_light_split/{summary_16s0.json, summary_16s1.json}`,
  `results/teapot_light_near_rows.npy` (the 51 near rows) and
  `results/teapot_dumps16_s{0,1}/` - §4.12.
* `experiments/teapot_matched_surfaces.py`, `experiments/teapot_fourcell.py`;
  `results/teapot_matched/{summary.json, pairs.npz}` and
  `results/teapot_fourcell/summary.json` - §4.11.
* `experiments/teapot_bc_grad_regions.py`;
  `results/teapot_bc_regions/{summary.json, region_points.npz}` - §4.10.
* `experiments/teapot_bc_gradient_v2.py`, `experiments/teapot_bc_autograd.py`,
  `experiments/teapot_light_bg_check.py`; `results/teapot_bc_grad/summary_v2.json`,
  `results/teapot_bc_grad/autograd.json`, `results/teapot_light_bg/{frames,summary}.json`
  - §4.9.
* `experiments/teapot_bc_gradient.py`; `results/teapot_bc_grad/summary.json`
  and `results/teapot_bc110/novel256/{official.json, per-frame EXRs}` - §4.8.
* `experiments/teapot_bc110_analyze.py`; `results/teapot_bc110/`
  (`g100/`, `g110/` per-env metric + PNGs, `summary.json`) and the variant
  metadata `outputs/synthetic/..._bc110/sdf-nerfacto/v1/bc110_meta.json` -
  §4.7.
* `experiments/teapot_relight_pixelclass_analyze_v3.py`;
  `results/teapot_relight_pixelclass/summary_v3.json` - §4.6 (the v1/v2
  scripts and the GS float re-render are kept for provenance but are not
  used: the re-render differs from the official images and the NeRF final
  checkpoint is not on disk).
* `experiments/teapot_0129_lobe_value.py`, `experiments/teapot_0129_directions.py`,
  `experiments/teapot_0129_crossview.py`; `results/teapot_0129_value/`
  (`summary.json`, `highlight_residuals.json`) and
  `results/teapot_0129_directions/` (`bins.npz`, `summary.json`) - §4.5.
* `experiments/teapot_0129_normals.py`, `experiments/teapot_0129_shading_normals.py`,
  `experiments/teapot_0129_normal_render.py`, `experiments/teapot_0129_normal_compare.py`;
  `results/teapot_0129_normals/` (captured shading normals, override tables,
  `render_{none,identity,gt2}.npz`, `normal_replacement_summary.json`) - §4.4.
* `experiments/teapot_relight_source_check.py`,
  `experiments/teapot_0129_paths.py`; `results/teapot_relight_provenance/`
  (GS-null vs GS render, 8-seed arrays, summary, crops) and
  `results/teapot_0129_paths/` (lobe/control path dump and statistics) - §4.3.
* `tools/make_rough_variants.py`, `experiments/teapot_rough_variant_frames.py`,
  `experiments/teapot_rough_compare.py`; `results/teapot_rough_sweep/`
  (`metrics.json`, `figure_crops.png`, `figure_relight.png`, variant EXRs) -
  the §4.2 roughness sweep.
* `experiments/teapot_prediff_compare.py`, `results/teapot_prediff_compare/`
  (`figure_psnr_frames.png` - GT | complete NeRF | GS u320 | shared-scale
  error maps for the min/median/max per-frame PSNR difference, foreground
  only; `figure_zoom.png` - highlight and silhouette crops; `selection.json`
  - chosen frames, per-frame PSNRs, error scale) - §4.1.
* `experiments/teapot_acceptance.py` (`s16est_u24/u64/u160/u320` arms),
  `experiments/exr_novel_metric.py`; `results/teapot_u320_acceptance.txt`,
  `results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43*` -
  the §3.9 trajectory and §4.1 endpoint.
* `experiments/teapot_1128_trace.py`, `experiments/teapot_1128_analyze.py`,
  `experiments/teapot_1128_replay.py`; `results/teapot_1128_trace/` (the
  integrator + op dumps, the matched per-path table and the 2x2 pose replay)
  — the per-path localization of §2.80.
* `experiments/teapot_envmap_vs_gs.py`, `experiments/envmap_frame_check.py`,
  `experiments/teapot_map_arm_render.py`,
  `experiments/teapot_stock_envmap_render.py`,
  `experiments/teapot_map_vs_gs_paths.py`; `results/teapot_envmap_vs_gs/`
  (per-ray map/GS/teacher values and the convention check),
  `results/teapot_map_arm/` (the spp-32 image arms and metrics),
  `results/teapot_map_vs_gs_paths/` (identical-path dumps under the per-view
  rotation) — §2.81.
* `third_party/nerf-emitter-main/scenes/emitters/bedroom_v2/scene.xml` (+
  `textures/bedroom_v2.exr`) — the stock-envmap scene for the same map.
* `experiments/teapot_firefly_pixels.py`; `results/teapot_firefly/`
  (`firefly_v19_spp32.json`, `firefly_per_sample_all32.json` - all 32 samples
  for 32 target pixels, both arms, with strategies, weights, both `Le` and the
  reconstruction sums) — §2.83.
* `results/teapot_light_audit.json` — checkpoint hashes, build inputs and the
  per-view pose formula for the frozen arm (§2.82).
* `scripts/teapot_map_pair.sh`, `scripts/teapot_mappair_shared.sh`,
  `scripts/teapot_map_baseline.sh`, `experiments/teapot_mappair_report.py`,
  `results/teapot_mappair_summary.json`,
  `results/teapot_mappair_shared_summary.json`,
  `results/synthetic/teapot-unirough-0.2_bedroom_v2_mapbase/` — the 24-update
  native-map vs same-map-GS pairs (independent and shared init) and the
  full-budget far-field baseline of §2.85.
* `experiments/teapot_surface_vs_centre.py`,
  `results/teapot_surface_vs_centre/surface_vs_centre.json` — the surface vs
  object-centre teacher pairing of §2.86.
* `scripts/teapot_light_fit.sh`, `scripts/teapot_mappair_shared.sh` (arm
  `gsfit`), `experiments/teapot_light_holdout.py`,
  `tools/clean_eval_config.py`, `results/teapot_env_gs_near4k.pt`,
  `results/teapot_gs_light_fit.pt` — the image-fitted near-field emitter
  (per-Gaussian DC, object frozen at step 1999; `GS_FIT_LIGHT=1` /
  `MI_FREEZE_OBJECT=1`), its joint 24-update arm and the held-out light check
  (§2.87).
* `experiments/teapot_map_background_check.py` — background-pixel check of the
  map convention against the observed images.
* `experiments/gain_sweep.py`, `results/teapot_gain_sweep/gain_sweep_official_perframe.json` —
  zero-training global gain sweep using the official per-frame sRGB PSNR (§2.94).
* `experiments/teapot_q1_gain_sweep.py`, `experiments/teapot_q1_gain_sweep_refine.py`,
  `results/teapot_q1_gain_sweep/q1_gain_sweep.json`,
  `results/teapot_q1_gain_sweep/q1_gain_sweep_official_refined.json` — initial-shell
  linear-LS and official-sRGB gain selection on the frozen step-1999 object (§2.95).
* `experiments/teapot_q1_gain_spp8_reconcile.py`,
  `results/teapot_q1_gain_sweep/spp8_reconcile.json` — reconciles the §2.88
  spp8 estimate with the spp64 Q1 sweep.
* `scripts/teapot_brightness_pair.sh`, `results/teapot_env_gs_near4k_g1.pt`,
  `results/teapot_env_gs_near4k_g1555.pt`, `tools/brightness_pair_driver.log` —
  the frozen-brightness, shared-init 24-update pair of §2.96.
* `experiments/teapot_fit_scale.py`, `results/teapot_fit_scale/fit_scale.json`,
  `results/teapot_gs_light_fit_fast_scaled.pt`, `tools/fitscale_driver.log` —
  the per-channel brightness matching of the fitted shell to g=1.555 and its
  24-update arm (§2.97).
* `results/teapot_env_gs_near4k_fitscale.pt`, `tools/initscale_driver.log` —
  the initial shell at the fitted shell's native per-channel scale and its
  24-update arm (§2.98).
* `experiments/teapot_g3_solve.py`, `results/teapot_g3_solve/g3_solve.json`,
  `results/teapot_env_gs_near4k_g3.pt`, `tools/g3_driver.log` — the
  training-image-estimated three-channel gains, their cost, and the 24-update
  arm (§2.99).
* `tools/seed43_driver.log`, `results/synthetic/..._brightcal_{initscale,fitraw}_s43/` —
  the second-seed replication of the fitted-scale distribution pair (§2.100).
* `experiments/near_grad_diag.py`, `results/teapot_near_grad_diag/grad_diag.json`,
  `tools/near_grad_groups.log` — the a=0 gradient and pixel-group comparison
  (§2.93).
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
* `configs` `config_pair_{nerf,gs}_anneal.yml` (training) and
  `config_pair_{nerf,gs}_anneal_s{0,120,239}.yml` (evaluation);
  `tools/make_pair_eval_cfgs.py`, `tools/run_pair_anneal_eval.sh`,
  `tools/run_pair_anneal_analysis.sh`, `results/eval_paired_anneal.json`,
  `results/geometry_pair_anneal.json`, `results/head_pair_table_anneal.json`,
  `results/head_eval_anneal/` — the annealed-lr paired reconstruction (§2.37);
  the cosine anneal is the opt-in `PAIR_ANNEAL_STEPS` / `PAIR_ANNEAL_FINAL`
  patch in `third_party/nerf-emitter-main/nerfstudio/pipelines/mitsuba_sdf.py`.
* `tools/make_cross_relight_ckpts.py`, `tools/run_cross_relight_eval.sh`,
  `configs/config_pair_mix_{nerf_sdf_gs_alb,gs_sdf_nerf_alb}_s239.yml`,
  `results/head_eval_anneal/pair_mix_*/`, `results/cross_relight_anneal.json`
  — the cross-relight of §2.38; `results/pair_init_{nerf,gs}/` — the
  pre-first-step SDF/albedo dumps (`PAIR_DUMP_INIT=1`) used to verify the
  common init.
* `experiments/analyze_grad_diag.py`, `results/grad_diag_{nerf,gs}/`,
  `results/grad_diag_summary.json` — the first-update pred/obs and albedo
  gradient diagnostic (`PAIR_GRAD_DIAG=1`, §2.39); `tools/make_init_ckpt.py`,
  `configs/config_pair_init_exact_s0.yml`,
  `results/head_eval_anneal/pair_init_exact_s0_*/` — the true pre-step init
  rendered under the three relight maps.
* `experiments/calibrate_gs_light.py`, `results/gs_light_calibration.json`,
  `results/head_env_final_near_calib.pt` — the shell/lamp split and the
  background-only gain fit (§2.40); `experiments/analyze_grad_diag_item2.py`,
  `results/grad_diag_item2.json`,
  `results/grad_diag_gs_{orig3,calib3,tail,rest,calib_tail}/` — the target
  check across three batches and the tail/rest back-propagation.
* `experiments/make_light_variants.py`, `experiments/analyze_light_decomposition.py`,
  `results/head_env_final_near_{lamponly,shellonly}.pt`,
  `configs/config_pair_gs_fixed_*.yml`,
  `results/grad_diag_fixed_{orig,calib,lamponly,shellonly}/`,
  `results/light_decomposition_item3.json` — the fixed-init foreground
  decomposition of §2.41.
* `experiments/probe_dark_side_directions.py`, `results/dark_side_probes.json`,
  `results/dark_side_probes_summary.json` — the incident-direction probes of
  §2.42 (256 spp, two seeds, 45 deg world-direction bins).
* `experiments/verify_probe_bins.py`, `results/probe_bin_verification.json` —
  the raw-vs-total / bin-sum verification and the cam 102 (4,14) bin
  breakdown; `experiments/probe_pixel_footprint.py`,
  `results/probe_footprint_check.json` — the 8x8 footprint recheck;
  `experiments/check_emitter_vs_query.py`,
  `results/emitter_vs_query_check.json` — the Mitsuba emitter vs Python query
  comparison of §2.43.
* `experiments/reconcile_pixel_render.py`, `results/pixel_reconcile.json` —
  the instrumented single-pixel render reconciliation of §2.44 (per-sample
  radiance and AOVs from the training integrator).
* `experiments/analyze_seed_sweep.py`, `results/seed_sweep/`,
  `results/seed_sweep_summary.json` — the 16-seed averaging experiment of
  §2.45 (`PAIR_SEED_OFFSET`, `PAIR_GRAD_MASK=file`); per-batch averaged-tail
  masks and the masked-backward tail gradients.
* `experiments/compare_avg_pred_grad.py`, `results/avg_pred_k{1,4,16}/`,
  `results/avg_pred_grad_comparison.json` — the direct average-prediction
  backward of §2.46 (`PAIR_AVG_PRED_K`); `results/avg_pred_k16_noreg/`,
  `results/avg_pred_k16_reg_split.json` — the image-loss vs regulariser split
  (`PAIR_SKIP_REG`).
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
* The synthetic Teapot capture contains no independent photometric/scale
  reference: no calibrated incident radiance, no known-reflectance reference
  surface, no exposure metadata.  The 1.306 dB reverse-scaling benefit
  (§4.14) is a relight-ground-truth diagnostic, not a result obtained from
  training observations alone.  The absolute base/light split cannot be
  independently pinned from this capture; reopening it requires a reference
  measurement recorded with the linear images (§4.38).

## Round 5 — Gaussian Emitter Representation and Acceleration

### 5.0 Gaussian compositing truncation and near-field visibility

**Question and pre-registration.**  The Head GS capture light (4,605 shell +
13 near-lamp Gaussians at r=0.757, 5 of them emissive, opacity 0.95) is
evaluated at depth K=2.  Three hypotheses were pre-registered: **H1** the
depth-2 cap truncates valid emission; **H2** the 8 zero-emission near
Gaussians occupy slots and attenuate (unintended occlusion); **H3** the
§4.49 ellipse rule zeroes emission only after ordering, so outside-ellipse
rays keep absorption without emission.  The angular index's conservativeness
was checked alongside.  Decision rules (locked): A, a depth/visibility
candidate improves both frozen objects under the formal protocol (+0.2 dB,
two seeds, no group regression) -> §5.1 adaptive near/far compositing; B,
operator effects are real but do not explain the quality gap -> stop depth,
move to near-lamp geometry/opacity; C, an implementation defect exists ->
fix it, keep the original results and build a strict paired comparison; D,
truncation is small or non-beneficial -> close and move to a new near-field
representation.

#### 5.0.1 Independent geometry diagnosis (reference reproduction)

A NumPy re-implementation of the deployed rules (sigma3 support hit, peak
density, alpha clamp 0.9999, nearest-hit order, cutoff 0.01, depth K, §4.49
boundary) was written from the specification, not from `gs_env.query`.
100,000 equal-area samples of the locked ellipse are shot from the GL origin;
rays composite the 13 near Gaussians only (the reference protocol).  Five
sampling seeds:

| K | zero-radiance rays (ref 41.743 / 8.050 / 0.806 / 0.806 %) | mean luminance (ref 508.295 / 533.521 / 540.764 / 540.825) |
|---|---:|---:|
| 2 | 41.55-41.84 % | 507.7-514.9 |
| 4 | 7.94-8.06 % | 533.1-540.4 |
| 8 | 0.755-0.811 % | 540.3-547.7 |
| 13 | 0.755-0.811 % | 540.4-547.7 |

The external numbers are reproduced within sampling noise (binomial SE 0.16 %
at K=2 and 0.009 % at K=8; mean SE ~2).  The independent NumPy compositor and
the PyTorch query agree to 4.5e-13 max / 2e-17 relative on the near set.  The
K profile (seed 0, 100k): zero fraction 60.9 / 41.8 / 26.9 / 8.1 / 0.8 % and
mean 447.7 / 507.7 / 526.3 / 533.1 / 540.3 for K = 1 / 2 / 3 / 4 / 8; the
near-lamp radiance is converged by K=8 (K=13 changes the mean by 0.06).
Classes at K=2: 41.0 % of rays are zero at K=2 but lit at K=13, 0.81 % are
zero at every depth, 46.7 % change by >1 %; the truncated energy is **6.05 %**
of the near-lamp total.  The first hit is a zero-emission Gaussian for
**61 %** of rays.

#### 5.0.2 Query operator audit (Q0 / Q1 / Q2)

Three operators on identical rays: **Q0** the deployed bounded entry (angular
index + §4.49 patch, imported from `tools/head_gs_bounded_eval.py`); **Q1**
brute force over all 4,618 Gaussians with the same support/order/boundary/
depth; **Q2** the far field from the index with all 13 near Gaussians
appended to every candidate set and de-duplicated.  Ray sets: 20k ellipse
probes; 11,119 §4.65 camera lamp-face rays; 50k object-surface rays from the
regenerated §4.65 grid (160k for the NeRF diagnostic).

| ray set | candidate miss (of valid) | rays with a miss | first hit missing | Q0 vs Q1 radiance MAE | Q2 vs Q1 |
|---|---:|---:|---:|---:|---:|
| ellipse | 0 | 0 | 0 | **0** (first/second ID 1.0; dL/do, dL/dd 0) | 0 |
| camera lamp face | 1.73 % | 9.99 % | **6.77 %** (second 5.26 %) | **27.86** (rel L1 5.9 %, max 2000) | **0** |
| object surface | 0 | 0 | 0 | 0 on non-boundary rays | 0 |

**Finding (implementation defect, category C).**  `AngularIndex` builds every
Gaussian's cone as `asin((B + s) / R)` with the **global environment radius
R = 1.5**, not the Gaussian's own radius.  The 13 near Gaussians sit at
r = 0.757, where the conservative cone is `asin((B + s) / r)`; the deployed
24.68° cone is too small.  The pipeline contains a mixed-index branch that
appends the near Gaussians to every bin, but it keys on `meta['n_far']` /
`meta['n_near']`, while the Head light stores `n_shell` / `n_local`, so the
branch **never activates**.  Consequences are confined to rays whose origin
is far from the scene centre relative to the lamp: camera-side lamp rays
(6.8 % of their first hits) and the light fit that used them.  Object-surface
rays are unaffected (origins <= 0.41; zero misses, Q0 == Q1 exactly on all
non-boundary rays), so the formal Head endpoints, §4.63's frozen-object
swap and the GS-vs-NeRF conclusions are unaffected on the object side.  A
second latent defect: the bounded entry ignores the index's fallback flag
and never brute-forces far-origin rays (fallback is 0 on today's sets, so it
does not bite yet).

Boundary ties: four of the 37 lamp-grid points have `gx^2 + gy^2 = 1`
exactly; rays through them flip between inside and outside with float
rounding (13.7 % of object rays within 1e-3 of the rim, MAE 105 between Q0
and Q1).  This is a numerical knife-edge of the §4.49 rule on exact-boundary
rays, not a candidate miss.  A corrected entry that appends the near
Gaussians is kept at `tools/head_gs_bounded_q2_eval.py`; on identical rays it
reproduces brute force exactly (MAE 0, first/second-hit agreement 1.0) and
its gradients are identical where the candidate sets agree.  On the 64
camera rays where the two candidate sets differ the radiance gradient also
changes (dL/do 0.81 relative L1, dL/dd 0.81), so the defect was visible to
the light fit that used those rays.

#### 5.0.3 Real-ray compositing analysis

**Camera lamp-face observations** (11,119 rays, all inside the ellipse; the
GS values stored by §4.65 reproduce with the same mean, 479.60):

| variant | MAE vs obs | rel L1 | zero predicted | bright rays (obs>50) predicted zero | bright observed energy lost |
|---|---:|---:|---:|---:|---:|
| Q0 K2 (deployed) | 486.4 | 0.845 | 37.2 % | 16.7 % | 24.4 % |
| Q2 K2 (= brute force) | 483.6 | 0.840 | 38.3 % | 17.5 % | 25.7 % |
| Q2 K4 | 501.8 | 0.872 | 5.8 % | 2.8 % | 4.0 % |
| Q2 K8 | 509.6 | 0.885 | 0.0 % | 0.0 % | 0.0 % |
| near-lamp only K2 | 483.6 | 0.840 | 38.3 % | 17.5 % | 25.7 % |
| zero-emission rows removed, K2 | 553.2 | 0.961 | 0.0 % | 0.0 % | 0.0 % |
| zero-emission rows removed, K8 | 619.5 | 1.076 | 0.0 % | 0.0 % | 0.0 % |

Four-class split at K=2: bright-and-zero 1,854 rays (24.4 % of the observed
bright energy), bright-and-nonzero 5,502, dim-and-zero 2,284, dim-and-nonzero
1,479.  At Q2 K8 no bright ray is lost (bright energy recovered 4.72 -> 5.48
M of 6.39 M observed), yet the per-ray MAE worsens because the added emission
lands on dim rays (3,763 dim rays become lit).  Depth 2 truncates real bright
energy on camera rays; depth 8 recovers it but distributes it wrongly.

**Object-surface rays** (160k stratified rays; NeRF's transplanted capture
light along the same rays is a **diagnostic reference only**, mean 152.6):

| variant | mean | MAE vs NeRF (non-boundary) | rel L1 | zero rays | rays closer than deployed |
|---|---:|---:|---:|---:|---:|
| Q0 K2 = Q2 K2 | 500.3 | 466.0 | 3.34 | 45.9 % | - |
| Q2 K4 | 543.0 | 501.8 | 3.54 | 8.4 % | 13.3 % |
| Q2 K8 | 551.3 | 508.6 | 3.58 | 1.3 % | 18.8 % |
| Q2 K13 | 551.4 | 508.7 | 3.58 | 0.0 % | 18.8 % |
| zero rows removed, K2 | 787.7 | 699.2 | 4.63 | 1.7 % | 15.1 % |
| zero rows removed, K8 | 839.0 | 750.3 | 4.92 | 0.0 % | 14.6 % |

Truncation on object rays: zero fraction 62.4 / 45.9 / 28.9 / 14.2 / 8.1 %
for K = 1 / 2 / 3 / 4 / 8; first hit zero-emission 61.1 %, first two both
zero 44.6 %; effective depth 7.57 and transmitted beta 0.043 at K=13; the
K=2-to-13 truncated energy is **9.28 %**.  Fixed-parameter deepening moves
the light **away** from the NeRF reference (466 -> 509 on non-boundary rays)
and no ray majority improves.  Removing the zero-emission Gaussians' opacity
(keeping the same slots) overshoots strongly (699/750), i.e. their
attenuation is a physically meaningful part of the fitted light: **H2
rejected**.

#### 5.0.4 Depth ablation with re-fit emission (normal equations)

The deployed emissions were fitted **under depth 2**, so fixed-parameter
deepening is not a fair test of H1.  The linear model y = L_shell(K) +
sum_j W_j(K) m_j is exact (alpha and beta depend only on geometry); W_j is
the composited weight of near Gaussian j, m_j >= 0 its luminance emission.
The normal equations A = W^T W + ridge I, b = W^T y are solved with NNLS
(ridge 1e-3) and validated against an explicit-matrix NNLS (max abs 0.0026).
Supervision: the 11,119 camera lamp-face pixels; **4-fold leave-one-rotation-
group-out** cross-validation; the object-side diagnostic applies each fold's
emission to the 160k object rays and averages.

| K | held-out camera MAE | rel L1 | object MAE vs NeRF (nb) | rays closer than deployed |
|---|---:|---:|---:|---:|
| 2 | **354.8** | 0.616 | 488.5 | 41.4 % |
| 4 | 362.7 | 0.630 | 449.5 | 43.2 % |
| 8 | 368.2 | 0.639 | **438.4** | 43.7 % |
| 13 | 368.1 | 0.639 | 438.4 | 43.7 % |

The refit improves the camera fit over the deployed light (486 -> 355 at
K=2) but makes the object-side agreement worse than the deployed light at
K=2; deeper refits improve the object-side diagnostic while degrading the
camera fit.  All 13 rows become positive (means 139-1071).  No depth has a
stable advantage across the two references, and no refit wins a per-ray
majority against the deployed light: H1 is **not supported as the
explanation of the quality gap** (category B).

#### 5.0.2b H3: the ellipse boundary as an absorbing halo

Synthetic rings on the lamp plane (20k rays each; near-lamp only and full
model): inside (m<0.9) and the inner rim (0.9< m <1.0) are unchanged by the
boundary rule; the outer rim (1.0< m <1.1) is zeroed completely — mean
luminance 0.00 (K=2) / 0.02 (K=13) with the rule, 395 / 416 without it (full
model), i.e. the near Gaussians absorb the shell light while emitting
nothing.  224 camera rays over 180 frames cross just outside the ellipse
(1< m <1.15) and are unoccluded: the observation keeps **30.8 % of them
bright** (mean 267), the model with the rule renders all of them black
(MAE = obs mean), the model without the rule matches the bright fraction
(32.6 %) but overshoots the magnitude (mean 321/394, MAE 453).  The hard
ellipse cut therefore removes a small but real observed bright population
just outside the fitted footprint: H3 is **partially confirmed as a
footprint/geometry issue**, not a compositing-depth issue.

#### 5.0.5 Native paired entry check (debug level)

Three internal frames of the frozen GS endpoint were rendered at 64 spp with
the same seed, once through the deployed entry and once through the Q2
entry.  Frame 0004 (no lamp) and file 0017 (409 lamp pixels) are
**bit-identical** between Q0 and Q2 (foreground PSNR 21.021 / 32.897 in both,
max difference 0.0; file 0017's 252 §4.65 lamp-face rays have no Q0/Q2
difference either).  The index defect bites only where the camera geometry
produces large centre-to-lamp angular offsets (per-frame lamp-ray change
counts: cached frame 167 -> file 0185, 218 of 298 rays, max 2000; 117
180/186; 77 197/391).  File 0185 (137 lamp pixels) was rendered with both
entries: **foreground identical** (PSNR 30.82896 vs 30.82896, difference
3e-7 dB; zero foreground pixels changed by >1e-4) while the **background
lamp changed** (mean |ΔsRGB| 0.296 over the lamp pixels, max 1.0).  The
correction therefore does exactly what the audit predicted: it repairs the
camera-side lamp rendering and leaves the object illumination untouched.
The paired 256-spp formal render was **not** run: the correction has no
object-side effect and no candidate cleared the diagnostic bar (decision
rules), so the §5.0.5 budget was not spent.  The renders are saved as
`entrypair_*.npz` and the comparison is in `results/head_compositing_50/
figures/fig_entrypair.png`.

#### 5.0.6 Speed baseline and the fused-kernel facts

200k object rays, float64, candidate_k 305, RTX 4070 Ti SUPER:

| item | time | per ray |
|---|---:|---:|
| Q0 forward, K=2 | 351 ms | 1.76 us |
| Q2 forward, K=2 | 369 ms | 1.84 us |
| Q0 forward, K=8 | 360 ms | 1.80 us |
| Q1 brute force, K=2 (32k) | 633 ms | 19.3 us |
| backward, K=2 (32k) | 96 ms | 3.0 us |
| index select alone | 74 ms | 0.37 us (21 % of the query) |

Stage split (32k rays, 305 candidates): gather 3.3, coordinate transforms
21.0, support hit 9.2, density 9.4, sort 1.2 ms; the float64 einsum
coordinate transform dominates.  Peak memory 5.37 GB at 200k rays (float64
candidate tensors); brute force 3.06 GB at 64k.  float32 is 25 % faster but
changes the result by 13.2 % mean relative L1 (the depth-2 two-slot race is
ill-conditioned: a 3e-8 direction perturbation already flips slot occupancy;
this is also why exact-boundary rays flip).  All 4,618 Gaussians are
isotropic (shell scale 0.04309, near 0.008785, all three axes equal),
identity quaternion, degree-0 SH, one opacity (0.95) and fixed geometry, so
an analytic ray-sphere support, constant per-Gaussian emission and a fused
candidate gather/composite kernel are directly feasible; the 5.4 GB
candidate-tensor footprint is the first target.

#### 5.0 Decision

* **C (implementation):** the angular index is not conservative for the near
  Gaussians (global-radius cone; the mixed-index branch never activates
  because the metadata keys differ).  Scope: camera-side rays and the
  camera-based light fit; object-side illumination is exact (verified on
  three ray populations and a native paired entry check).  The fix is
  `tools/head_gs_bounded_q2_eval.py` (append the 13 near Gaussians); it is
  exact against brute force and costs ~5 % query time.  Existing formal
  Head results remain valid on the object side; future camera-side fitting
  or background rendering must use the corrected entry.
* **H1 (category B):** depth-2 truncation is real (45.9 % zero object rays,
  9.3 % truncated energy; 24 % of the bright camera-lamp energy) but neither
  fixed-parameter deepening nor a depth refit produces a stable improvement
  across the camera and NeRF references; no formal render candidate.  Stop
  increasing depth.
* **H2: rejected.**  The zero-emission Gaussians' attenuation is needed
  (removing it degrades both references by 30-60 %).
* **H3: partially confirmed** as an absorbing halo / hard footprint that
  clips observed bright light outside the ellipse; a geometry/representation
  issue to address next, not a compositing-depth issue.
* **Next single experiment:** a **soft / learned near-lamp footprint**
  (per-Gaussian emission envelope replacing the hard ellipse cut), fitted on
  the training-side lamp pixels under the corrected entry, evaluated with
  the formal paired frozen-object protocol (16 frames, 256 spp, two seeds).
  Expected payoff: the clipped bright population (30.8 % of outside-rim
  observed pixels) plus a smoother penumbra, without touching object
  training.
* The 20 sealed test views, the Teapot endpoints (27.3344 / 27.7021), the
  Head endpoints (26.9634 / 31.2491) and all paused arms are untouched.

**Sampling limitation (recorded during §5.2).**  The 2.43 M object rays share
only **416 distinct lamp-plane sample positions** (26 per frame, shared by
all surface points of that frame).  R3 (0.9 <= r < 1) is covered by only
**20 distinct positions**, and **4 of the 16 frames (cached indices 4, 49,
71, 116) do not sample R3 at all**.  The native region replacement was
completed on frame 0017 only; R3's independent foreground gain is inferred
from the edge-minus-out comparison (edge +1.25 dB, out +0.03 dB), not measured
directly.  The radial redistribution of the near emission stays a quality
hypothesis for a later round and is not tuned here.

### 5.1 Continuous spatial support modeling

**Question and pre-registration.**  §5.0 showed that the hard ellipse cut
deletes observed light just outside the fitted lamp footprint and that
deepening the compositing does not pay.  §5.1 asks whether the *shape* of the
near-lamp support (hard vs continuous, emission vs occlusion) is a real
lever for the object illumination or only a camera-side symptom.  Decision
rules (locked): A, a candidate improves both frozen objects under the formal
protocol (+0.2 dB, two seeds, no group regression); B, camera-side gain
without object-side gain -> close background-only support tuning; C, hard
boundary removal helps but continuity does not -> keep the simple filter;
D, the boundary regions contribute little to the foreground, or no candidate
is stable -> close the line and move to query acceleration; E, a stable gain
with a large cost -> keep as a precision candidate.

Q2 (the §5.0 corrected entry) is the correctness baseline everywhere.
max_depth stays 2, the 4,605 shell + 13 near Gaussians, their geometry,
opacity and emission, the SDF/BSDF and the samplers are unchanged.

#### 5.1.1 Continuous sampling and radial attribution

The 7x7 lamp grid (whose points could sit exactly on the ellipse) is replaced
by continuous sampling.  Camera side: every training frame, background
pixels whose ray positively crosses the lamp plane with r < 1.6 (pixel-centre
rays, SDF-occlusion tested, dense window): **28,179 rays over 68 frames**.
Object side: 93,397 GS-endpoint surface points (93,035 NeRF-endpoint) times
26 equal-area random points on the lamp plane inside r < 2.0: **2.43 M /
2.42 M rays**.  Every object ray is positively intersecting and every
camera ROI ray is positive by construction, so the boundary rule applies to
all analysed rays (R0, the no-positive-intersection class, is empty in these
populations); the effective hit count is at most 2 everywhere by the depth
cap, and the transmittance enters through the composited weights; the solid-angle weight of each sample (dA |D.u| / t^2)
is used for energies.  Radial bins R1..R7 = 0.7 / 0.9 / 1.0 / 1.1 / 1.3 /
1.6.

**Camera ROI** (mean luminance per region; Q2 = variant A; the NeRF capture
light along the same rays is a diagnostic, mean 247.5):

| region | n | obs | Q2 | NeRF | Q2 MAE | NeRF MAE | obs energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| R1 r<0.7 | 5,522 | 728.3 | 571.1 | 581.0 | 501.5 | 164.9 | 43.8 % |
| R2 0.7-0.9 | 3,520 | 477.6 | 394.9 | 353.5 | 468.4 | 136.1 | 18.3 % |
| R3 0.9-1.0 | 2,080 | 336.6 | 348.4 | 250.5 | 461.2 | 98.4 | 7.6 % |
| R4 1.0-1.1 | 2,332 | 262.3 | 0.0 | 193.8 | 262.3 | 77.6 | 6.7 % |
| R5 1.1-1.3 | 5,260 | 204.1 | 0.0 | 147.0 | 204.1 | 62.7 | 11.7 % |
| R6 1.3-1.6 | 9,465 | 114.7 | 0.0 | 81.9 | 114.7 | 36.5 | 11.8 % |

Overall the Q2 light gives MAE **289.2** on the camera ROI against the
observation, the NeRF light **87.0** (corr 0.94).  R4-R6 carry 30.2 % of the
observed ROI energy; Q2 renders all of it black (the hard cut zeroes the near
emission and the shell is dark there: L_shell mean 0.0-0.8 per region).  The
outside light is **missing lamp emission**, not a dark background.

**Object side** (solid-angle weighted; identical on both endpoints):

| region | weight share | NeRF energy | Q2 energy | Q2 wMAE | Q2 error share |
|---|---:|---:|---:|---:|---:|
| R1 r<0.7 | 10.96 % | 65.4 % | 51.3 % | 576.3 | **51.6 %** |
| R2 0.7-0.9 | 8.79 % | 19.0 % | 33.9 % | 414.4 | **29.8 %** |
| R3 0.9-1.0 | 4.73 % | 5.2 % | 14.8 % | 362.3 | **14.0 %** |
| R4 1.0-1.1 | 5.27 % | 3.1 % | 0.0 % | 31.8 | 1.4 % |
| R5 1.1-1.3 | 11.73 % | 4.7 % | 0.0 % | 21.6 | 2.1 % |
| R6 1.3-1.6 | 22.46 % | 2.2 % | 0.0 % | 5.3 | 1.0 % |
| R7 1.6+ | 36.06 % | 0.4 % | 0.03 % | 0.65 | 0.2 % |

The object-side light-model disagreement is **95.4 % in R1-R3** and **4.4 %
in R4-R6**.  Q2's near emission is outward-shifted relative to the NeRF
light: energy shares R1 51 % vs 65 %, R2 34 % vs 19 %, R3 15 % vs 5 %.

#### 5.1.2 Native region replacement (diagnostic, 64 spp)

The frozen GS endpoint is rendered with the Q2 GS light as the base, and a
radial region of the lamp plane is replaced by the NeRF capture light
(mixed-light mechanism of §4.64, Q2 entry).  Frame 0017 (a lamp-visible
training frame), seeds 1/2, 512^2, 64 spp, foreground sRGB PSNR:

| mode | seed 1 | seed 2 | mean | delta vs base | fg MAE |
|---|---:|---:|---:|---:|---:|
| base (Q2 GS) | 32.897 | 32.956 | 32.927 | - | 0.01444 |
| full NeRF | 32.742 | 32.686 | 32.714 | **-0.21** | 0.01687 |
| core r<0.9 -> NeRF | 33.640 | 33.450 | 33.545 | **+0.62** | 0.01415 |
| edge 0.9-1.3 -> NeRF | 34.145 | 34.213 | 34.179 | **+1.25** | 0.01346 |
| out 1.0-1.3 -> NeRF | 32.962 | 32.946 | 32.954 | **+0.03** | 0.01431 |

The outside-halo replacement (out) has **no native foreground effect**; the
gain of the edge replacement comes from the **inner rim R3 (0.9 <= r < 1.0,
inside the ellipse)**, and the core replacement is second.  The full NeRF
light is slightly worse on this frame, consistent with the per-frame spread
of §4.63.  The second frame (0185) was stopped after the attribution was
established; 64 spp is debug-level and not an acceptance metric.

#### 5.1.3 Support-domain variants

Four compositions, all under the deployed depth-2 ordering (Q2 candidates):
L_full without the ellipse clipping; L_shell with the 13 near Gaussians
removed; L_near and L_far_att accumulated under L_full's ordering and
transmittance.  Identities: L_full = L_near + L_far_att (max abs 0.0) and
L_A = L_far_att + H(r) L_near equals Q2 on the same rays (max abs 0.0).
Variants: A (Q2), B = H L_full + (1-H) L_shell, C = L_far_att + G(r,tau)
L_near, D = G L_full + (1-G) L_shell, with H = 1{r<=1}, G =
sigmoid((1-r)/tau), tau in {0.025, 0.05, 0.1, 0.2}.

Camera ROI (MAE vs observation) and object rays (weighted MAE vs the NeRF
diagnostic, GS endpoint):

| variant | camera all | camera core r<0.9 | camera outer 1.0-1.6 | object wMAE |
|---|---:|---:|---:|---:|
| A (Q2) | 289.16 | 488.65 | 162.44 | 122.35 |
| B (hard + shell) | 289.09 | 488.65 | 162.32 | 122.38 |
| C tau=0.025 | 286.28 | 488.35 | 163.74 | **120.42** |
| C tau=0.05 | 284.42 | 484.70 | 166.37 | 120.97 |
| C tau=0.1 | **282.91** | 471.26 | 173.92 | 123.13 |
| C tau=0.2 | 284.27 | **446.61** | 190.75 | 127.76 |
| D tau=0.05 | 284.37 | 484.69 | 166.30 | 121.00 |
| D tau=0.1 | 282.87 | 471.25 | 173.87 | 123.17 |

B is identical to A because the shell is dark outside the ellipse (the hard
boundary's *occlusion* alone removes almost nothing on these rays; the loss
is the suppressed near emission).  The soft variants trade the core against
the outer halo: tau=0.2 improves the core by 8.6 % but worsens the outer by
17.4 %, and the total ROI energy ratio stays 0.57-0.58 in every case -- the
missing 43 % is in the outer regions where the restored light is too weak.
The object side prefers the sharpest tau (0.025, -1.6 %); the camera side
prefers tau=0.1 (-2.2 %): the two references rank the taus oppositely.

#### 5.1.4 Energy matching

The near-lamp emitted energy is measured on a fixed probe set (400 object
surface points x 512 Fibonacci directions, equal solid angle).  The soft
boundary reduces the emitted near energy by 4.4 % (tau=0.025) to 14.7 %
(tau=0.2); the matching scales are 1.046 / 1.083 / 1.141 / 1.172.  Scaling
the near emission back to the Q2 energy and repeating the comparison:

| variant | camera MAE (matched) | object MAE, unweighted (matched, GS) |
|---|---:|---:|
| A (Q2) | 289.16 | 111.46 |
| B matched tau=0.05 | 299.21 | 119.75 |
| C matched tau=0.025 | 291.61 | 113.61 |
| C matched tau=0.1 | 298.95 | 127.27 |
| C matched tau=0.2 | 302.50 | 136.92 |

With the probe-set scale, every variant is **worse** than A on both
references: the probe scale leaves 3-22 % extra near energy on the evaluation
populations (the probe integrates the whole sphere, the ray sets concentrate
on the lamp side).  A stricter control matches the near energy **on each
evaluation population itself** (training-side rays only; no sealed view):
s_pop = 1.02/1.01/0.99/0.96 on the object rays and 1.00/1.00/1.00/1.00 on
the camera ROI for tau = 0.025/0.05/0.1/0.2.  Under this exact matching the
camera MAE becomes 286.2 / 284.2 / **282.4** / 283.8 (A 289.2) and the
object-side MAE 110.9 / 111.5 / 112.6 / 114.7 (A 111.5, GS endpoint;
NeRF endpoint 110.4 / 111.0 / 112.1 / 114.1 vs A 110.9).  So a **small real
spatial-redistribution effect exists on the camera side** (-2.3 % at
tau=0.1), while the object side is flat to negative unless tau is very small
(-0.5 % at tau=0.025).  The §5.1.3 gains are therefore mostly, but not
entirely, an energy effect; they remain far below the pre-registered bar and
rank the taus oppositely on the two references.  This is the §5.1.4
decoupling the pre-registration asked for.

#### 5.1.5b Native soft-support screen (64 spp)

Before the formal protocol, the soft entry (`tools/head_gs_bounded_soft_eval.py`,
variant C with G(r,tau) on the near emission, occlusion unchanged) is rendered
on the same frame and seeds as the attribution:

| variant | seed 1 | seed 2 | mean | delta | fg MAE |
|---|---:|---:|---:|---:|---:|
| Q2 base | 32.897 | 32.956 | 32.927 | - | 0.01444 |
| C tau=0.1 raw | 33.031 | 33.180 | 33.106 | **+0.18** | 0.01432 |
| C tau=0.1, energy x1.141 | 32.365 | 32.552 | 32.458 | **-0.47** | 0.01493 |
| C tau=0.2 raw | 32.037 | 32.347 | 32.192 | **-0.73** | 0.01492 |

The raw tau=0.1 gain is below the pre-registered +0.20 dB bar and **inverts
under energy matching**, exactly as §5.1.4 predicts: the soft boundary helps
by dimming the rim, not by redistributing it.  tau=0.2 overshoots the dimming
(the NeRF R3/Q2 R3 ratio is 0.72; G(0.95,0.2)=0.56).  Both seeds agree in
sign.  The formal 256-spp paired protocol (§5.1.6) is therefore **not
entered**: no candidate clears the gate.

#### 5.1.5 Tau selection

4-fold leave-one-rotation-group-out on the camera side: every group improves
for raw tau <= 0.1 (group 0 297.6 -> 290.8, 90 288.2 -> 281.3, 180 301.7 ->
297.1, 270 268.1 -> 262.0 at tau=0.1); the object side ranks tau=0.025 first
and tau>=0.1 negative.  Under energy matching no tau is positive on either
side.  No candidate meets the §5.1.6 gate (both objects, +0.2 dB, two seeds,
MAE improved), so the formal native paired evaluation is not entered.

#### 5.1 Decision

* The hard support boundary is a **camera-side symptom**: R4-R6 hold 30 % of
  the observed ROI energy and Q2 renders them black, and the NeRF light
  explains them with MAE 87 vs Q2 289.  On the object side the same regions
  carry only **4.4 %** of the light-model disagreement; the native
  replacement confirms it (outside-halo -> NeRF +0.03 dB).  The native gain
  sits at the **inner rim R3 (0.9 <= r < 1.0)**: edge replacement +1.25 dB,
  core replacement +0.62 dB.  Q2 is outward-shifted relative to the NeRF
  light (energy shares R1 51 % vs 65 %, R3 15 % vs 5 %).
* Soft emission boundaries and mixed support-shell blending change mostly the
  total emitted energy: with exact population energy matching the camera side
  keeps a <=2.3 % gain while the object side is flat to negative; the native
  screen's raw +0.18 dB inverts to -0.47 dB when energy-matched.  The
  support-shape line is closed (category D/B); no learnable anisotropic
  support is pursued.
* The native soft-support screen confirms the energy interpretation: raw
  tau=0.1 gives +0.18 dB (below the +0.20 bar), the energy-matched control
  -0.47 dB, tau=0.2 -0.73 dB.  The §5.1.6 native paired protocol is
  therefore not run (no qualifying candidate, category D/B).
* **Next single experiment:** an energy-preserving **radial redistribution of
  the near-lamp emission at the rim** (per-row/per-radial-bin re-fitting
  under Q2, camera supervision as in §4.48, evaluated on the object-ray NeRF
  diagnostic and then one formal paired render).  The camera halo (R4-R6) is
  recorded as a secondary background-rendering item, not the object-side
  target.

### 5.2 Efficient differentiable Gaussian radiance queries

**Question and pre-registration.**  §5.0/§5.1 left the query operator as the
computational bottleneck: Q2 evaluates every candidate with the full
quaternion/scale transforms and an all-candidate density, at float64, and the
Dr.Jit backward re-executes the whole candidate query.  §5.2 develops actual
algorithms under a fixed physical model (Q2 semantics: sigma3 support,
depth 2, cutoff 0.01, alpha clamp, ellipse boundary, near-lamp Gaussians
appended).  Targets (research goals, not promises): forward >= 2x,
incremental peak memory -50 %, advanced forward >= 4x and full query with
backward >= 3x.  The 4,618-Gaussian Head light is validated from the
checkpoint at run time (isotropic scales, identity quaternions, degree-0 SH,
single opacity, fixed geometry); any precondition failure falls back to the
generic implementation.  The object, cameras, materials and light are
unchanged; the 20 sealed views are untouched.

#### 5.2.1 Fair baseline

Measurement fixes over §5.0: inputs are pre-moved to the GPU and the timed
region contains only the query; forward and forward+backward are separated;
pure backward is measured from the cached hits; the incremental peak is
`max_memory_allocated - allocated_before`; 3 warm-ups and 7 repeats (3 for
1M rays), median/p10/p90.  Ray sets: camera ROI (28,179), object surface
(2.43 M, subsampled/repeated per size), stress rays (boundary r=1 exactly,
tangent +/-1e-6, no-hit, single-hit, near-lamp, far-origin fallback), all
float64, candidate_k 305, max_depth 2.

Median forward, 65,536 rays (ms):

| set | Q2 | V1 | V2 | V3 |
|---|---:|---:|---:|---:|
| camera | 122.2 | 65.0 | 49.4 | 47.2 |
| object | 122.3 | 64.2 | 48.3 | 47.1 |
| stress | 121.6 | 64.7 | 49.3 | 48.0 |

At 1,000,000 rays (object): Q2 1846.5 ms (1.85 us/ray), V1 980.0, V2 747.1,
**V3 720.9 ms (0.72 us/ray, 2.56x)**.  Forward+backward at 65,536 rays:
Q2 203.6 ms, V3 48.7 ms (**4.18x**), V4 forward+sparse-backward 49.9 ms;
pure V4 backward 2.6-3.2 ms at <=200k rays and 7.4 ms at 1M
(0.007-0.04 us/ray).  Brute force (Q1) on 8,192 rays: 30.5 ms
(3.72 us/ray).  Incremental peak memory at 65,536 rays: Q2 3699 MB,
V3 **1220 MB (-67 %)**; at 1M: 3722 vs 1220 MB.

#### 5.2.2 Analytic isotropic support (FastQuery-V1)

`gs_env/fast_query.py` precomputes sigma^2, 9 sigma^2, opacity, emission and
the near/shell masks from the checkpoint (the structure is re-verified at run
time; anisotropic/non-identity environments raise `FastUnavailable` and fall
back).  The support test is the analytic ray-sphere form
`v=o-c; a=d.d; b=v.d; c=v.v-9 sigma^2; disc=b^2-ac; t=(-b-sqrt(disc))/a`
with the original validity rules (`disc>0, a>0, c>0, t>0`).  No rotation
matrix, no quaternion, no local 3x3 tensors.  Candidates, ordering, boundary,
depth and composition are unchanged.  Against Q2 on camera and object rays:
max abs 2.6e-11, relative L1 3.1e-15, first/second hit ids 100 %; dL/do and
dL/dd relative L1 0 (cosine 1.0).  Forward 1.87-1.90x.

#### 5.2.3 Lazy density (FastQuery-V2)

The support-hit distance only is computed for every candidate; the two
nearest valid hits are selected by `topk`; only those two gather their
parameters and evaluate the density/alpha.  Zero-emission Gaussians are not
removed: they still win slots and attenuate.  V2 is identical to V1 to
2.6e-11 and adds a further 1.31x (total 2.53x); the all-candidate
density/alpha pass was ~27 % of Q2's query.

#### 5.2.4 Candidate split, merge and the fallback defect (FastQuery-V3)

The shell-only angular index (4,605 Gaussians) and the 13 near Gaussians are
kept as disjoint sets; the global nearest two are merged from the two
per-set top-twos (exact: the global top two are a subset of the union), so
no `(M,K,13)` duplicate tensor or `idxs[:,:,None]==extra[:,None,:]` check is
built.  The stress audit against brute force (200,000 rays) exposes a latent
Q2 defect: on far-origin rays the index's fallback is never executed by the
Q2 entry, giving **relative L1 0.644 vs Q1** (16.7 % of the stress set is
fallback).  V3 now brute-forces the fallback rays exactly: fallback-only
relative L1 **0.0**, ids 100 %, whole-set relative L1 0.077 (the residual is
the exact-boundary knife-edge class, reported separately; Q2 itself is 0.644
on the same set).  Memory is the (M,K) candidate tensors plus inputs only:
1220 MB flat from 8k to 1M rays.

#### 5.2.5 Sparse backward (FastQuery-V4) and the Dr.Jit cache

The forward caches the two hit ids, validity, the per-ray boundary flag and
the local masks.  `FastEnv.backward_hits` recomputes only the two-hit
composition with autograd, never the candidate query.  In `gs_env_op.py` the
cache lives on the CustomOp instance: the fast forward stores it,
the Dr.Jit backward consumes it chunk-wise and frees it; a light whose SH
requires gradients (`gs.sh.requires_grad`) is excluded and uses the original
path, so no silent detach.  Chunk sizes and wavefront boundaries are
irrelevant to the cache because ids are stored per ray.  Verified: sparse
backward equals the autograd backward of the same forward exactly
(max 0.0); forward+backward 4.2x over Q2; repeated forward/backward gives
bit-identical outputs and finite gradients; empty inputs and no-hit rays
return finite zeros.

#### 5.2.6 Fused CUDA forward

The environment (RTX 4070 Ti SUPER, torch 2.0.1+cu118, Windows) has nvcc 12.1
and VS2019.  `gs_env/csrc/fast_query_kernel.cu` implements one thread per ray:
a streaming pass over the candidate list keeps the two smallest support hits
in registers; a second pass evaluates density/alpha/emission for the two and
composes.  Build issues resolved without touching the environment: ninja
installed into the env; `vswhere` added to PATH; `DISTUTILS_USE_SDK=1`;
`long` -> `int64_t` for the Windows `data_ptr` ABI.  Against V3 on 65,536
object rays: max abs 0.0, relative L1 0.0 (bit-identical), ids 100 %; kernel time
**0.835 ms (0.0127 us/ray, 58.5x V3)**; a naive wrapper including per-call
input shuffling is 13.3 ms, so the candidate lists (index select) are now the
bottleneck.  The extension is built on demand by
`torch.utils.cpp_extension.load` (cache outside the repository); the
installed nerfemitter environment is unchanged apart from the pure-Python
`ninja` package.  A CUDA backward was not implemented (the sparse PyTorch
backward is used).

#### 5.2.7 Numerical precision (float32 / mixed)

P0 = Q2 (float64), P1 = V3 float64, P2 = V3 all-float32, P3 = mixed
(selection/boundary float64, density/composition float32).  On the continuous
ray sets the §5.0 "13.2 % float32 difference" does **not** reproduce: it was
the exact-boundary grid artefact.

| set / rays | P2 rel L1 | P2 id0 agree | P3 rel L1 | P3 id0 agree |
|---|---:|---:|---:|---:|
| camera 8k / 65k / 200k | 2.66e-4 / 2.31e-4 / 2.37e-4 | 99.96 / 99.96 / 99.97 % | 1.13e-6 / 1.17e-6 / 1.18e-6 | 100 % |
| object 8k / 65k / 200k | 1.04e-5 / 8.31e-5 / 3.07e-4 | 99.98 / 99.98 / 99.98 % | 8.9e-7 / 9.2e-7 / 9.1e-7 | 100 % |
| stress (boundary/ties) | 0.97 / 0.50 / 0.91 | 100 / 99.99 / 83.3 % | 0.97 / 0.50 / 0.36 | 100 % |

P2 zero-flips <= 1e-4 on continuous rays and 9-18 % on the stress set; P3
gradients relative L1 3.6e-6 (cosine 1 - 9e-12); P1 gradients relative L1
8e-15.  Reading: float64 is kept as the default for strict equivalence;
all-float32 is a usable approximation only where no exact-boundary ties
exist; mixed precision is effectively exact (1e-6) and is the recommended
mode if a speed/precision trade is wanted.  The residual P2/P3 stress error
is the discrete-knife-edge class (identical hit distances / exact rim), not
floating-point arithmetic on the smooth part.

#### 5.2.8 Correctness acceptance

`tests/test_fast_query.py` (run through `experiments/tests_52_run.py`, since
the nerfemitter env has no pytest and pip cannot reach an index): **8/8
pass**.  Covered: structure validation; V1/V2/V3 vs Q2 (max < 1e-5, rel
< 1e-6); V3 hit ids vs brute force (100 %); dL/do, dL/dd vs Q2 (rel < 1e-5);
sparse backward vs autograd (max 0.0); chunk consistency (< 1e-9); empty and
no-hit inputs finite; repeated forward/backward bit-identical with finite
gradients.  Gradient checks use random cotangents; a finite-difference check
was made implicitly through the Q2 parity (the Q2 operator itself is the
validated reference).  The stress/fallback audit adds the exact-boundary
class analysis: 7.7 % relative L1 vs brute force on the whole 200k stress
set, **0.0** on fallback rays.

#### 5.2.9 Native pipeline

**A. Query level, same 200,000 object rays, same inputs pre-moved:**
GS Q2 1.868 us/ray, GS fast (V3) **0.761 us/ray**, NeRF emitter **1.154
us/ray**.  The fast GS query is 2.45x faster than Q2 and 1.52x faster than
the NeRF emitter on identical rays.

**B. Native forward render** (frozen GS endpoint, frame 0017, 512^2, 64 spp,
seed 1, same pipeline):

| entry | wall | fg sRGB PSNR |
|---|---:|---:|
| Q2 | 32.2 s | 32.897 |
| fast (V3) | **13.0 s** | 32.897 |
| NeRF light on the GS object | 18.1 s | 32.742 |
| NeRF endpoint object | 18.4 s | 35.516 |

Render speedup 2.47x over Q2 and **1.39x over the NeRF light**; the Q2 and
fast renders differ by at most 4.9e-4 per pixel (the float32 output rounding)
with identical foreground PSNR.  The NeRF endpoint object scores higher
because its object was trained with its own light; the controlled comparison
is the NeRF-light row.

**C. One real training step** from the copied step-2319 endpoint
(`outputs/synthetic/head_step52_*`, the formal endpoint untouched), 2320 ->
2321, 8.65 M rays per query, 30 forward and 6 backward query calls:

| entry | render | backward | total | peak | fwd query | bwd query |
|---|---:|---:|---:|---:|---:|---:|
| Q2 | 391.8 s | 265.3 s | **662.0 s** | 4.77 GB | 481.3 s | 166.7 s |
| fast (V3+V4) | 159.9 s | 59.2 s | **224.3 s** | 2.63 GB | 191.7 s | 18.8 s |
| fast repeat | 160.2 s | 59.1 s | 224.0 s | 2.63 GB | 191.9 s | 18.7 s |

Step speedup **2.95x**, render phase 2.45x, backward phase 4.48x, forward
query 2.51x, backward query **8.87x**, peak memory -44.8 %.  The repeat lands
within 0.15 % of the first run.  The single-step parameter deltas: Q2 vs fast
max |dSDF| 1.57e-5, |d reflectance| 8.2e-6; fast vs fast repeat 2.84e-5 /
2.1e-7.  The Q2-vs-fast difference is **below the natural repeat-to-repeat
fluctuation** of the same entry, i.e. the fast path reproduces the training
step to within sampling noise.  A full 2320-step retrain is not started.

#### 5.2 Decision

* Four PyTorch algorithm versions and one fused CUDA forward were
  implemented and validated: V1 analytic isotropic support (1.90x), V2 lazy
  density (2.53x), V3 split candidates + exact merge + exact fallback
  (2.56x forward, 4.18x forward+backward, -67 % incremental memory), V4
  sparse backward with a per-op Dr.Jit hit cache (backward query 8.87x), and
  the CUDA kernel (58.5x over V3 for the kernel body, 0.0127 us/ray).
* Against the stated goals: forward >= 2x **met** (2.56x), incremental peak
  memory -50 % **met** (-67 %), full query with backward >= 3x **met**
  (4.18x), training step >= 2x **met** (2.95x), native render faster than the
  NeRF emitter **met** (1.39x).
* The Q2 operator had a second real defect, found by the stress audit: the
  index fallback was never executed, so far-origin rays got wrong radiance
  (relative L1 0.644 vs brute force).  V3 fixes it exactly.  This does not
  affect the formal Head results (no fallback ray in their ray sets) but it
  is a correctness fix for general use.
* Remaining bottleneck: the angular index select (23-24 ms per 65k rays,
  ~50 % of V3's forward), then the float64 support pass.  The fused kernel
  shows the fused body is ~60x cheaper than the PyTorch stage, so the next
  step is to fuse the index/select into the kernel (or replace it with a
  BVH/sphere-hierarchy built once per fixed environment).
* **Next single experiment:** fuse candidate selection into the CUDA kernel
  (fixed-environment sphere hierarchy built once at load) and extend it to
  the backward, so the whole query becomes one fused op; then re-run the
  single-step comparison and the native render.

### 5.3 Shell-intersection indexed fused Gaussian query

**Question.**  §5.2 left the query at 0.72 us/ray in PyTorch (V3) and showed
that the candidate scan dominates: the index lookup itself cost 23.6 ms per
65k rays while the fused kernel body cost 0.8 ms.  §5.3 replaces the
direction-based cone with a **shell-exit** cone, moves the candidate table
lookup inside the CUDA kernel, and wires the result into the Dr.Jit op as a
runtime-switchable backend.  The light (geometry, SH, opacity), depth 2,
sigma3 support, cutoff/alpha clamp, the ellipse rule and the zero-emission
occlusion semantics are unchanged; the object, cameras, vMF guiding and the
sealed views are untouched.  Default behaviour is unchanged
(`GS_FAST_QUERY=0`); the new path is `GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell`.

#### 5.3.0 Baseline corrections

* **Timing scope.**  §5.2's 0.835 ms was kernel-body-only (candidates,
  boundary and packing prepared beforehand) and 13.3 ms was a naive wrapper.
  All numbers below separate *kernel only*, *complete forward query* and
  *complete forward + backward*, and every speedup uses the complete-query
  denominator.
* **Bit-identity claim corrected.**  The §5.2 kernel equals V3 to max
  1.0e-11 (different summation order), not bit-identically; the current
  `cuda.json` records the same.  V3 itself differs from Q2 by 2.6e-11.  The
  RESULTS wording is corrected.
* **Precision.**  A corrected mixed mode (P3c: float64 selection and
  ellipse flag, float32 density/composition of the two selected hits) is
  measured separately from the all-float32 mode; the native float32 ray
  interface is tested explicitly.  Main results stay float64.
* **Guarded artefacts.**  SHA256 of the formal configs, the GS and NeRF
  checkpoints and the light file were recorded before the experiments
  (`results/shell_query_53/hashes_before.txt`) and re-checked afterwards;
  training used copied checkpoints in new run directories only.

#### 5.3.1 Shell-exit geometry and the conservative cone

For a ray from inside the shell (|o| <= B) the forward intersection with the
shell is `t_exit = (-b + sqrt(b^2 - a c))/a` with `a = d.d`, `b = v.d`,
`c = v.v - R^2`, and the search direction is `u = (v + t_exit d)/R`.  Write
`o = z + (o.d) d` with `|z| <= B`; the exit point is `F(z) = z +
sqrt(R^2-|z|^2) d`.  A ray hits the support sphere (radius s_i) of a Gaussian
only if `|z - w| <= s_i` (`w` = perpendicular part of the centre).  Projecting
the centre radially onto the shell adds `|r_i - R|`, so `|z - w'| <= S_i =
s_i + kappa |r_i - R|`.  Since `|dF/dz| <= R/sqrt(R^2-|z|^2)` and
`|z(t)| <= B + t S_i` along the straight path,

    angle(F(z), F(w')) <= int_0^1 S_i/sqrt(R^2-(B+tS_i)^2) dt
                        = asin((B+S_i)/R) - asin(B/R),

and `F(w')` differs from the centre direction `ghat` only in the radial
component, bounded by `kappa |r_i - R|` with kappa = 2 (valid for B <= R/2).
Numerically for Head (B = 0.6, R = 1.5, s = 3 sigma = 0.12928):
**29.09 deg -> 5.512 deg**.  All conditions used in the derivation (origin
inside B, ray exits the shell, t>=0 and origin-outside-support ignored) are
checked; rays that violate any of them are reported as fallback and answered
exactly.  The index stores, per angular bin, every Gaussian within
`theta_i + bin_radius + 2e-4`; `bin_radius` is the maximum great-circle
distance from the bin centre to its four corners **and to the pole when the
bin touches it** (the previous index used a single corner).

Index statistics from the checkpoint (4,605 shell + 13 near Gaussians; shell
radius 1.5 +- 3e-8, sigma 0.04309 uniform, support 0.12928):

| index | k_bin | mean candidates | max | table |
|---|---:|---:|---:|---:|
| 64x32 | 34 | 28.05 | 34 | 0.6 MB |
| 128x64 | 22 | 18.31 | 22 | 0.7 MB |
| 256x128 | 18 | 14.15 | 18 | 2.4 MB |
| direction 128x64 (control) | 379 | ~219 | 379 | 12.4 MB |

The external reference (28.10 / 18.32 / 14.22) is reproduced; the small
differences come from the three missing shell positions.

#### 5.3.2 Independent validation

Ray classes A-J, **1,046,179 rays** in total (camera ROI 200k, object 400k,
stress 200k, random origins/directions 200k, origin-bound 200k, tangency
200k, bin-edge/pole 200k... see `validation.json`).  For every class the
*complete set of real support hits over all 4,618 Gaussians* was compared
with the candidate set, not only the top two:

| class | fallback | mean cand | missed hits | rays with a miss | top-1 / top-2 id | radiance rel L1 |
|---|---:|---:|---:|---:|---:|---:|
| camera ROI | 0 | 28.0 | **0** | 0 | 100 / 100 % | 0 |
| object surface | 0 | 26.4 | **0** | 0 | 100 / 100 % | 0 |
| stress (boundary/tangent/ties/far) | 16.7 % | 27.0 | 0 | 0 | 100 / 100 % | 0.085* |
| random origins/dirs | 48.7 % | 29.4 | 0 | 0 | 100 / 100 % | 0 |
| origin bound +-1e-3 | 50.2 % | 29.4 | 0 | 0 | 100 / 100 % | 0 |
| tangency shell | 0 | 29.4 | 0 | 0 | 100 / 100 % | 0 |
| bin edges and poles | 0 | 27.5 | 0 | 0 | 100 / 100 % | 0 |

\* the stress residual is the exact-ellipse-boundary knife-edge class
(§5.2), not a candidate miss; ids agree 100 %.

#### 5.3.3 Fused CUDA forward

`gs_env/csrc/shell_query_kernel.cu`: one thread per ray performs the boundary
test, the shell-exit intersection, the bin lookup, a streaming scan of the
bin's candidate list (register-resident running top two) and of the 13 near
Gaussians, then composes the two hits.  No (M,K,3), (M,K,3,3), (M,K,13) or
per-ray candidate tensor is built; the only per-ray writes are RGB, two ids,
two validity bytes, the keep byte and the fallback byte.  Guarded by dtype/
device/shape checks, `C10_CUDA_KERNEL_LAUNCH_CHECK`, early return for empty
input, int32 ids and int64 row addressing.  No fast_math.  (A Windows ABI
bug — passing the 14-double boundary struct by value — crashed the kernel;
it is passed as a device pointer now.)

Against V3 on the same rays: camera max 1.3e-11 / rel 1.6e-15, object max
1.0e-11 / rel 9.7e-16, ids 100 %.  Complete-query timing (including
selection, boundary, decode and fallback handling):

| rays | V3 fwd | shell fwd | speedup | V3 fwd+bwd | shell+V4 | shell+C4 |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 7.43 ms | 0.41 ms | 18x | 9.46 ms | 2.91 ms | **0.47 ms** |
| 32,768 | 24.6 ms | 0.54 ms | 45x | 26.5 ms | 3.19 ms | **0.80 ms** |
| 65,536 | 48.9 ms | 0.75 ms | 66x | 52.3 ms | 3.44 ms | **0.66 ms** |
| 200,000 | 151 ms | 1.20 ms | 125x | 162 ms | 4.65 ms | **1.30 ms** |
| 1,000,000 | 747 ms | 4.91 ms | **152x** | - | - | - |

At 1M rays the complete forward query is **4.9 ns/ray**; forward+backward with
C4 is 0.66 ms at 65k (79x over V3).  The direction-index
control (same kernel, original cone) is 2.0 ms at 65k (26x over V3): the
smaller exit cone contributes 2.6x of the 55x; the kernel fusion the rest.
Fallback rays (|o| > B) cost ~3 us/ray each (exact brute force) and do not
occur in the camera/object/training ray sets.

#### 5.3.4 Dr.Jit integration

`GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell` builds the index once per
environment (cached on the GaussianEnv, invalidated by the centres pointer),
runs the kernel per forward chunk and stores the hit cache **on the CustomOp
instance**; the backward consumes it and frees it.  `gs.sh.requires_grad`
still forces the generic path, and any index-build failure falls back to V3
or Q2 (logged, counted).  Fallback counts are accumulated and printed
(`[gsshell] calls=... rays=... fallback_rays=...`), so a silent fallback
cannot masquerade as a CUDA speedup.

#### 5.3.5 Sparse backward

The backward stays the PyTorch two-hit composition (V4); `backward_hits` now
casts the native float32 rays to float64 explicitly, composes, and returns
gradients in the input dtype, so `d.d` and every intermediate keep the
forward's semantics.  Chunk sweep of the PyTorch (V4) backward on **one full 8,652,800-ray
wavefront** (the real training batch):

| chunk | total | per ray |
|---:|---:|---:|
| 8,192 | 3.07 s | 0.355 us |
| 32,768 | 0.76 s | 0.088 us |
| 65,536 | 0.38 s | 0.044 us |
| 131,072 | 0.28 s | 0.033 us |
| 262,144 | **0.10 s** | **0.011 us** |

The 8,192 default is 30x off the best chunk purely from per-chunk Python and
autograd-graph overhead; the default is left unchanged (memory head-room) and
the effect is recorded.

**C4 (analytic CUDA backward).**  Because the backward was 78 % of the
post-acceleration query cost, the two-hit VJP was implemented in CUDA
(`shell_backward_kernel`): q = |v|^2 - (v.d)^2/(d.d), density = exp(-q/2s2),
dL/do = -A op rho p / s2 and dL/dd = t_p times the same vector, with A =
dL/dalpha built from m0 e0 - alive m1 a1 e1 and alive m1 (1-a0) e1.  The
discrete id/validity/boundary/alive decisions are constants; clamped alphas
have zero slope; the boundary rule keeps its occlusion gradient through
(1-a0).  Validation at 4,096 rays: vs V4 max 7.3e-9 (cos 1.0), vs autograd
max 7.3e-9, and **central finite differences** (eps = 1e-5, 128 rays) give
relative L1 5.0e-7 (origin) and 3.2e-7 (direction).  Cost 0.049 us/ray,
6.7x the reference: forward+backward at 65k rays is **0.66 ms** (V3 52.3 ms,
79x).

#### 5.3.6 Fair benchmark

Complete forward query (selection + boundary + packing + kernel + decode),
inputs pre-moved, 5 warm-ups / 10 repeats, median of CUDA events; the 1M point
uses 3 repeats.  Object-ray set; camera and stress sets match within 5 %.
Forward+backward is measured directly (never summed from two medians).

| rays | V3 fwd | shell fwd | speedup | per-ray | V3 fwd+bwd | shell+V4 | shell+C4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 7.43 ms | 0.41 ms | 18x | 50 ns | 9.46 ms | 2.91 ms | **0.47 ms** |
| 32,768 | 24.6 ms | 0.54 ms | 45x | 17 ns | 26.5 ms | 3.19 ms | **0.80 ms** |
| 65,536 | 48.9 ms | 0.75 ms | 66x | 11 ns | 52.3 ms | 3.44 ms | **0.66 ms** |
| 200,000 | 151 ms | 1.20 ms | 125x | 6.0 ns | 162 ms | 4.65 ms | **1.30 ms** |
| 1,000,000 | 747 ms | 4.91 ms | **152x** | **4.9 ns** | - | - | - |

Stage split at 65,536 rays (isolated, 10 repeats): complete 0.689 ms =
kernel 0.346 + decode 0.063 + glue 0.28.  In the op the forward runs in
65,536-ray chunks, so the process level costs more: 259.6 M rays in 8.01 s
(0.031 us/ray) against the isolated 0.011 us/ray.  Incremental peak memory 6.0 MB (V3 1,220 MB, **-99.5 %**), index
table 0.75 MB, index build 0.09 s (cold extension build 40 s, warm start
0.1 s).  Throughput 95 Mrays/s at 65k, 204 Mrays/s at 1M.

#### 5.3.7 Native render

Frozen GS object, 512^2, 64 spp, seeds 1 and 2, identical sampler/camera/
guiding/object.  Frames 0004, 0078, 0116, 0191 cover the four rotation groups
(0004 = lamp not visible, the others visible) plus the 0017 baseline of §5.2:

| frame | V3 | shell | NeRF light on the same object | speedup vs V3 | vs NeRF | fg PSNR (V3 = shell) |
|---|---:|---:|---:|---:|---:|---:|
| 0004 | 23.36 s | 0.574 s | 18.12 s | 40.7x | 31.6x | 21.0105 |
| 0017 | 13.22 s | 0.563 s | (18.08 s §5.2) | 23.5x | 32.1x | 32.8969 |
| 0078 | 17.21 s | 0.571 s | 18.29 s | 30.2x | 32.1x | 29.3232 |
| 0116 | 13.07 s | 0.562 s | 18.26 s | 23.2x | 32.5x | 27.7331 |
| 0191 | 13.08 s | 0.585 s | 18.41 s | 22.3x | 31.4x | 22.8879 |
| mean | 15.99 s | **0.570 s** | 18.27 s | **28.1x** | **32.1x** | identical |

Shell vs V3 images: max |dRGB| 1.9e-6 - 4.9e-4 (float32 output rounding),
p99.9 <= 9.5e-7, foreground PSNR identical to 1e-9 dB on four frames and to
4e-7 dB on 0191.  The 64 spp numbers are a speed/equivalence check, not a
quality claim.

#### 5.3.8 Real training step

Isolated copies of the step-2319 endpoint (`outputs/synthetic/head_step53_*`;
the formal endpoint is untouched and hash-identical), trainer step 2320
(mi_step 320, the last step of the LR stage), 8.65 M rays per forward query,
30 forward / 6 backward query calls:

| entry | render | backward | total | peak | fwd query | bwd query |
|---|---:|---:|---:|---:|---:|---:|
| A V3 + V4 | 163.51 s | 60.86 s | **229.21 s** | 2.63 GB | 195.99 s | 19.23 s |
| A' V3 + V4 (repeat) | 163.38 s | 60.82 s | **228.98 s** | 2.63 GB | 195.70 s | 19.49 s |
| B shell + C4 | 14.19 s | 4.01 s | **22.01 s** | **2.19 GB** | 8.01 s | 1.18 s |

**10.4x** end-to-end step, 11.5x render phase, 15.2x backward phase, 24.5x
forward query, 16.5x backward query, peak -17 %.  Fallback rays during the
step: **0** (the `[gsshell]` counters report calls, rays and fallbacks; the
index was built once, k_bin 22, mean 18.37 candidates).

Single-step parameter updates agree within the repeat-to-repeat noise band
(rel L1, max over the SDF / reflectance tensors):

| pair | SDF rel L1 | SDF max | reflectance rel L1 | reflectance max |
|---|---:|---:|---:|---:|
| A vs A' | 3.4e-9 | 6.2e-5 | 1.3e-11 | 2.7e-7 |
| A vs B | 4.9e-9 | 6.2e-5 | 1.3e-11 | 3.6e-7 |
| A' vs B | 1.0e-9 | 2.8e-5 | 1.0e-11 | 3.0e-7 |

B's update is closer to A' than A and A' are to each other, i.e. the shell
path reproduces the training step inside the entry's own sampling noise.  The
§5.2 note that the reflectance difference was larger than the fast/fast
fluctuation does not reappear here (the A/A' reflectance spread is 2.7e-7,
the A/B difference 3.6e-7 - same order).

**NeRF single-step comparison: not established.**  The NeRF endpoint
directory retains only `eval_config.yml` and the checkpoint; its training
config is gone, and rerunning a reconstructed config from a different code
path would not be the same protocol.  The NeRF render (18.27 s, same frozen
object) is the comparable native measurement; no NeRF training-step speedup
is claimed.

#### 5.3.9 Decision and targets

| goal | target | measured |
|---|---|---|
| complete forward query | >= 3x (basic) / >= 8x (advanced) | **152x** (1M), 66x (65k) |
| query peak memory | >= 60 % lower | **99.5 % lower** (6.0 vs 1220 MB) |
| native render | >= 1.5x / vs NeRF >= 2x | **28.1x** vs V3, **32.1x** vs NeRF |
| real training step | >= 1.5x / < 100 s / < 60 s | **10.4x**, **22.0 s** |
| forward + backward | >= 5x | **79x** (65k, 0.66 ms) |
| per-ray | <= 0.1 us (challenge) | **0.0049 us** |

All basic, advanced and challenge targets are met with margins of 1.5-2
orders of magnitude, and correctness is strict (zero missed hits over 1.05 M
rays, ids 100 %, radiance rel L1 <= 1e-9 vs V3, gradients to machine
precision, finite-difference agreement 5e-7, formal artefacts unchanged).

**Decision A.**  Accept the ShellExitIndex + fused CUDA forward + C4 backward
as the fixed-shell Gaussian query backend; stop index/BVH development this
round.  The path stays behind `GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell`
(optionally `GS_FAST_BACKWARD=cuda`); the default remains the original
operator.  Remaining bottlenecks are no longer the query: in the 22 s step,
8.0 s is the forward query, 1.2 s the backward query, and the rest (12.8 s)
is Mitsuba SDF/shading sampling plus optimizer work, so further query work
cannot move the step much.

**Next single experiment.**  Re-enter the quality line (§5.1) with the freed
budget: the radial redistribution of the near-lamp emission at the inner rim
(R2-R3) under the corrected entry, now cheap enough to screen candidates at
the formal 256-spp protocol, followed - if it qualifies - by one 2320-step
retrain whose wall time drops from ~12.5 h to ~1.6 h (extrapolated from the
10.4x step speedup; explicitly an estimate, not a measurement).

*Erratum (recorded in §5.4.6): the four-frame render means, the direction-index
statistics, the index build time and the one-step Delta-theta wording in this
section are corrected there; the raw JSON is unchanged.*

### 5.4 Energy-preserving near-field Gaussian emission redistribution

**Hypothesis (single, pre-registered).**  With geometry, absorption and the
total near-lamp radiance integral fixed, moving part of the emission from the
two short-axis ends to the currently dark centre Gaussian lowers the
training-side foreground error of both frozen objects.  beta = 0.5, D =
{4610, 4614}, centre = 4612, H = {4607, 4611, 4613}; only the DC emission of
the near rows changes.  No retraining, no sealed views, no change to the
formal endpoints.

#### 5.4.0 Candidate validation

* SHA256 of the light, both endpoint checkpoints and the eval config recorded
  before the round and re-checked afterwards (unchanged).
* The near rows were identified from geometry, not row numbers: projecting
  each centre onto the ellipse local basis gives centre 4612 at (0, 0), the
  short-axis ends at Y/b = -1 / +1 (4610, 4614), and exactly five rows with
  non-zero linear RGB (4607, 4610, 4611, 4613, 4614); all other rows are
  exactly zero (no floating-point residue column).
* Cache policy: `get_shell` keys on `centers.data_ptr()`, so an in-place SH
  edit could keep the old packed emission.  Every candidate is loaded into a
  fresh `GaussianEnv` with `_shell_cuda` / `_fast` cleared; the recovery test
  below runs exactly that path.  No live CustomOp was ever modified.
* **A -> C -> A recovery** on 60,000 continuous object rays (a fresh env per
  load, same rays): A and A (reloaded) are **bit-identical** (max 0, rel L1 0,
  hit ids 100 %); under C 7.7 % of the rays change, hits are unchanged, and
  the 1,152 rays whose first hit is the centre rise from 93.3 to 765.3
  (8.2x).  Against the independent brute force the shell path gives rel L1
  1.7e-15 under A and 1.7e-15 under C (a Deployed rebuilt from the C light),
  so the switch is exact and the cache is fresh.
* The §5.0 origin equal-area check on the real checkpoint reproduces the
  reference: K=2 41.84 % / 507.70 (ref 41.743 / 508.295), K=4 8.06 / 533.06
  (8.050 / 533.521), K=8 0.81 / 540.33 (0.806 / 540.764), K=13 0.81 / 540.39
  (0.806 / 540.825).
* **External pilot reproduced.**  `Head_5_4/head54_pilot.py --repo` was run
  and compared field-by-field with its shipped `pilot54.json`: **0
  differences** (5 seeds x 100,000 rays).  Its geometric results: baseline
  radial [0.5167, 0.3188, 0.1645]; the centre's response is **99.87 % R1**
  (origin probe) and 86.9 % R1 on the 64-sphere probe; the frozen-energy
  ratio is 1.000 (origin) and 0.9498 (sphere_64, i.e. an origin-normalised
  match does not preserve the integral on a different probe set).  The pilot
  uses the §4.69-era rows and luminance only and is a diagnostic, not a
  deployed parameter.

#### 5.4.1 Integral calibration

Calibration set: 32 frames, 8 per rotation group at the midpoints of the
sorted octiles of the 164 non-internal frames; 256 visible GS-object surface
origins per frame; stratified equal-area samples over R1/R2/R3 (r^2 uniform,
independent per origin and seed).  Two perturbation seeds; the per-frame
estimate doubles the per-band count until the two seeds agree to 0.5 %
(64 -> 512).  **13 of 32 frames converged at 512; the rest ended at
0.50-0.73 %** and are marked unconverged (`q_calib_gs.json`), which bounds the
integral uncertainty at ~0.5-0.7 %.

Per-row response q_j (luminance-solid-angle integral) and its radial split:

| row | q_j | R1 share | R2 | R3 |
|---|---:|---:|---:|---:|
| 4612 (centre) | 1.893e-4 | **0.966** | 0.033 | 0.001 |
| 4610 (end) | 1.053e-4 | 0.343 | 0.399 | 0.258 |
| 4614 (end) | 1.005e-4 | 0.331 | 0.405 | 0.264 |
| 4607 | 1.949e-4 | 0.620 | 0.266 | 0.114 |
| 4611 | 2.039e-4 | 0.641 | 0.251 | 0.108 |
| 4613 | 1.990e-4 | 0.634 | 0.256 | 0.110 |

Band totals R1/R2/R3 = 0.4971 / 0.3182 / 0.1847.  The centre is far more
core-selective than the short-axis ends (0.966 vs 0.33-0.34 in R1), so the
premise of the hypothesis holds.  E = sum_j q_j e_j under A is
[1.229156, 1.222016, 0.613030].

#### 5.4.2 The four lights

| light | operation | e(4607) | e(4610) | e(4611) | e(4612) | e(4613) | e(4614) |
|---|---|---:|---:|---:|---:|---:|---:|
| A | base | 165.2 | 2088.4 | 2231.8 | 0 | 1551.9 | 2129.9 |
| B | D x 0.5 | 165.2 | 1044.2 | 2231.8 | 0 | 1551.9 | 1064.9 |
| C | B + M/q_c on 4612 | 165.2 | 1044.2 | 2231.8 | **1145.8** | 1551.9 | 1064.9 |
| L | B + H x 1.273 | 210.2 | 1044.2 | 2840.4 | 0 | 1975.1 | 1064.9 |

M = beta * sum_{j in D} q_j e_j = [0.2169, 0.2159, 0.1085]; the centre
receives M/q_c = [1145.8, 1140.6, 573.2]; the H scale is
[1.2727, 1.2732, 1.2740].  The write-back (e -> sh_dc -> reload) changes e by
at most 5.9e-5 (relative ~3e-8).

Energy checks (relative deviation of the calibrated integral per channel):

| set | B | C | L |
|---|---:|---:|---:|
| calibration (32 frames, q_calib) | 1.76e-1 | **3.5e-9** | **1.4e-8** |
| GS object, 16 internal frames | 1.75e-1 | 2.46e-3 | 2.46e-3 |
| NeRF object, 16 internal frames | 1.75e-1 | 2.47e-3 | 2.63e-3 |

C and L preserve the near-lamp integral to 1e-8 on the fitting set and to
0.25 % on the independent frames (bar: 1 %); the residual is the q_c
uncertainty.  B removes 17.6 % of the integral by design.

#### 5.4.3 Formal 256-spp evaluation

2 frozen objects (GS endpoint, NeRF endpoint with the same GS lights) x 4
lights x 16 internal frames x start seeds 1 / 1001 = **256 scored images**;
512^2, 256 spp, spp_per_batch 64 (seed sequences 1-4 and 1001-1004), box
filter, one plain OptiX denoise, eval_use_mask, the official
`get_image_metrics_and_images` on a cloned batch, plus the foreground sRGB
MAE.  LPIPS is not available in this metric path and is reported as missing.
The un-denoised linear RGB and the denoised images are kept locally.

| host | light | PSNR | fg PSNR | fg MAE | SSIM |
|---|---|---:|---:|---:|---:|
| GS object | A | 30.8115 | 30.4828 | 0.02073 | 0.98300 |
| | B | 30.8498 | 30.5220 | 0.02085 | 0.98347 |
| | C | 30.8431 | 30.5155 | 0.02059 | 0.98255 |
| | L | 30.7737 | 30.4468 | 0.02087 | 0.98280 |
| NeRF object | A | 29.4595 | 29.0604 | 0.02997 | 0.98361 |
| | B | **29.9287** | 29.5078 | 0.02751 | 0.98413 |
| | C | 29.5066 | 29.1069 | 0.02968 | 0.98300 |
| | L | 29.4197 | 29.0229 | 0.03007 | 0.98325 |

Paired per-frame deltas (seed-averaged; descriptive 95 % interval from 10,000
resamples of frames within rotation groups):

| pair | GS object | seeds 1 / 1001 | NeRF object | seeds 1 / 1001 |
|---|---:|---:|---:|---:|
| C - A | +0.0317 [+0.008, +0.057] (10 up / 6 down) | +0.026 / +0.037 | +0.0471 [+0.024, +0.073] (11 / 5) | +0.055 / +0.039 |
| B - A | +0.0401 [-0.370, +0.447] (8 / 8) | +0.031 / +0.045 | **+0.4698** [+0.162, +0.778] (13 / 3) | +0.474 / +0.465 |
| L - A | -0.0381 [-0.060, -0.018] (1 / 15) | -0.038 / -0.038 | -0.0399 (3 / 13) | -0.040 / -0.040 |
| C - B | -0.0084 [-0.417, +0.415] (10 / 6) | | **-0.4227** [-0.737, -0.114] (3 / 13) | |
| C - L | +0.0697 [+0.034, +0.110] (14 / 2) | +0.069 / +0.070 | +0.0871 [+0.057, +0.118] (16 / 0) | +0.087 / +0.087 |

Worst C-A frames: GS 0091 -0.043, 0116 -0.041, 0054 -0.022 dB; NeRF 0078
-0.015, 0128 -0.014 dB.  Best: GS 0104 +0.126, 0191 +0.111, 0004 +0.109;
NeRF 0104 +0.144, 0004 +0.118, 0191 +0.115.

Lamp-visible / hidden split (C-A, seed mean): GS -0.007 / +0.070 dB;
NeRF +0.016 / +0.078 dB.  B-A: GS +0.011 / +0.066; NeRF +0.450 / +0.488.

Rotation groups (foreground PSNR): GS A 30.72/30.19/32.14/30.20 for
0/90/180/270 deg, B 31.23/30.26/30.93/30.98, C 30.76/30.19/32.16/30.27; NeRF
A 27.11/30.02/33.76/26.95, B 28.04/30.52/33.15/28.01, C 27.18/30.06/33.79/27.00.
B is the only light that improves some groups by half a decibel, and it also
destroys others (GS 180: -1.21 dB).

Lamp-region linear luminance MSE (identical on both hosts; un-denoised
images; core = observed background luminance > 20, rings = 5 / 15 px
dilations):

| light | core | ring 15 | ring 5 |
|---|---:|---:|---:|
| A | 582,672 | 11,190 | 52,823 |
| B | 534,102 (-8.3 %) | 8,506 (-24.0 %) | 40,703 (-23.0 %) |
| C | **491,907 (-15.6 %)** | **10,651 (-4.8 %)** | **49,377 (-6.5 %)** |
| L | 618,809 (+6.2 %) | 13,157 (+17.6 %) | 63,131 (+19.5 %) |

C improves the lamp's own appearance (core -15.6 %) while L degrades it and
fails the <= 2 % core/ring rule (core +6.2 %).

#### 5.4.4 Decision (locked rules)

1. **C - A >= +0.20 dB on each object and each seed: FAILS.**  +0.032 dB (GS)
   and +0.047 dB (NeRF), both seeds positive but an order of magnitude below
   the bar; MAE moves in the right direction (-1.4e-4 / -2.9e-4).
2. Energy and lamp-region checks: **PASS** (0.25 % integral deviation, core
   -15.6 %, ring -4.8 %).
3. Attribution to the centre emission: **FAILS.**  C beats L on both objects
   (+0.070 / +0.087 dB) but does not beat the dimming control B: it ties on
   the GS object (-0.008 dB) and loses by 0.42 dB on the NeRF object, where B
   alone is +0.47 dB.  The surviving explanation is dimming, not
   redistribution.

**Result: the centre-relighting transfer is rejected.**  It changes the
radial distribution exactly as designed, preserves the integral, improves the
lamp's own core appearance, and still does not improve the foreground beyond
the dimming control; on the NeRF object it undoes most of B's gain.  Per the
pre-registered rule, this specific transfer scheme ends here; no retraining
is started, beta is not re-searched and the 64-spp path is not reopened.  The
result does not extend to "all 13 rows are representationally useless": H-row
redistribution (L) is also negative, and the only positive control is
dimming, which itself is unbalanced across rotation groups.

The camera-side / object-side separation of §5.1-§5.3 persists: the largest
background improvement (C, core -15.6 %) coexists with the smallest
foreground effect.

#### 5.4.5 Cost

256 formal images at 256 spp + denoise took 1.81-1.87 s per image
(58 s per light-host, 465 s of rendering) on the §5.3 shell backend; the same
protocol on the V3 operator would cost ~52 s per image (extrapolated from the
64-spp 13 s), so this evaluation was only affordable after §5.3.  Peak memory
unchanged from §5.3 (2.2 GB step / 6 MB query).

#### 5.4.6 §5.3 archive errata (independent of the main experiment)

* `render_summary.json` mixed 0017 into the means.  Recomputed on the common
  four frames with both seeds: **shell 0.57281 s, V3 16.67944 s, NeRF light
  18.26957 s; ratios 29.12x / 31.89x**.  0017 separately: V3 13.2176 s,
  shell 0.5564 s (23.8x).
* Index statistics: exit index 128x64 k_bin 22, mean **18.3699**, max 22;
  the direction index control is k_bin 337, mean **325.0933**, max 337 (the
  §5.3 text's "~219 / 379" was a stale build and is corrected).  The 1M 152x
  is the complete forward query versus V3; the exit-over-direction ratio at
  1M is 4.78x.
* Index build: **4.42 s** (`shell_index.json`) and **4.61 s**
  (`cuda_shell.json`) — the §5.3 text's "0.09 s" was wrong.  Distinguish the
  index table (0.72 MB), the retained dense keep tensor, the query
  incremental peak (6.0 MB) and the process peak.
* The NeRF query timing (1.154 us/ray) is at 200,000 rays.  Forward and
  forward+backward medians are separately measured and must not be
  subtracted to obtain a "pure backward" number.
* `validation.json` totals **1,600,000 inputs**, but the camera and object
  classes repeat the unique ray sets (28,179 camera rays; object rays
  subsampled from 2,428,322) to reach the requested counts; the exact-ellipse
  stress class is reported separately and is not bit-identical.
* One-step comparison as Delta-theta = theta(2320) - theta(2319), float64:
  V3 vs V3-repeat SDF rel L1 2.4e-5 (cosine 0.9999997), shell vs V3 3.5e-5
  (cosine 0.9999993), shell vs V3-repeat 3.2e-5.  The shell update is
  therefore of the same order as the repeat-to-repeat band (1.5x its L1), not
  strictly inside it; the §5.3 "within the band" wording is softened.  The
  22.01 s figure is one continuation step at mi_step 320.

### 5.5 Near-lamp total versus spatial distribution

**Question.** With geometry, absorption and sampling fixed, do 13 independent
non-negative RGB constants beat a uniform near-lamp gain in transferable
foreground quality? Experiment 1 is the causal control for §5.4's B;
experiment 2 is the native validation of the 13-row DC representation.
Baseline `bc83f52`; no retraining, no beta search, no sealed views, NeRF light
excluded from every fit and selection. All decisions use same-object,
same-frame paired official scores (512^2, 256 spp, seeds 1 and 1001, one OptiX
denoise, `get_image_metrics_and_images`).

#### 5.5.0 External audit reproduced

`Head_5_5/head55_audit.py --repo` reproduces the shipped `audit55.json`
field-for-field (**0 differences**) on the §5.4 archive: paired GS B-A
+0.038274, C-A +0.031585, L-A -0.037847, C-B -0.006689, C-L +0.069432 dB;
NeRF B-A +0.469172, C-A +0.047110, L-A -0.039853, C-B -0.422062, C-L
+0.086963; radial shares A 52.96 / 30.67 / 16.37 %, B 57.18 / 28.61 /
14.21 %, C 64.15 / 24.10 / 11.75 %, L 58.34 / 28.05 / 13.62 %; Pearson
r(B, §4.69 seed 1) = 0.9886. `head55_fit.py` self-test passes (13-row
recovery and shape separation; no native renders). With the §5.5 calibration
rerun the audit still reproduces every paired number above and reports
g = [0.823574, 0.823343, 0.823040] (the earlier g was 2.5e-5 lower; see
§5.5.7). `head55_audit.py --eval55` re-derives the §5.5 paired table from the
native files and agrees with `analysis55.json` exactly (B-A GS +0.038274,
G-A -1.818005 dB, etc.).

#### 5.5.1 §5.4 checks

1. **Same-light Q1.** Each candidate rebuilt from its own file and compared
   with its own brute force on 8,192 continuous object rays (fresh env and
   caches per light): A/B/C/L/G/U all give **relative L1 0.0** (max 2.1e-11),
   first/second ids 100 %, fallback 0. The archived C-vs-Q1 = 0.3247 was a
   wrong comparator (C against the *A-light* brute force), not a CUDA error.
2. **Surface and integral layout.** `si.p = ray.o + t ray.d` to 6.0e-8; the
   GL transform round trip to 6.0e-8; the vectorized q equals an explicit
   per-ray, per-component recomputation **exactly** (rel 0.0).
3. **Radial shares.** Recomputed with the audit's Y-weighted definition
   (values above); the §5.4 table used the unweighted sum q_bj and is
   superseded.
4. **Scoring.** LPIPS is present in the §5.4 eval JSONs (the earlier report
   wrongly declared it missing): GS A 0.03311, B 0.03250, C **0.03357**,
   L 0.03340; NeRF A 0.02720, B 0.02662, C **0.02768**, L 0.02750 - C is
   worse than A on both hosts. Paired point estimates replace the bootstrap
   means used in the §5.4 report (e.g. B-A GS +0.03827 not +0.0401).
5. **Core/ring.** The §5.4 core/ring table cannot be reproduced from the
   archived code and raws (the archived mask tests linear luminance against
   > 20, which is always false for this EXR, and no scale convention
   reproduces the printed values); it is withdrawn in §5.5.7. §5.5 uses a
   re-specified metric: observed background mask from **sRGB** luminance
   > 20 (255 scale), rings = 5/15 px dilations of that mask, error = mean
   squared **linear** luminance over the mask, both seeds, 16 frames.

#### 5.5.2 Experiment 1: near-lamp total versus distribution

g = E_B/E_A per channel from the converged calibration q = [0.823574,
0.823343, 0.823040]. G = g*A keeps A's spatial shape with B's total; U = B/g
keeps B's shape with A's total. After rebuilding both from the converged q,
E_G = E_B and E_U = E_A per channel to 0 and 4.4e-16; on the independent
16-frame check sets the G-vs-B and U-vs-A drift is 0.19 % (GS q) and 0.20 %
(NeRF q), the sampling noise of the check set (the earlier 3.0e-5 integral
mismatch came from G/U built with the pre-rerun q and is gone).

Formal paired results (dB, mean over 16 frames and two seeds; four-group
stratified 95 % intervals):

| comparison | GS object | NeRF object |
|---|---:|---:|
| B-A (dim + shape) | +0.038 [-0.381, +0.432] | +0.469 [+0.158, +0.772] |
| G-A (dim only) | **-1.818** [-2.793, -0.867] | **+0.613** [-0.025, +1.272] |
| U-A (shape only, A total) | **-0.996** [-1.384, -0.624] | **-3.040** [-3.921, -2.203] |
| B-G (shape at B total) | +1.856 [+1.130, +2.620] | -0.143 [-0.533, +0.244] |
| B-U (total at B shape) | +1.035 [+0.479, +1.652] | +3.509 [+2.607, +4.442] |

Level/spatial decomposition with the locked arithmetic
(half of each pair, which sums to B-A):

| term | GS | NeRF |
|---|---:|---:|
| mean level 0.5[(G-A)+(B-U)] | -0.392 | +2.061 |
| mean spatial 0.5[(U-A)+(B-G)] | +0.430 | -1.592 |
| sum = B-A | +0.038 | +0.469 |
| interaction (B-G)-(U-A) | +2.853 | +2.897 |
| mean abs B-G / U-A | 1.886 / 1.478 | 0.749 / 3.040 |
| RMS ratio |B-G| / |B-A| | 2.19 | 0.96 |
| corr(B-A, G-A) | 0.765 | 0.959 |
| 180 deg group B-A / G-A / U-A / B-G | -1.213 / -3.614 / +0.564 / +2.401 | -0.608 / -1.345 / -3.660 / +0.737 |

The two hosts disagree in mechanism. On the GS object, dimming A uniformly to
B's total loses 1.82 dB, so B's total alone is harmful; B-A is a near
cancellation of level (-0.39) and spatial (+0.43) with a large interaction
(+2.85): only the specific end-row dimming at the reduced total works. On the
NeRF object the uniform dim is +0.61 dB and already larger than B's +0.47, so
there the total-level term explains B. In both hosts B's shape at A's total
(U) is clearly harmful (-1.00, -3.04 dB), i.e. the redistribution has **no
independent benefit at equal integral**; it helps only together with the
end-row energy reduction (B-U +1.03 / +3.51 dB).

#### 5.5.3 Experiment 2: the 13-row native response

*Calibration converged.* Raising the two-seed cap to 2,048 points per band
converges **all 32 frames** (1 at 256, 12 at 512, 16 at 1,024, 3 at 2,048 per
band; worst seed difference 0.48 %). Per-frame q (`q_frames`, 32 x 13) is
saved and used for every fold. The chunked index build (needed after an OOM
in the 16 GB card) reproduces the §5.3 index exactly (k_bin 22, mean
18.369873, sampled bins identical).

**Response set.** S (all 13 rows dark), 13 probes I_j (only row j at the
per-channel maximum m = [2231.79, 2226.35, 1112.39]), A and the mixed
validation light V (all 13 rows emitting, u = default_rng(5501) in
[0.05, 0.45]) were rendered at 256 spp on the 32 calibration frames with
seeds 2001 and 3001, raw linear, foreground-masked (119,472 px per frame):
16 lights x 32 frames x 2 seeds = 1,024 renders at 1.6-1.8 s each.

**Linear model.** I(e) = S + sum_j (I_j - S) e_j / scale_j predicts the
actual A and V renders with median relative L1 1.2e-7 (A) and 1.0e-7 (V);
31/32 frames are <= 1.65e-6. The single apparent outlier (frame 0096,
relative L1 5.4) has a near component of only 1.05e-9 and an absolute error
of 5.6e-9 - a near-zero denominator, reported as such, not a model failure.

**Spectra.** Singular values of the response matrix (sqrt of the eigenvalues
of H = X X^T / norm) give **13 directions above 1 % of the largest in every
channel, on both seeds** (smallest 6.2 %). The 13 rows are all identifiable
on this proxy. The eight previously-dark rows have response norms 4.9-22.4
(vs 5.4-10.1 for the five emissive rows): zero emission there did not mean
zero response.

**Fit.** One fit on the 32 frames with seed 2001, lambda = 1e-3 tr(H)/13, no
search. Proxy loss (A = 1): T 0.864, F 0.701, P 0.896; the unregularised,
sign-free optimistic bound is 0.337 / 0.218 / 0.112 per channel. Integrals
relative to A: T [0.726, 0.695, 0.702], F [0.867, 0.833, 0.844], P matches F
to 1.7e-8. F reassigns strongly: it lights the eight dark rows (4605 47,
4606 59, 4609 45, **4612 2710**, 4616 1146) and dims the previously emissive
ones (4611 628, 4614 73, 4607 252). The check-seed re-solve gives rel_F 0.036
and rel_T 0.011.

**Four-fold leave-one-group-out** (fit on 24 frames, hold-out cost on the
eight held frames; seed 2001 / 3001):

| held group | T | F | P | A |
|---|---:|---:|---:|---:|
| 0 deg | 0.782 / 0.785 | 0.718 / 0.724 | 0.904 / 0.905 | 1 |
| 90 deg | 0.759 / 0.765 | 0.691 / 0.717 | 0.892 / 0.894 | 1 |
| 180 deg | 1.285 / 1.288 | 1.023 / 1.023 | 1.128 / 1.132 | 1 |
| 270 deg | 0.833 / 0.844 | 0.603 / 0.613 | 0.866 / 0.872 | 1 |

F < P < T < A in 4/4 groups on both seeds (the locked 3/4 condition holds).
Every candidate degrades the 180-degree group in the proxy; F least (+2.3 %),
T worst (+28.5 %).

#### 5.5.4 Formal native evaluation (448 images)

Absolute means (16 frames x 2 seeds):

| light | host | PSNR | fg-sRGB PSNR | fg MAE | MAPE | SSIM | LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|
| A | GS | 30.8115 | 30.4828 | 0.02073 | 0.35847 | 0.98300 | 0.03311 |
| G | GS | 28.9935 | 28.8169 | 0.02892 | 0.31694 | 0.98172 | 0.03296 |
| U | GS | 29.8151 | 29.5265 | 0.02568 | 0.44829 | 0.98226 | 0.03374 |
| B | GS | 30.8498 | 30.5220 | 0.02085 | 0.35498 | 0.98347 | 0.03250 |
| T | GS | 30.4708 | 30.1499 | 0.02263 | 0.30868 | 0.98387 | 0.03186 |
| F | GS | **31.0783** | **30.7533** | **0.02005** | 0.45232 | 0.98236 | 0.03291 |
| P | GS | 30.9000 | 30.5711 | 0.02058 | 0.33149 | 0.98351 | 0.03236 |
| A | NeRF | 29.4595 | 29.0604 | 0.02997 | 0.37333 | 0.98361 | 0.02720 |
| G | NeRF | 30.0721 | 29.6797 | 0.02672 | 0.30998 | 0.98463 | 0.02633 |
| U | NeRF | 26.4194 | 26.2207 | 0.04325 | 0.48429 | 0.98080 | 0.02868 |
| B | NeRF | 29.9287 | 29.5078 | 0.02751 | 0.36612 | 0.98413 | 0.02662 |
| T | NeRF | 30.0568 | 29.6216 | 0.02682 | 0.31617 | 0.98479 | 0.02599 |
| F | NeRF | **30.1573** | **29.7323** | **0.02665** | 0.46310 | 0.98308 | 0.02728 |
| P | NeRF | 29.9032 | 29.4838 | 0.02772 | 0.34311 | 0.98430 | 0.02644 |

Paired deltas (dB; seeds 1 / 1001; wins of 16 frames; group means):

| comparison | GS | NeRF |
|---|---:|---:|
| T-A | -0.341 (4/12; +0.069/-0.157/-1.946/+0.671) | +0.597 (12/4; +1.343/+0.722/-1.261/+1.585) |
| F-A | +0.267 (10/6; +0.714/+0.310/-0.898/+0.940) | +0.698 (13/3; +1.139/+0.778/-0.215/+1.090) |
| P-A | +0.089 (8/8; +0.486/+0.115/-0.981/+0.734) | +0.444 (13/3; +0.797/+0.465/-0.399/+0.912) |
| F-T | +0.608 (12/4) | +0.101 (8/8) |
| F-P | +0.178 (13/3) | +0.254 (15/1) |

Per-frame F-A on the problem views: GS 0104 **-2.228**, 0116 -1.140, 0128
+0.014, 0028 +1.714, 0166 +1.639, 0178 +1.500; NeRF 0104 -0.094, 0116
**-0.924**, 0128 +0.222, 0028 +1.798, 0166 +1.459, 0178 +1.626. F is the
mildest of T/F/P on 0104 (T -5.016, P -2.570 GS) but does not fix 0116.

Core/ring (linear luminance error over the observed sRGB background mask;
identical on both hosts because the lamp is the same emitter; A: core 282.00,
ring15 30.39, ring5 40.38):

| light | core % | ring15 % | ring5 % |
|---|---:|---:|---:|
| G | -8.9 | -32.2 | -32.2 |
| U | +2.5 | +47.5 | +47.5 |
| B | -6.6 | 0.0 | 0.0 |
| T | -11.9 | -50.6 | -50.6 |
| F | -5.2 | **+472.3** | **+373.4** |
| P | -8.3 | -29.2 | -29.2 |

F's ring regression is concentrated in frame 0128 (ratio 12.7, F deposits
4.73 linear luminance in the ring against A's 0.91 and an observed 0.005);
excluding 0128, F is -0.05 % core / -38.0 % ring15.

#### 5.5.5 Decision under the locked rules

Rule 1 (support spatial emission) requires all of: F-A >= +0.20 on both hosts
with both seeds positive; F-T and F-P >= +0.10; foreground MAE down; mean
LPIPS not up; every group >= -0.10 dB; core and main ring within +2 %; P/F
matching; and F < P, T proxy cost in >= 3/4 groups.

* Passes: F-A +0.267 / +0.698 (both seeds positive); F-T +0.608 / +0.101;
  F-P +0.178 / +0.254; foreground MAE -0.00067 / -0.00332; proxy F < P < T in
  4/4 groups on both seeds; P/F integral 1.7e-8 (<= 1e-5 bar); both G/U
  integrals now exact.
* Fails: **(i)** GS 180-degree group -0.898 dB (< -0.10); **(ii)** NeRF mean
  LPIPS 0.02728 vs A 0.02720 (+7.98e-5, increased); **(iii)** ring15 +472.3 %
  and ring5 +373.4 % (> 2 %), though the ring failure is one frame (0128) and
  excluding it the ring improves 38 %.

Because conditions (i)-(iii) are not met on the locked definitions, rule 1 is
**not** satisfied: no A/F paired retraining. Rule 2 does not apply either
(T is -0.341 dB on GS, and F has a stable extra advantage over T: +0.608 dB
GS, +0.101 dB NeRF). Rule 3 applies: training improves, the 180-degree group
fails and the hosts disagree in mechanism. The conflicting views are 0104
and 0116 on both hosts, the GS mechanism change at 0166/0178 (positive), and
the NeRF total-level dominance; the ring conflict is 0128. Per rule 3 the
next step is to recheck §4.64's "replace inside the ellipse with the NeRF
light" at the 256-spp official protocol, especially on the 180-degree group,
before any decomposition into lamp position, outgoing direction or host
material; the evidence does not support attributing the failure to missing
directionality.

#### 5.5.6 Cost

448 formal images took 815 s of rendering (1.79-1.86 s each, 58 s per
light-host) plus one denoise and metric pass per image; the 1,024 response
renders took ~29 min; calibration (now with the 2,048 cap), fitting, audit and
figures are CPU-minute scale. Peak memory is unchanged from §5.3 (6 MB query,
2.2 GB step); the 16 GB card held both hosts without OOM. No retraining was
run.

#### 5.5.7 §5.4 errata (independent)

* **Q1 stand.** The archived 0.324743 was C compared against the A-light
  brute force. With the same light on both sides the relative L1 is 0.0 for
  every light (max 2.1e-11); the §5.4 CUDA results stand.
* **LPIPS.** It was reported missing; it is present, and C is worse than A on
  both hosts (GS +0.000455, NeRF +0.000485). The §5.4 "C improves" claim
  holds only on foreground PSNR and MAPE.
* **Point estimates.** The report's bootstrap means are replaced by paired
  means (GS B-A +0.03827, not +0.0401). The intervals in §5.5 are
  descriptive four-group resampling intervals, not seed or host samples.
* **Radial shares.** The §5.4 table used unweighted q_bj sums; the Y-weighted
  values in §5.5.0 are the correct shares. The light definitions are
  unchanged.
* **Core/ring withdrawn.** The §5.4 table (A core 582,672 etc.) cannot be
  reproduced: the archived code tests `linear_luminance > 20`, which is
  identically false for this EXR (max luminance 1.03), so the archived run
  could not have produced non-empty masks, and no sRGB/linear scale
  convention reproduces the printed numbers from the archived raws. The
  table, the rule-2 "core -15.6 %, ring -4.8 %" PASS, and the closing claim
  that C has the largest background improvement are withdrawn as
  unsupported. The §5.4 decision itself is unaffected: C was rejected on
  rule 1 (C-A +0.032 / +0.047 dB, far below the +0.20 bar) and on rule 3
  (C loses to B by 0.42 dB on NeRF), neither of which used core/ring. §5.5
  uses the re-specified metric of §5.5.1 item 5.
* **Energy bookkeeping.** The calibration rerun (2,048 cap) moved q by
  ~0.07 %. Derived energies in `head_radial_54/lights.json` (E, E_dev,
  q_local, E_A) were recomputed with the converged q; the light definitions
  (beta, D, H, M, q_centre, H_scale) are unchanged. Re-evaluated: C deviates
  1.5e-5 and L 3.9e-5 from E_A (A and B exact by construction), so the
  original 1e-5 "energy preserved" flag is recorded as **false** on the
  converged q (still <= 0.004 %, far below any scoring effect).
* **G/U integral.** G and U were rebuilt from the converged q (their integral
  mismatch was 3.0e-5 with the pre-rerun q); all four G/U formal renders were
  redone. Score change was <= 6e-4 dB, as expected.

---


### 5.6 Corrected near-lamp control, restored integral and the ellipse replacement

**Question.** With the near-only construction fixed, does a uniform near-lamp
gain explain B? Does moving F's distribution onto A's integral (H) relieve the
180-degree failure? How much error remains when the ellipse interior is
replaced by the NeRF light (M)? Baseline `86014d2`; no training, no ratio
search, no per-view tuning, no sealed views; the NeRF light is a diagnostic
only.

#### 5.6.0 External audit reproduced

`Head_5_6/test_head56.py` passes (4 tests). `Head_5_6/head56.py --repo` gives
**0 differences** against the shipped `audit56.json`: archived G and U each
changed **4,596 rows, 4,591 of them shell** (near-only 5), the §5.4/§5.5 lamp
core/ring values, the §5.5 paired F-A/P-A/F-P tables and the §4.64 64-spp
historical diagnostics all reproduce. The audit also confirms
`old_GU_valid_as_near_only = false`.

#### 5.6.1 The G/U construction error, fixed at the source

`experiments/head_55_lib.py` scaled the whole 4,618-row table (`e0*g`,
`b/g`); the far field was dimmed by 0.8236 (G) or brightened by 1.214 (U).
The fix scales only rows 4605:4618, and both calls assert that the shell
emission is byte-identical. `experiments/test_head56_lights.py` covers the
near-only arithmetic and the shell guard; the build script additionally
rejects the archived whole-table G (**shell SH changed**, 13,766 shell bytes)
and a synthetic one-coefficient shell edit.

New lights (`results/head_attribution_56/lights/`, SH bytes of all fixed
tensors equal to A, non-DC SH equal, shell changes 0):

| light | construction | changed near rows | calib integral rel | group rel max | reload max abs |
|---|---|---|---:|---:|---:|
| Gn | g*A, g=[0.823574, 0.823343, 0.823040] | 4607,4610,4611,4613,4614 | 1.9e-8 | 2.0 % | 5.3e-5 |
| Un | B/g | 4607,4610,4611,4613,4614 | 2.7e-8 | 2.0 % | 7.7e-5 |
| H | F/h, 1/h=[1.152941,1.200496,1.184813] | 10 rows (5 formerly dark) | 2.7e-8 | **3.8 %** | 1.2e-4 |

Calibration integrals match B/A/A to <= 2.7e-8 (bar 1e-5). On the independent
check sets the overall drift is 0.15-0.20 % (bar 1 %); per group Gn/Un stay
<= 2.0 %, H reaches **3.83 %** at 270 degrees, above the 3 % per-group bar,
so H is reported as a drifted pairing. `Pcalc` reproduces the archived P to
1e-6. Empty-frame checks: no shell rows change in any new light.

Image-level linearity on 0104, 0116, 0128 and 0166 (native render of S with
the near emissions zeroed, same seed, un-denoised, un-clipped; identity
I_L ~ I_S + r*(I_ref - I_S) with r = g for Gn, 1/g for Un, 1/h for H, h for
P; relative L1 over all / foreground / near-lamp component verbatim in
`linear56_32.json`): with **float32** raw storage every nonzero component is
at **4.8-5.3e-8**, below the 1e-5 bar; the foreground relative L1 is
4.4-5.3e-8 and the full image 5.3e-9 to 4.0e-8. The earlier float16 batch
gave a uniform 2.2-2.6e-4 on the same frames and lights, i.e. exactly the
float16 spacing (2^-11 = 4.9e-4); the residual was storage precision, not a
sampler, cache, RGB-coupling or vMF error. The float32 check was run on the
GS host (the deployment host); on the NeRF host the float16 batch is also at
the same storage floor (2.2-2.5e-4), and the identity is host-independent
because the renderer code path is shared.

#### 5.6.2 Core/ring masks: L20 reproduces, S20 measures another region

The two conventions:

* **L20** core = non-foreground pixels with linear luminance Y > 20. The EXR
  is HDR: Y reaches 1,996 on frame 0016 and 1,696 on 0128, while dark frames
  stay below 1. Non-empty exactly on the **eight lamp-visible frames** 0016
  (149 px), 0041 (97), 0054 (131), 0078 (113), 0091 (311), 0116 (465),
  0128 (51), 0178 (156); empty (NA) on the other eight.
* **S20** (§5.5 convention) core = sRGB*255 luminance > 20: ~166k-220k px on
  every frame, i.e. the bright background, not the lamp.

With L20, seed-averaged, un-clipped linear squared error, the §5.4 archived
table reproduces exactly: A 583,219.5 / 11,233.9 / 53,046.7 against the
errata values 583,219.46 / 11,233.95 / 53,046.72; B -8.4 % / -23.6 %,
C -15.6 % / -4.5 %, L +6.2 % / +18.3 %. **The §5.5 erratum that withdrew
this table was wrong** (it tested frame 0004, which has no lamp) and is
retracted in §5.6.7. The "average the two seeds then compute the MSE" versus
"MSE per seed then average" difference is <= 0.11 % for every light and mask.

#### 5.6.3 Experiment 1 (corrected): near-lamp total versus distribution

Gn and Un are the corrected near-only lights. Formal paired PSNR
(16 frames x 2 seeds):

| comparison | GS | NeRF |
|---|---:|---:|
| Gn-A (dim only) | **+0.047** [-0.365,+0.448] | **+0.486** [+0.181,+0.785] |
| Un-A (shape only, A total) | **-0.030** [-0.046,-0.014] | **-0.031** [-0.047,-0.016] |
| B-A | +0.038 [-0.374,+0.441] | +0.469 [+0.163,+0.772] |
| B-Gn | **-0.008** [-0.023,+0.006] | **-0.016** [-0.033,-0.002] |
| B-Un | +0.068 | +0.500 |

Corrected decomposition (level = 0.5[(Gn-A)+(B-Un)], spatial =
0.5[(Un-A)+(B-Gn)], interaction = (B-Gn)-(Un-A)):

| term | GS | NeRF |
|---|---:|---:|
| level | **+0.057** | **+0.493** |
| spatial | -0.019 | -0.024 |
| interaction | +0.021 | +0.015 |
| sum | +0.038 | +0.469 |

Locked rule 1 passes on both hosts: mean|B-Gn| = 0.0242 / 0.0231 dB (bar
0.05), mean|Un-A| = 0.0306 / 0.0344 dB (bar 0.05), RMS(B-Gn)/RMS(B-A) =
0.029 / 0.038 (bar 0.25), and the 180-degree loss has the same sign and size
(B-A -1.213/-0.608, Gn-A -1.189/-0.574). **The uniform near-lamp dimming
reproduces B; the spatial redistribution contributes nothing at equal
integral.** The §5.5 statement to the contrary was entirely the far-field
scaling error.

#### 5.6.4 H: F's distribution on A's integral

H = F/h (near rows only, 1/h = [1.152941, 1.200496, 1.184813]; 10 rows,
5 of them formerly dark). Calibration to A is 2.7e-8, but the independent
per-group drift reaches 3.83 % (270 deg), above the 3 % bar: H is a drifted
pairing.

| comparison | GS | NeRF |
|---|---:|---:|
| H-A | +0.157 [+0.066,+0.249] | +0.241 [+0.175,+0.312] |
| H group means | +0.208/+0.159/+0.108/+0.153 | +0.326/+0.320/+0.188/+0.127 |
| H-F 180 deg (seeds) | +1.005 (+1.012/+0.999) | +0.403 (+0.404/+0.402) |
| F-A 180 deg | -0.898 | -0.215 |

Restoring F's integral removes the 180-degree failure on both hosts and makes
every group positive. The locked "relief" test passes (H-F positive in the
180 group on both hosts and both seeds; H-A 180 >= -0.10). The candidate test
does **not**: H-A is +0.157 on GS (below +0.20), mean LPIPS rises on both
hosts (0.03401 vs 0.03311; 0.02832 vs 0.02720), and the L20 lamp ring is
+67.4 % (core -14.2 %, ring5 +28.5 %). H is therefore a mechanism result, not
a deployable light.

#### 5.6.5 M: the ellipse interior replaced by the NeRF light

M is a separate read-only NeRF model instance; on identical rays its radiance
matches the native NeRF host bit-for-bit (max diff 0.0). The mixed-path base
(all-GS) reproduces the standalone A render exactly (max diff 0.0), so M/A/F/H
share the same sampler. N (all NeRF) and R (ellipse A, rest NeRF) give
I_A + I_N ~ I_M + I_R with relative L1 1.6e-5 (max 1.5e-3) at 256 spp on 0104.
M changes 9.2 % of pixels; F/H differ from A only inside the same support
(0.1 % rim pixels outside).

| comparison | GS | NeRF |
|---|---:|---:|
| M-A | **+2.056** [+0.975,+3.158] | **+3.494** [+2.149,+4.809] |
| M-F | **+1.789** [+0.870,+2.723] | **+2.796** [+1.610,+3.993] |
| M-H | **+1.899** [+0.843,+2.961] | **+3.254** [+1.931,+4.553] |
| 180 deg M-A / M-F / M-H | +0.449/+1.347/+0.341 | +0.717/+0.931/+0.528 |
| 0104 M-A / M-F / M-H | +1.11/+3.34/+0.66 | +1.56/+1.65/+1.01 |
| 0116 M-A / M-F / M-H | +0.64/+1.77/+0.64 | +0.93/+1.85/+0.72 |

Every 180-degree comparison is >= +0.20 dB on both hosts and both seeds; 0104
and 0116 are positive separately, no single frame decides a sign. The raw
(un-denoised) foreground deltas are M-A +2.396/+3.331 and M-F +1.235/+2.146,
so the gain does not depend on the denoiser. On 0104 the ellipse region holds
**95.1 %** of A's foreground SSE (0116 84.8 %, 0128 11.1 %, 0141 25.4 %);
M removes 56.5 % (0104) and 27.3 % (0116) of the total foreground error.
L20 lamp metrics: M core -60.8 %, ring15 -99.4 %.

#### 5.6.6 Decision under the locked rules

1. **Uniform scaling reproduces B.** All of mean|B-Gn| <= 0.05, mean|Un-A|
   <= 0.05, RMS(B-Gn)/RMS(B-A) <= 0.25 and the 180-degree direction test pass
   on both hosts. B is a near-lamp *total* effect; the §5.5 spatial account is
   withdrawn.
2. **H relieves the 180-degree conflict but is not deployable.** H-F is
   positive in the 180-degree group on both hosts and both seeds; H-A is
   +0.108/+0.188 there. But GS H-A +0.157 misses the +0.20 bar, mean LPIPS
   rises on both hosts, and the L20 lamp ring is +67.4 %. So F's 180-degree
   loss is mostly an integral deficit (mechanism), not a shape defect.
3. **M's advantage is consistent.** M-A, M-F and M-H are each >= +0.20 dB in
   the 180-degree group on both hosts and both seeds, and 0104/0116 are
   positive separately. Rule 3's condition for locating the intra-ellipse
   residual is met. M is a diagnostic bound, not an attainable GS
   parameterisation, and the gains are measured with the GS sampler and the
   same object, so they are not a sampler or geometry artefact.
4. Rule 4's fallback (group/lamp-constrained refits) is not triggered because
   M does have a consistent extra gain; the intra-ellipse residual is the
   first target, and the group/lamp constraints remain the fallback if the
   residual turns out to be shape-constrained rather than direction-limited.

#### 5.6.7 §5.5 errata (independent)

* **G/U construction.** §5.5 scaled the whole 4,618-row table; 4,591 shell
  rows changed in each of G and U. Every §5.5 G/U number and the
  "dimming fails / spatial term works" interpretation are withdrawn. The
  near-only control gives Gn-A +0.047/+0.486, Un-A -0.030/-0.031, i.e. the
  opposite conclusion: the level term explains B, the spatial term is neutral
  to slightly negative.
* **Core/ring withdrawal is itself withdrawn.** §5.5.1 item 5 and the
  corresponding §5.5.7 bullet claimed the §5.4 table was unreproducible. It
  was a frame-0004 check (a frame with no lamp) and a mask re-specification
  that turned the lamp region into the bright background. With the L20 mask
  the archived values reproduce to < 0.01 % (A 583,219.5 vs 583,219.46;
  11,233.9 vs 11,233.95; 53,046.7 vs 53,046.72) on both hosts and both seeds,
  and the §5.4 rule-2 PASS (C core -15.6 %, ring -4.5 %) stands. The §5.5 S20
  numbers remain valid only as an S20-region (bright-background) diagnostic.
* **The 0128 ring.** Under S20 the ring15 of 0128 has 736 px; its mean
  squared linear error is 198.6 for A and 2,596 for F (sums 1.46e5 vs
  1.91e6, 13.1x; frame-averaged over the 16 frames mask56 reports A 30.4 vs
  F 173.9). Nine pixels at rows 116-121, columns 297-302 carry 99.98 % of
  F's ring error: the observation is 0.0 there, A is 0.0 on seven of them
  and 340.4/173.9 on two, F is 27.8-769.9. Ray attribution on 62 pixels
  (51 L20 + the 11 ring15 pixels with the largest |F-A|) reproduces the A
  render (corr 0.9885, mean ratio 0.979, unflipped Mitsuba film
  convention; the y-flipped mapping gives 0.19/1.6e-4 and is rejected).
  All 62 rays first hit near row 4615 at depth 2 (first-emission 0,
  beta 0.03-0.55), i.e. they pass through the near-lamp Gaussian support,
  not the far field; the compositor's direct emission on them is only ~0.1,
  so the measured radiance is host shading. F's near design lights five
  formerly dark rows (4605, 4606, 4609, 4612, 4616, e up to 2709) while
  dimming the four bright rows (4610 x0.017, 4611 x0.29, 4613 x0.24, 4614
  x0.03). The halo is therefore real as a render and real as an
  out-of-support light leak from the newly lit near rows, seen through the
  near-lamp support; under L20 the same frame improves (core -63.7 %, ring15
  -52.8 %), so it lies outside the lamp-face support and does not touch the
  lamp-face metrics, but it is a genuine cost of F's fit and not a metric
  artefact.
* **F/LPIPS and 180 degrees.** §5.5's F facts stand: F-A 6/8 groups positive,
  F-P 8/8, F lights 5 of the 8 formerly dark rows, and the 3001 leave-group
  ordering F < T,P in 4/4 and F < A in 3/4. §5.5's rule-1 failure (180 deg,
  NeRF LPIPS, S20 ring) also stands as written; this round adds the L20
  counterpart (lamp ring +18.4 %).

#### 5.6.6b Cost

512 formal images took 1,692 s of rendering: pure-GS lights 1.78-1.86 s per
image (58 s per light-host), M 13.6-13.9 s per image (7.6x, the NeRF light is
queried only on ellipse rays). One OptiX denoise and one official metric pass
per image. The N/R diagnostics cost 72-78 s per frame at 256 spp. On the GS
host M builds a second read-only NeRF pipeline; the 16 GB card held both
without OOM. Pipeline load is 40-90 s per run (two loads for M on GS).

## §5.6 独立勘误（§5.7 附件，2026-12-14，基线 767dadc）

本节只改写 §5.6 中由分母口径、逐射线索引和可加性记录造成的错误；§5.6 的
双种子图片、正式评分与 M 的主结果不变。所有数字来自
`results/head_cross_57/errata57.json`、`additivity57.json`、`attr57/` 与
`results/head_radial_54/q_check57_{gs,nerf}.npz`。

### E1 分组积分偏差的分母口径

`head_build_56.py` 的 `max(|ΔE|)/min(E_ref)` 让分子与分母可能取不同通道。
按 RUN 的逐通道 `max_c(|E_c−R_c|/R_c)` 重算，得到每旋转组的最大通道偏差：

| 对 | 0° | 90° | 180° | 270° |
|---|---|---|---|---|
| Gn−B | 0.459 % | 0.620 % | 0.125 % | 0.992 % |
| Un−A | 0.462 % | 0.623 % | 0.125 % | 0.982 % |
| H−A | 1.670 % | 0.969 % | 0.975 % | 1.909 % |
| F−P | 1.670 % | 0.969 % | 0.975 % | 1.909 % |

旧记录中的 `H−A` 混合分母值为 3.349/1.943/1.803/3.829 %，`build56.json`
另存的 `stored_group_rel_max` 为 1.977 %，二者都不是逐通道口径；§5.6 正文的
“1.670/0.969/0.975/1.909 %” 在重算后成立（最大 1.909 %）。这确认了
§5.6 的 H 在 180° 的改善判断，不改变 LPIPS 与 L20 环退化的结论。

独立检查集：两 host 的 16 个内部帧重新抽取表面 q（按文件名联结，四组分别
平均；32 帧校准表只作几何来源）。逐组最大通道偏差：

| host | 对 | 0° | 90° | 180° | 270° |
|---|---|---|---|---|---|
| GS | Gn−B | 1.005 % | 0.654 % | 1.077 % | 0.503 % |
| GS | H−A | 2.416 % | 1.300 % | 2.679 % | 1.118 % |
| NeRF | Gn−B | 0.968 % | 0.665 % | 1.006 % | 0.628 % |
| NeRF | H−A | 2.410 % | 1.398 % | 2.596 % | 1.065 % |

全部低于 3 %，最大 2.679 %（GS、H−A、180°）。

### E2 0128 的异常像素来自相机直视近−近路径，而非宿主着色

用真实亚像素样本重做逐射线归因（每像素 4 批 × 64 spp，种子 1–4 与
1001–1004；A 与 F 各一次原生渲染；HL 转储含 p/wi/valid/strategy，并与
float64 合成器逐像素重建，亮度 `max|Le−composite|` ≤ 1.1e-4）。对 §5.6 选出的
62 个像素（top-9 ring15、全部 11 个 ring15、51 个 L20）：

* 异常像素上 `strategy==4` 与 `valid<0.5` 完全一致（不匹配 0）。这些样本
  是**相机直视的 miss 点**，不是物体表面着色。
* 在 top-9 环像素上，A 的原始辐射度为 0 的占 7 个（另 2 个为 340.4/173.9）；
  F 为 27.8–712.0。重建残差与原始图逐像素一致。
* 椭圆外近灯行没有任何发光项（`near_outside_emitting_terms = 0`），因此
  该环不是“近灯支撑上的宿主着色”泄漏，而是 5 个新点亮近灯行在**直视
  背景**上的直接发射（近−近，first/second hit 均为近灯行）。

因此 §5.6.5 中“measured radiance is host shading”一句撤回。F 确实点亮了
4605/4606/4609/4612/4616 并压暗 4610/4611/4613/4614（该设计事实保留），但
0128 环的路径类型是直视近−近发射；其 L20 下的改善（core −63.7 %、ring15
−52.8 %）与“环在灯面支撑之外”的判断不变。

### E3 可加性与 SSE 复现

A+N ≈ M+R：四个帧（0104/0116/0128/0141）、两 host、seed 1，全图相对 L1
为 9.7e-6–8.3e-5，前景 1.5e-5–1.3e-4；最大像素差在 float16 极端像素上可达
1.0（0116 全图 max=1.0），其余 ≤1.5e-3。可加性成立。

§5.6 的 95.1 % / 84.8 % 无法从归档数组按“变化像素掩码 + 前景 + 线性亮度”
定义复现，标为**未核实**。可直接复算的逐像素量（seed 1；变化像素上的 SSE
占前景 SSE 份额 / 替换实际移除的份额）：

| 帧 | GS 份额 | GS 移除(变化像素) | NeRF 份额 | NeRF 移除(变化像素) |
|---|---|---|---|---|
| 0104 | 99.5 % | 79.1 % | 99.0 % | 77.4 % |
| 0116 | 94.4 % | 42.7 % | 91.2 % | 65.8 % |
| 0128 | 36.3 % | 24.9 % | 30.6 % | 53.6 % |
| 0141 | 5.7 % | 6.8 % | 1.0 % | 41.7 % |

seed 1001 的同方向数值在 `additivity57.json`。单帧 0104 的“约 9.2 %”不能
推广；0128/0141 的替换覆盖面远小于 0104，故不能借此排除材质误差。

### E4 对 §5.6 其它结论的影响

§5.6 的 512 张正式图、双种子统计、M 相对于 A 的主均值和分组序列全部保持
不变（§5.7 的 A/M 复现检查在 0104/0116/0166/0016 上逐位一致，见 §5.7）。
上述三条只修正误差归因、分母口径和可加性记录，不改动任何正式端点。

## §5.7 可分离位置/方向分布：交叉表、探针标定与 576 图正式评分（2026-12-14，基线 767dadc）

### 5.7.1 预注册设计

* 分组：32 个训练侧校准帧（每旋转组 8 帧）建表与标定；16 个内部帧
  （0004…0191）正式评分；20 个封存视角未读取、未渲染、未评分。
* 交叉表：64² 网格内的 3,228 个位置节点 × 32 帧各 64 个独立有效表面原点
  得到的 2,048 个方向节点；全交叉射线 o_ij = p_i − t_j d_j，方向 d_j；A 用
  §5.3 shell 后端、N 用独立 NeRF pipeline 查询（种子 5701；参考帧 0002，
  camera_idx 2）。
* 边缘分布 P_L(x)、D_L(ω)，4 近邻逆距离平方插值；方向覆盖率按 3° 弦距。
* 模式：A/M/O/W/K/AA/NA/AN/NN。仅椭圆内、被表覆盖、物体受光样本切换；
  其余回退 A。gain_V = ΣwN / ΣwV，w = πab(r_hi²−r_lo²)|d·u|/(n_band·t²)，
  探针 32 帧 × 256 原点 × 3 等面积带（seed 5703），先平均原点、再平均帧与组。
* 正式协议：512²、256 spp、64 spp/批、power_of_two=False、box、一次普通
  OptiX 降噪、eval_use_mask、克隆 batch、官方指标；种子 1/1001
  （子批 1–4 / 1001–1004）。共 576 张评分图。

清单与输入哈希见 `results/head_cross_57/manifest57.json`（在评分前写入）。

### 5.7.2 表与离线/原生一致性

| 检查 | 结果 |
|---|---|
| A 边缘自洽 max|Σ_j − μ| | 3.4e-13 |
| N 边缘自洽 | 2.3e-13 |
| shell 后端 vs float64 合成器（4,096 单元） | rel L1 1.9e-15（max 1.7e-11） |
| 同线 A（±2 % t） | rel L1 1.8e-15 |
| 同线 N | 结构上与 t 无关（eval 只用 p 与 wi） |
| 相机/旋转条件性（各组，固定 canonical 线） | 0 / 87.0 % / 118.0 % / 118.6 % |
| A 表 vs 原生 emitter（512 单元，同积分） | 单元 rel L1 ≤1.61e-4（float16）；逐通道积分偏差 ≤1.03e-5 |
| 独立方向样本 5702（64²×2,048） | 乘积 rel L1 15.39 %；D_N 14.06 %；组 0 达 49.2 % |
| 96 位置网格分辨率检查 | 乘积 rel L1 0.94 %（位置稳定） |
| 预注册升级 96 位置 × 128 方向（seed 5701 vs 5702） | 乘积 rel L1 16.59 %；NA 1.46 %、AN/NN 16.2–19.5 %、组 0 49.0 % |

结论：**位置表稳定；方向表在两个独立方向样本之间不稳定**（>3 %）。按
RUN §3.7，方向场标为“证据不足”；相机/旋转条件性 87–119 % 按 §3.3 列为
混杂项，方向效应在消除它之前不能单独归因。A 的离线/原生调用在同积分口径
上一致到 1.03e-5。

### 5.7.3 标定与独立探针检查

逐通道 gain（GS host / NeRF host）：

| 模式 | GS | NeRF |
|---|---|---|
| K | 0.4355, 0.4009, 0.3917 | 0.4030, 0.3708, 0.3623 |
| AA | 222.34, 203.49, 99.74 | 205.68, 188.12, 92.21 |
| NA | 221.94, 203.12, 99.57 | 205.31, 187.79, 92.06 |
| AN | 204.67, 186.49, 91.20 | 195.54, 178.11, 87.12 |
| NN | 208.41, 190.08, 92.93 | 199.39, 181.79, 88.91 |

校准帧内逐组相对偏差（最大通道）：K/AA/NA 为 −15.1…+6.7 %；AN/NN 为
−50.6…+55.5 %（两组反向）。用独立探针（seed 5704，同 32 帧、另一批表面点）
检查固定 gain 的迁移：总偏差 K 0.11 %、AA 0.16 %、NA 0.12 %（GS）/0.67 %、
0.74 %、0.71 %（NeRF）；AN 2.09 %/2.41 %、NN 2.40 %/2.06 %。但**分组偏差
3.5–52.0 %**（两组 0 最大），远超 RUN 的 1 %/3 % 门槛；按预注册只单列、
不用独立检查集回调标定。

原因是 NeRF 光在物体侧探针上的响应极不稳定：同一旋转组内，逐帧
ΣwN（K_N）跨 0.003–304.9，而 GS 的 ΣwA（K_V）仅 168–392（32 帧，两 host
一致）。作为代理诊断，M 渲染的 op 转储中椭圆内查询的 N/A 平均比为
1.08（0004）与 1.13（0104），而探针积分为 0.435——探针型全局 gain 不能
代表渲染查询的实际能量。这解释了 K/AA 在 0104 上 −9.3 dB、而 M 为 +1.1 dB。

### 5.7.4 覆盖

按 host/组统计（16 帧 × 2 种子）：被切换样本占全部路径样本 7.0–10.3 %；
被覆盖亮度的份额 99.48–100 %（要求 ≥95 %）；由于均匀路径采样下样本份额
即立体角份额，固体角覆盖同值。O−W 对比为 0.000 dB（两组均 100 % 覆盖），
故 W 与 O 在本轮等价；仍按预注册独立渲染并报告。

### 5.7.5 正式评分（576 张）

A/M 复现：两 host、16 帧 × 2 种子上 psnr 与 §5.6 的差为 **0.0**（六项指标
均逐值相同）。主对比（官方 PSNR，帧等权、10,000× 分组建模 bootstrap 95 % CI；
种子几乎不改变结果）：

| 对比 | GS host | NeRF host |
|---|---|---|
| camera = M−O | +0.058 [−0.000, 0.144]，5/16 | +0.046 [−0.001, 0.111]，4/16 |
| object_only = O−A | +1.998 [0.895, 3.107]，11/16 | +3.448 [2.065, 4.773]，16/16 |
| uncovered = O−W | −0.000 | +0.001 |
| level = K−A | −2.456 [−3.744, −1.264]，1/16 | −0.279 [−1.596, 1.012]，10/16 |
| discard_A = AA−K | −0.018 [−0.024, −0.013] | −0.020 [−0.029, −0.013] |
| position = ½[(NA−AA)+(NN−AN)] | −0.015 [−0.035, 0.005]，9/16 | +0.019 [0.001, 0.037]，14/16 |
| direction = ½[(AN−AA)+(NN−NA)] | −1.958 [−2.889, −1.027]，3/16 | −1.740 [−2.486, −0.990]，0/16 |
| interaction | −0.023 [−0.061, 0.015] | −0.043 [−0.067, −0.021] |
| remaining_N = W−NN | +6.446 [3.710, 9.275]，14/16 | +5.468 [3.025, 8.045]，16/16 |
| net = M−A | +2.056 [0.966, 3.145]，12/16 | +3.494 [2.139, 4.789]，16/16 |
| position−direction | +1.944 [0.999, 2.884]，13/16 | +1.759 [0.993, 2.519]，15/16 |

分组（0/90/180/270°）：net GS [1.63, 1.76, 0.45, 4.39]，NeRF [4.91, 3.29,
0.72, 5.06]；direction GS [−2.75, −1.05, −0.89, −3.15]，NeRF [−2.17, −1.17,
−1.13, −2.50]；position 的组内符号在 GS 混合（−0.052…+0.017），NeRF 全正
（+0.007…+0.031）。种子：net GS [2.031, 2.081]、NeRF [3.511, 3.477]；
position/direction 的两种子差 <0.02 dB。L20 有灯 8 帧 / 无灯 8 帧：net
+0.605/+3.506（GS）、+2.100/+4.889（NeRF）；direction −0.868/−3.049（GS）、
−1.051/−2.429（NeRF）；position −0.033/+0.004（GS）、+0.001/+0.036（NeRF）。

单模式相对 A：AA−A −2.474/−0.300，AN−A −4.421/−2.019，NN−A −4.447/−2.021。
即四个可分离乘积**没有一个在图像层面胜过原始 A**，最接近的 AA 也低
0.3–2.5 dB。

双种子方差分解（前景、未裁剪线性 RGB）：所有模式系统残差份额 ≥98.6 %，
单种子采样方差份额 ≤1.4 %（M：GS 0.8 %、NeRF 1.4 %；其余 ≤0.3 %）。本轮
的差异不是采样方差或降噪起伏造成的。

关键帧（两 host，官方 psnr；A → M，K/AA，AN/NN）：

| 帧 | host | A → M | AA | NN | level | direction | remaining_N |
|---|---|---|---|---|---|---|---|
| 0104 | GS | 30.34 → 31.46 | 21.02 | 17.78 | −9.30 | −3.25 | 13.68 |
| 0104 | NeRF | 28.68 → 30.24 | 21.54 | 18.14 | −7.12 | −3.42 | 12.10 |
| 0116 | GS | 29.41 → 30.05 | 24.67 | 24.52 | −4.73 | −0.18 | 5.52 |
| 0116 | NeRF | 34.17 → 35.10 | 27.16 | 26.53 | −7.01 | −0.64 | 8.56 |
| 0066 | GS | 25.08 → 31.04 | 20.00 | 16.44 | −5.05 | −3.57 | 14.60 |
| 0066 | NeRF | 21.55 → 29.08 | 18.57 | 16.24 | −2.95 | −2.39 | 12.84 |
| 0166 | GS | 28.60 → 36.38 | 27.81 | 23.17 | −0.75 | −4.61 | 13.21 |
| 0166 | NeRF | 24.95 → 31.95 | 27.29 | 23.81 | +2.40 | −3.53 | 8.14 |

误差图（`figures/fig_error_maps.png`）显示：0166 的肩部在 A 中偏亮（红），
M/W 修正，而各乘积模式转为过暗（蓝）；0104 的误差主要集中在物体侧且 M 的
净收益最小（+1.1/+1.6 dB），乘积模式的总体压暗误差占主导；0116 的收益主要
来自总量（level），方向项几乎为零；0066 总量与方向均显著。

### 5.7.6 判据结论

1. **基线、相机直视与覆盖：通过。** A/M 逐位复现；camera ≤+0.06 dB；
   覆盖亮度 ≥99.5 %；uncovered ≈0；O−A 为 +2.00/+3.45 dB，即排除相机直视
   背景后 M 的优势几乎全部保留（97 %/99 %）。
2. **位置：未达门槛。** 两 host X = −0.015/+0.019 dB，远低于 +0.20；只有
   NeRF host 的 CI 下界 >0。位置场本身稳定，但无可复现收益。
3. **方向：未达门槛且方向场不稳定。** X = −1.96/−1.74 dB（两 host 均显著为
   负，GS 3/16、NeRF 0/16 帧为正），但独立方向样本 15–17 %、相机条件性
   87–119 %，按 §3.7 方向结论标“证据不足”，不能作为方向分布的物理结论。
4. **联合项：达到 W−NN 门槛但被标定/条件性混杂。** W−NN +6.45/+5.47 dB，
   4/4 组同号；同线与插值检查中 A 通过、方向失败。由于乘积的全局 gain 在
   渲染查询上不成立（探针 0.435 vs 渲染 1.08–1.13），W−NN 混合了尺度与
   结构，不能自动归为位置—方向耦合并进入联合表示学习。
5. **亮度不能解释优势。** K−A = −2.46/−0.28 dB：单纯总量/色度校准不产生
   收益；M 的收益需要结构项。与 §5.6 的 G 臂一致。

状态标注：第 1、2、5 条为**实测**；第 3 条的方向数值为**实测的条件性对比**，
其物理归因**证据不足**；第 4 条为**实测对比 + 代理诊断**，联合机制为推测；
探针→渲染的 gain 迁移失败为**实测**（K、AA 图像与 op 转储比）。

### 5.7.7 成本

576 张：A 1.8 s/图；M/O 15.0 s/图；W 25.0 s/图；K/AA/NA/AN/NN 38.4–39.1 s/图
（覆盖亮度统计与 64 位边缘查询）；两 host 合计 15,990 s ≈ 4.44 h 渲染，
另有每 run 40–90 s 的 pipeline 加载。所有图一次普通 OptiX 降噪、一次官方
指标。
## §5.8 采样方差、残留光照误差与实际渲染成本（2026-12-14，基线 f37a720）

### 5.8.1 预注册、输入与执行边界

本轮只改光源与采样数。冻结物体、材质、vMF 引导、相机、旋转、遮挡、曝光与评分器均锁定在 §5.7 实际使用的配置：A 固定为 `results/head_capacity_55/lights/A.pt`（SHA256 `83de9c91…c9163`，4605+13 行，K=2，硬椭圆，float64 CUDA shell），两 host 分别为 GS 与 NeRF 训练的 step-2319 冻结端点。六种模式在运行前写死在入口中：A256、O256、A1024、O1024、A4096、N256；没有搜索分支。manifest 在评分前写入 `results/head_sampling_58/manifest58.json`，冻结输入哈希、设备与软件版本、16 内部帧与 4 个旋转组、双种子子批序列、协议、M/C/V 公式、判断阈值和计时口径。20 个封存测试视角未被读取、渲染或评分；无训练、蒸馏、拟合或选参；纯 A 路径不调用 NeRF，也不依赖 NeRF 表；NeRF 只作诊断与完整基线对照。

原生后端为 §5.3 CUDA shell（`GS_FAST_QUERY=1`、`GS_FAST_MODE=cuda_shell`、`GS_FAST_BACKWARD=cuda`）；进程日志显示 `[gsshell] calls=… fallback_rays=0`，即全部射线由 CUDA shell 服务，无回退。所有输出按 host、tag、frame、seed、spp 与协议哈希索引，JSON 原子更新；协议不一致的缓存不合并。

### 5.8.2 外部审计与本地方差复算

`test58.py` 5 项全过。`audit58.py` 输出 `reference check OK`，读取 18 份 §5.7 eval JSON 的 576 条记录，13 项对比的六指标均值与逐帧 PSNR、以及 288 个帧×灯×宿主的线性恒等式全部复算通过。随后用本地原始 float32 raw、原 EXR 与前景 mask 重算 §1 表：GS host O−A 官方 PSNR +1.9979 dB、0041/0054 占 A 的 ΣM 99.700%、A 的 ΣV/ΣM 0.246%、mean(V/M) 41.08%、O 的 mean(V/M) 25.19%、A→O 的 M 降幅 43.08%（C 10.15、V 32.93 个百分点）、V_O<V_A 16/16、C_O<C_A 11/16；NeRF host 对应为 +3.4480 dB、99.526%、0.332%、38.85%、24.25%、50.73%（18.89、31.85）、16/16、16/16。与 RUN 表逐项一致。§5.7 manifest 将 V 写成除以 4，代码与全部数值实际除以 2（两点种子平均图的方差估计）；本轮保持后者。

### 5.8.3 0041/0054 的逐像素路径归因

对 A 与 O 的 top-100 原始 MSE 像素并集，取 0041 与 0054 的 64 spp 波前逐子像素归类。前景 y 方向由传输和与原始像素的相关系数确认（同向 0.990–0.997，翻转 −0.04–0.30），因此下文方位可靠。

- **0041**：目标像素平均 52–76% 的子像素命中物体、23–33% 位于锁定椭圆内（其中相机直视且落在椭圆内的子像素平均 0.7–1.6%，单像素最高 37–70%）；A 为零而 N 为正的子像素占 14–22%。原始传输中相机直视路径占 90–96%，椭圆内路径占 33–40%。这些像素的 Σ(T⊙N)/Σ(T⊙A)（亮度）为 6.5–6.9，即 N 在该区域显著更亮。结论：0041 的 HDR 残差主要是**相机直视背景直接穿过近灯支撑**的混合像素，加上少量物体命中边缘，不是单一宿主着色误差。
- **0054**：目标像素平均 37–67% 命中物体，但椭圆内路径占比仅 0.0001（gs）/0（nerf）；相机直视路径占 89.5–97.8%。N/A 亮度比 13.0（nerf）–29.9（gs）。结论：0054 是**椭圆外背景**的高亮残差，A 在该处显著偏暗，与 §5.5 的“亮背景/宽支撑”一致；它不是近灯硬椭圆内的查询造成的。
- 全帧主结果保留；另附 1 px 腐蚀 mask 与去掉 0041/0054 的敏感性检查（`variance58.json`），不用于判定。

### 5.8.4 同射线回放与传输权重

对 0004、0066、0104、0166，两宿主，各取 seed 1 的首个 64 spp 波前（一次 evaluate_light 调用，16 777 216 条活跃样本），在乘光前保存 T=`var_dict["rgb"]`、p、wi、active_s、valid_ray、strategy、像素位置、ray 与孔径样本；对象标签与 strategy 4 互校验（mismatch 0）。全波前分块汇总，每帧分层抽取约 8180 条活跃椭圆内物体射线做详细回放；零贡献与零亮度行保留。

- **复原校验**：用捕获的 p/wi 重建每行光值并代入同种子第二次渲染，A 与 O 的未降噪 raw 与原生的全图 rel L1 分别为 2.5e−12–7.7e−12 与 2.5e−12–1.5e−7（目标 ≤1e−4）；纯 A 同种子重渲染 rel L1 1e−12。回放入口、标签与索引一致。
- **传感器权重**：`sensor.sample_direction` 的 ray_weight 范围 0–1.255，并非恒为 1；因此 T 不是完整的线性因子，传输统计使用 T⊙ray_weight。重采样像素与原始像素的 floor 坐标一致率 16 776 516/16 777 216（99.996%）。
- **全波前**：物体命中 1.98–3.19 M、相机直视 13.6–14.8 M、椭圆内=椭圆内物体 0.83–1.42 M；T=0 行 0.58–1.26 M，A=0 行 0.48–0.73 M，有效受光 15.5–16.2 M。反向穿过灯面的行（`D·u≤0` 且灯面在前的“背向”桶）在四帧均为 0，因此该桶没有可用样本。
- **传输加权比**：同一批椭圆内物体射线上，按计数 ΣN/ΣA（亮度）为 gs 0.47–1.13、nerf 0.37–0.92；按真实传输 Σ(T⊙N)/Σ(T⊙A) 只有 gs 0.286–0.352、nerf 0.273–0.368（逐帧：0.325/0.311/0.286/0.352 与 0.368/0.273/0.360/0.285）。也就是说，N 在这些射线上总亮度更低，O 的画质收益来自空间分布而不是总量；旧的 1.08/1.13 是未按物体与路径加权的命中子集亮度和之比，0.435 是另一量纲的探针 R 通道增益，三者不可直接互换。
- **零 A 路径**：A 为零而 N 大于零的路径每帧 2964–3538 条，但它们对 Σ|T⊙N| 的份额为 0.000——这些行的传输为零。A 的高贡献样本更集中：Σ|T⊙A| 的前 1% 路径占 35–52%，而 Σ|T⊙N| 的前 1% 只占 18–34%。这支持 A 的少量高亮路径主导其种子方差，而不是“零光”样本。

### 5.8.5 同线与相机/旋转条件

固定 canonical 灯面线，用真实 emitter 对 A/N 分别测 t×{0.98,1,1.02}（GL 位移 ±0.0146–0.0188）：

- A 对起点距离几乎不变（rel L1 0.7e−6–1.0e−6）；N 在 0.98 处 rel L1 0.03–0.28，在 1.02 处 0.93–0.99。**不能假定同一灯面线上的沿线不变性**：`NeRFEmitter.eval` 使用实际 si.p，近场起点改变会改变结果，而 GS 环境查询对起点不敏感。
- 固定世界变换、仅换相机索引（同一 (o,d)）：A 完全不变（0.0）；N 变化 17–92%。原因是 NeRF op 的 rotater 使用 camera_idx，仅换索引就会改变其内部旋转，即使外部 world2cam 未变；这条不是纯“相机外观”效应。
- 固定相机索引、换旋转并把世界射线逆变换回同一 canonical 线（canonical P/D 最大偏差 0–1.7e−16）：A 变化 ≤1.6e−7；N 变化 0–4.4e−5。旋转混杂在按 canonical 线比较时可忽略（远低于 1% 门槛）。
- 两者同步变化时 N 变化 17–92%，由相机索引主导。
- **maxt 单位**：GL→MI 只含均匀缩放；实测 GL 距离与 canonical 距离之比 1.500150，等于 1/(2·gs_scale)（gs_scale=0.333333），与公式一致。near=0，outside_only=False，因此渲染路径没有有限的 maxt（校准探针的 maxt 才是有限量）。无法读取沿程权重，旋转区域累积消光无法直接报告。

### 5.8.6 配对探针与“旧可见性”

按 §5.7 的等面积灯带与 dΩ 权重，在上述四帧的物体样本点上生成配对探针，比较三种可见性口径：

- **旧口径**（`scene.ray_test`，偏移 1e−4、maxt=t−2e−4）：四帧“可见”比例均为 **1.000**——该校验没有合并 SDF 分支，实际上没有剔除任何遮挡。
- **SDF 口径**（`integrator.ray_test`，合并 SDF）：可见比例 gs 0.9908/0.9426/0.7501/0.4851，nerf 0.9904/0.9418/0.7418/0.4925。被旧口径漏掉的遮挡在 0104/0166 达 25%/51%。
- **dΩ 加权 N/A（亮度）**：旧口径 gs 0.951/0.798/0.597/0.221，nerf 0.927/0.822/0.553/0.230；SDF 口径 gs 0.956/0.835/0.962/0.413，nerf 0.931/0.861/0.950/0.448。可见性口径在 0104/0166 把比值改变 60–100%，这解释了 §5.7 分组增益为何跨旋转不稳定：旧标定把被 SDF 遮挡的探针也计入了。
- 正半球限制（`D·u>0`）与 SDF 口径结果完全相同（covered 探针本身已满足 `du>0`），因此该限制不提供额外筛选。

### 5.8.7 采样前缀、路径指纹与历史一致性

- 同一帧同一 seed 的 64 spp 子批序列是低采样序列的前缀：单独渲染并平均前 4/16 批，与渲染器的 A256/A1024 raw 的 rel L1 为 3.0e−8/5.0e−8，重复渲染确定性 2.4e−12。
- A256 与 N256 在同一 seed 下的前 4 个 64 spp 波前具有完全相同的 p、wi、T、guiding_weight 与 valid 标签哈希（两宿主、4/4 批次全等）。换光不改变采样，只改变辐射度求值；因此 A4096−N256 是纯光源/采样数比较。
- A256/O256 在四个 replay 帧、两种子上对 §5.7 同协议记录重放：32 条记录的六项官方指标差全为 0.0，raw 全图/前景 rel L1 最大 8.9e−12/9.8e−12。历史记录可直接复用为一致性证据。

### 5.8.8 正式评分（384 张）

六模式 × 两宿主 × 16 内部帧 × 2 起始种子 = 384 张，全部为原生 512²、box、64 spp/批、`power_of_two=False`、`primal_spp_mult=1`、一次普通 OptiX 降噪（无 G-buffer）、`eval_use_mask=True`、复制 batch、官方 `get_image_metrics_and_images`。全部记录通过 `audit58.load_scores` 的协议检查。A256 与 O256 的 16 帧双种子均值与 §5.7 完全一致（GS 30.8329/30.7901 dB；NeRF 29.4419/29.4771 dB），四帧逐帧重放差为 0.0。

**表 1　各模式质量、耗时与峰值显存（16 帧 × 2 种子）**

| host | 模式 | PSNR | fg sRGB PSNR | fg sRGB MAE | SSIM | LPIPS | wall 均值 | 中位 | P90 | 峰值 MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GS | A256 | 30.8115 | 30.4828 | 0.02073 | 0.9830 | 0.0331 | 1.75 | 1.74 | 1.81 | 4781 |
| GS | O256 | 32.8094 | 32.4788 | 0.01505 | 0.9831 | 0.0320 | 15.05 | 14.77 | 18.22 | 8635 |
| GS | A1024 | 30.7415 | 30.4193 | 0.02093 | 0.9805 | 0.0359 | 6.52 | 6.50 | 6.74 | 4877 |
| GS | O1024 | 32.6977 | 32.3717 | 0.01532 | 0.9810 | 0.0350 | 59.78 | 58.34 | 72.62 | 8735 |
| GS | A4096 | 30.6811 | 30.3624 | 0.02111 | 0.9786 | 0.0383 | 25.68 | 25.72 | 26.57 | 5261 |
| GS | N256 | 30.5981 | 30.5033 | 0.02262 | 0.9761 | 0.0383 | 70.83 | 70.79 | 71.33 | 6833 |
| NeRF | A256 | 29.4595 | 29.0604 | 0.02997 | 0.9836 | 0.0272 | 1.73 | 1.71 | 1.81 | 4781 |
| NeRF | O256 | 32.9075 | 32.4148 | 0.01611 | 0.9836 | 0.0267 | 14.97 | 14.59 | 18.22 | 7421 |
| NeRF | A1024 | 29.3910 | 28.9984 | 0.03011 | 0.9811 | 0.0302 | 6.51 | 6.52 | 6.72 | 4877 |
| NeRF | O1024 | 32.7532 | 32.2699 | 0.01647 | 0.9810 | 0.0298 | 59.69 | 58.08 | 72.43 | 7517 |
| NeRF | A4096 | 29.3269 | 28.9375 | 0.03026 | 0.9789 | 0.0328 | 25.62 | 25.69 | 26.36 | 5261 |
| NeRF | N256 | 35.7394 | 35.5566 | 0.01086 | 0.9801 | 0.0281 | 70.89 | 70.88 | 71.35 | 5669 |

**表 2　差距、缩小量、区间、分组与种子（官方 PSNR，dB）**

| host | 量 | 均值 | 95% 区间 | 两种子 | 四组 |
|---|---|---:|---|---|---|
| GS | G256 = O256−A256 | +1.9979 | [+0.882,+3.112] | +1.97,+2.02 | +1.51,+1.64,+0.45,+4.39 |
| GS | G1024 = O1024−A1024 | +1.9563 | [+0.870,+3.034] | +1.95,+1.97 | +1.52,+1.62,+0.42,+4.27 |
| GS | D = G256−G1024 | +0.0416 | [+0.002,+0.089] | +0.03,+0.06 | — |
| GS | A4096−N256 | +0.0830 | [−1.051,+1.321] | +0.10,+0.07 | +0.44,−0.76,+2.90,−2.25 |
| GS | A256−N256 | +0.2134 | [−0.920,+1.445] | — | — |
| NeRF | G256 | +3.4480 | [+2.067,+4.785] | +3.47,+3.43 | +4.83,+3.18,+0.72,+5.06 |
| NeRF | G1024 | +3.3621 | [+2.014,+4.662] | +3.37,+3.36 | +4.74,+3.10,+0.66,+4.94 |
| NeRF | D | +0.0858 | [+0.043,+0.130] | +0.10,+0.07 | — |
| NeRF | A4096−N256 | −6.4125 | [−7.693,−5.134] | −6.40,−6.42 | −8.39,−5.98,−3.08,−8.20 |
| NeRF | A256−N256 | −6.2799 | [−7.607,−4.949] | — | — |

GS 的 A4096−N256 最差三帧为 0166 −4.65、0078 −4.23、0178 −4.19；NeRF 为 0004 −12.60、0028 −11.84、0166 −9.57。A4096−N256 的其余指标：GS 的 fg sRGB PSNR −0.141、未降噪 fg sRGB PSNR +0.137、MAE −0.00151、SSIM +0.00246、LPIPS −0.00003；NeRF 为 −6.619、−5.266、+0.01941、−0.00120、+0.00464。

**线性 V/C/M（前景、未裁剪、float64）。** 固定 A256 分母的逐帧平均 M/C/V 降幅：

| host | 模式 | M 降幅 | C 降幅 | V 降幅 | 闭合 |
|---|---|---:|---:|---:|---:|
| GS | O256 | +43.08% | +10.15 | +32.93 | 8.5e−16 |
| GS | A1024 | +29.97% | −0.49 | +30.46 | 5.5e−16 |
| GS | O1024 | +48.91% | +9.84 | +39.06 | 1.6e−15 |
| GS | A4096 | +37.83% | −0.63 | +38.46 | 8.8e−16 |
| GS | N256 | +35.24% | −1.43 | +36.67 | 5.0e−16 |
| NeRF | O256 | +50.73% | +18.89 | +31.85 | 5.1e−16 |
| NeRF | A1024 | +28.15% | −0.26 | +28.41 | 7.3e−16 |
| NeRF | O1024 | +55.89% | +18.80 | +37.09 | 7.0e−16 |
| NeRF | A4096 | +35.87% | −0.24 | +36.11 | 1.1e−15 |
| NeRF | N256 | +88.64% | +52.68 | +35.96 | 6.9e−16 |

V 随采样数按 1/spp 下降：V1024/V256 的逐帧均值为 GS A 0.239、O 0.236；NeRF A 0.258、O 0.238（中位 0.25–0.26）。但合并 ΣV/ΣM 很小：GS A256 0.246%、O256 0.021%、A1024 0.064%、O1024 0.0043%、A4096 0.016%、N256 1.078%；NeRF 对应 0.332%、0.024%、0.086%、0.0045%、0.023%、2.772%。A 的 V 降幅在相同 A 分母下超过 O（GS 30.46% vs 6.14%；NeRF 28.41% vs 5.24%），但 O 的 V 本来只有 A 的约 1/12（GS）与 1/14（NeRF），能缩小的空间很小。完整 NeRF 光自身的采样方差反而更高（N256 的 ΣV/ΣM 是 A256 的 4–8 倍），说明它的逐样本辐射度更不平滑；其优势来自系统误差大幅下降（NeRF C 降 52.68%）。

**官方分数与未降噪 raw 的方向差异。** 提高采样显著改善未降噪线性前景：A 的 raw 线性 PSNR 均值 GS 25.181→26.984→27.858 dB（256→1024→4096），NeRF 23.194→24.817→25.517；O 的 raw 为 GS 28.953→29.930，NeRF 27.981→28.905。但同一批图的官方 PSNR 反而略降（GS A 30.8115→30.7415→30.6811；O 32.8094→32.6977；NeRF A 29.4595→29.3910→29.3269；O 32.9075→32.7532）。逐帧例如 0016：raw 线性 PSNR 34.186→34.834→34.964，官方 36.061→35.998→35.856。原因是正式协议只做一次普通 OptiX：低采样时降噪器抹平了大量噪声，使降噪图在 PSNR 上接近真值；高采样输入更接近收敛图，降噪作用变小，收敛图自身的系统偏差（宿主、配准、真值与光场表达）直接暴露。因此官方 PSNR 在 256 spp 已饱和，额外采样无法转化为正式收益。本轮判据仍以预注册的官方 PSNR 为准，未降噪改善只作诊断。

### 5.8.9 判据结论

1. **判断一不成立（两宿主）。** D 的均值仅 +0.0416（GS）与 +0.0858（NeRF），远低于 0.20 dB；虽然区间下界 >0、两种子同向，D/G256 只有 2.08%（GS）与 2.49%（NeRF），远未达到“差距大幅缩小”的 50%。固定 A 分母下 A 的 V 降幅确实超过 O，但 V 在合并 MSE 中只占 0.25%/0.02%，不能改变官方分数。结论：**采样数不是 §5.7 画质差距的主因；把采样从 256 提到 1024 只缩小约 2% 的差距。**
2. **残留差距稳定存在。** G1024 在两宿主均为 +1.9563/+3.3621 dB，区间下界 >0、两种子为正、四组全为正（≥3/4 条件满足），且 O 对 C 的改善一致（GS C 降 9.84%、NeRF 18.80%）。保留光场表达研究。1024 spp 仍有方差，但 V 只占 O 的 0.004–0.005%，不能把残留全算作表示误差以外的采样噪声。
3. **判断二不成立（两宿主）。** 纯 GS 4096 spp 确实更快：Σtime(N256)/Σtime(A4096) = 2.76×（GS）/2.77×（NeRF），峰值显存更低。但质量在 GS 只有 +0.0830 dB（区间跨 0，四组含 −2.25，低于 0.20 门槛），在 NeRF 为 −6.4125 dB（fg MAE 上升、LPIPS 上升）。未降噪 raw 也同向（GS A4096 27.858 vs N256 30.416；NeRF 25.517 vs 34.099）。结论：**纯 GS 更快，但没有更好；在 NeRF 宿主上明显更差。**
4. **同线与混杂。** A 沿线不变；N 对起点距离敏感（t±2% 变化 3–99%），这是 N 的实现属性，不是正式渲染的混杂（正式渲染使用真实 si.p）。仅换旋转并逆变换回同一 canonical 线时 N 变化 ≤4.4e−5，旋转混杂可忽略；仅换相机索引时 N 变化 17–92%，但正式渲染中 camera_idx 与旋转始终同步，属于既定协议而非可独立调节的自由度。旧标定的“可见性”恒为 1.0（未合并 SDF），SDF 口径在 0104/0166 剔除 25%/51% 的探针，并把 dΩ 加权 N/A 从 0.597/0.221 改为 0.962/0.413（GS）——这是 §5.7 分组增益不稳定的直接原因，而不是渲染器的相机条件性。
5. **0041/0054。** 0041 是相机直视背景穿过近灯支撑的混合像素（传输中相机直视占 90–96%，椭圆内 33–40%）；0054 是椭圆外亮背景（椭圆内份额 ~0），N/A 亮度比 13–30。两者都不是宿主着色错误，也不由硬椭圆内查询造成。

### 5.8.10 成本

384 张正式图的计时段合计 11,488 s ≈ 3.19 h（六模式×两宿主×32 张；不含启动、加载、评分与写盘）。每图均值：A256 1.7 s、O256 15.0 s、A1024 6.5 s、O1024 59.7 s、A4096 25.6 s、N256 70.9 s。峰值显存最高为 O1024 的 8.7 GB（GS host）；N256 为 6.8/5.7 GB。A4096 的 16× 样本实测总耗时约为 A256 的 14.7×（非 16×，降噪与固定开销占比很小）。后端 `cuda_shell` 全程无回退射线。

### 5.8.11 最终回答

1. **采样数提高后还差多少？** 把 spp 从 256 提到 1024，官方 PSNR 差距只缩小 0.042 dB（GS）与 0.086 dB（NeRF），即原差距的 2.1%/2.5%；G1024 仍有 +1.96/+3.36 dB。采样方差只占 A 的合并 MSE 的 0.25%/0.33%、O 的 0.02%，且 V 本身确实按 1/spp 下降（V1024/V256≈0.24）。因此差距几乎全部来自系统性的光场表达与降噪后残差，而不是采样噪声；提高采样能显著改善未降噪 raw（A 的 raw 线性 PSNR +2.3–2.7 dB），但被“一次普通 OptiX + 官方指标”饱和掉。
2. **纯 GS 是否真正实现更快且更好？** 更快：A4096 每图 25.6 s，N256 70.9 s，加速 2.76–2.77×，显存也更低。但没有更好：GS 宿主仅 +0.083 dB（区间跨 0、四组含负值），NeRF 宿主 −6.41 dB；未降噪 raw 也确认 N 更优。两个冻结宿主的内部帧上，判据二不成立。
3. **下一阶段唯一最值得执行的工作。** 用可见、外向的真实传输样本定位误差后，在纯 GS 上实现一个以训练图像直接监督的近灯位置×方向联合发光项，并配固定总能量的 DC 对照；NeRF 输出与查找表不得作为训练标签或部署参数。采样提议、精确 PDF 与 MIS 保持不变，不重跑 §4.75 的混合 vMF。

### 5.8.12 历史记录勘误（Round 5.8）

1. **§5.7 manifest 的 V 分母。** manifest57 把 V 写成“除以 4”，代码与全部数值实际为 `mean((e1−e2)²)/2`。除以 4 对应两种子平均图的方差估计；本轮保持代码口径，并在 §5.8.1 明示。历史数值无需重算，解释时按除以 2。
2. **build57.json 的表出处。** 该 JSON 已被预注册的 128 方向/96 位置升级重写，其内部 `table_sha16=1b5221d4dce59556` 对应 `table57_esc_b.npz`（seed 5702、7232×4096），而不是正式表 `table57.npz`（SHA256 `4e2a89cd…e7b8`）。正式渲染器 `head_render_57.py` 与 `head_mixed_light_57.install` 均从 `table57.npz` 加载；没有证据表明正式评分使用了 esc_b。build57.json 的边际/同线诊断只描述 esc_b，不能再引用为正式表的诊断。
3. **`validate57.json` 的 A 单元积分 18548.566 是脚本状态伪影。** 同参数、同种子、同变换的独立 A 单元检查（`validate57_cellsdbg.json`，512 单元）给出 1.0321e−5；主表 A/N 边际自洽性为 2.05e−12/7.67e−13。主表 `A_table`/`N_table` 归档为 float16，边际为 float64；在线渲染是 float64 shell 计算后输出 float32，因此不能把 float16 归档量化差直接当作渲染误差。
4. **§5.7 的 `per_group_rel` 不是同能量分组误差。** 它是组内 V 相对全局 V 的变化。正确的逐通道误差是 `gain×V_g/N_g−1`；用 5703 的真实分组重算，跨组误差为 5–52%（5704 一致）。增益因此不能视为稳定，本轮未重新选增益。
5. **§5.7 标定的“可见性”恒为 1.0。** 旧口径 `scene.ray_test` 未合并 SDF，实际上没有剔除任何遮挡；SDF 口径在 0104/0166 分别只剩 0.750/0.485（GS）。这解释了分组增益跨旋转的不稳定，也说明方向表的“相机条件性”部分来自探针组成而不是渲染器。
6. **0041/0054 的重新归因。** 两者不是宿主着色异常：0041 是相机直视背景穿过近灯支撑的混合像素（相机直视传输占 90–96%，椭圆内 33–40%），0054 是椭圆外亮背景（椭圆内份额 ~0），N/A 亮度比 6.5–6.9 与 13–30。它们占 A 的 ΣM 的 99.7%/99.5%，因此任何按帧平均的方差/误差讨论都必须同时给出合并 MSE 与逐帧值。
7. **A256/O256 历史记录有效。** 四帧×双种子×两宿主共 32 条重放的官方指标差为 0.0，raw rel L1 ≤9.8e−12；§5.7 的 A/O 质量记录可作为本轮的同配置证据复用（计时本轮已按统一口径重测）。


## §5.9 近灯零辐射路径与纯 GS 方向发光（基线 44b97bb）

## 0 结论摘要

**最终回答。** 旧 T 确实被原地修改（旧引用与 post 相对 L1 = 0.0，与 pre 为 0.91–0.97；常数灯 2 测试同证）。修正传输后，A=0 行占 ΣY|T⊙N| 的 31.6–38.2 %，且 99.9998–100 % 是“两命中均为暗行”；它们占 U 的 32–38 % 的真实 N 贡献，但 Z/L 干预显示零路径恢复没有稳定增益（见下）。J 对 D 和 S 都有独立的质量收益（GS J−D +1.466、J−S +0.642 dB；NeRF +1.702、+0.256 dB，均通过预注册规则 2）。按规则 3，J 在 GS 宿主通过候选门，但在 NeRF 宿主因 LPIPS 平均 +6.03e−5（严格“不升”失败，bootstrap 区间含 0）未通过，S 同理（NeRF +1.90e−4），因此**按预注册规则本轮不推荐直接进入反向传播实现及成对重训阶段**。相对 A，纯 GS 热启动约 1.026–1.043×、约 39× 快于 N；J 相对 N 在 GS 宿主 +1.806 dB（通过内部冻结视角规则 4 的单宿主侧），在 NeRF 宿主 −4.402 dB。唯一最值得继续的工作按规则 5 是分解 O→N 的剩余查询与宿主依赖（NeRF 宿主 J 仍远低于 N，且 O→N 在两宿主符号相反），不建议更高阶 SH 或全量重训。

## 1 预注册、资产与边界

* 基线 `44b97bb1d3f7fc036e64683345df04da7d635ec6`。manifest 在评分前写入
  `results/head_direction_59/manifest59.json`，冻结 32 校准帧、16 内部帧、
  四旋转组、双种子 1/1001、协议、控制项与判断规则。
* 输入哈希（`reuse59.json` 复核全部通过）：A.pt 83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163；
  GS 端点 e5a2b4be…；NeRF 端点 770c9b60…；table57 4e2a89cd…；两 eval config 哈希一致。
* 20 个封存测试视角未用于任何拟合、渲染、评分或选择，未写入任何输出（仅沿用前轮冻结入口的 datamanager 初始化；其日志缓存 180+20 列表不参与计算；所有计算只取 CALIB/FRAMES）；未重训物体、未改端点、未改 Teapot、未增加高斯、未改采样器、未搜索方向尺度。
* 新代码：`experiments/head_*59.py`；共享 shell CUDA 内核新增 `shell_forward_dir`（原 `shell_fwd`/`shell_forward` 未改），`ShellCuda` 默认关闭方向模式，缓存键含系数/轴/宽度哈希。
* `test59.py` 8/8 OK；`audit59.py` 复现 reference check OK，384 条记录，N−O GS −2.2113 dB（3/16）、NeRF +2.8319 dB（16/16），N/A 计时比 40.55×/41.07×。

## 2 旧 T 原地修改与修正传输（实测）

**旧 T 确实被原地修改。** 重放 4 帧×2 宿主首个 64 spp 波前（16,777,216 活跃样本），在调用 `evaluate_light` 前按通道独立拷贝 pre，调用后 post；旧引用 `old_ref` 与 post 相对 L1 全为 0.0（maxabs 0.0），与 pre 的相对 L1 为 0.912–0.974。常数灯 1/2 独立测试中旧引用在灯=2 时与 pre 的比值为 1.0（完全跟随 post），post 精确翻倍；pre 位不变。因此旧 JSON 的 T 含灯辐射度，旧 `sample_stats` 再乘灯会重复乘光并把 A=0 路径强制归零。

**修正闭合**：以 pre 实际 `ds.uv`、box 权重、film 每像素沉积样本数平均（不是 1/spp；沉积计数 63–65，uv 不匹配 700/16.7M，越界 9）重建原图。A/O 两宿主 4 帧 raw 全图/前景相对 L1 全部 ≤3.7e−8（≤1e−4；用 1/spp 会得到 8.7e−5–1.2e−4）；post 闭合 ≤3.6e−8（≤1e−6）；A/O pre T 逐位相等（pre T0 相同）；旧引用=post。独立常数灯 A/O pre 不变、post 精确翻倍。

**修正后 A=0 路径的真实贡献**（U=active∧object_hit∧椭圆内，保留 T=0 与 A=0）：

| host | 帧 | U | A=0 行 | Σ(T⊙N)/Σ(T⊙A) 三通道 | 亮度 Y 比 | A=0 行占 ΣY|T⊙N| | 前 1% 路径份额 TN / TA | fixable 占 ΣY|T⊙N| |
|---|---|---:|---:|---|---:|---:|---|---:|
| GS | 0004 | 1,311,710 | 504,114 | 0.9620, 1.0015, 0.9168 | 0.9869 | 35.16 % | 12.85 % / 42.06 % | 35.16 % |
| GS | 0066 | 962,324 | 375,506 | 0.9682, 0.9384, 0.9771 | 0.9491 | 35.78 % | 12.41 % / 36.32 % | 35.78 % |
| GS | 0104 | 828,929 | 364,497 | 1.1110, 0.9675, 1.0237 | 1.0179 | 38.22 % | 11.16 % / 36.55 % | 38.22 % |
| GS | 0166 | 1,423,307 | 576,128 | 0.7594, 0.6918, 0.6709 | 0.7141 | 32.93 % | 17.80 % / 42.37 % | 32.93 % |
| NeRF | 0004 | 1,297,283 | 479,475 | 0.8926, 0.9191, 0.8313 | 0.9085 | 33.09 % | 12.37 % / 34.79 % | 33.09 % |
| NeRF | 0066 | 952,678 | 350,097 | 0.9011, 0.8678, 0.8910 | 0.8791 | 34.30 % | 10.92 % / 29.75 % | 34.30 % |
| NeRF | 0104 | 816,790 | 321,592 | 1.0947, 0.9486, 1.0036 | 0.9989 | 37.32 % | 10.29 % / 31.37 % | 37.32 % |
| NeRF | 0166 | 1,418,320 | 554,106 | 0.7043, 0.6356, 0.6124 | 0.6578 | 31.58 % | 16.90 % / 37.85 % | 31.58 % |
零路径互斥分解：A=0 行中 99.9998–100 % 是“两命中均为暗行”（GS 0004 504,113/504,114，NeRF 0166 554,105/554,106），其余 0–1 行为其他；无有效近灯权重 0，无命中 0，边界 keep=0。A=0 行全部满足至少一个近灯权重 w_j>0（fixable 占比 100 %，占 ΣY|T⊙N| 32–38 %）。修正传输下 N 与 A 在 U 上总亮度接近（GS 0004 Y 比 0.9869，单通道 0.917–1.001）；A 的高亮路径更集中（前 1 % 占 42.1 %，TN 仅 12.9 %）。

## 3 校正等面积探针（实测）

* 每行 `O+tD=P_target` 最大绝对差 1.1–2.2e−16（≤1e−10）；正侧非边命中率 4 帧×2 宿主全部 1.0；旧排列同行原点索引仅 32/49,152 相同（旧 okline 通过率 2.0–4.9 %）。
* GL→MI 世界距离比 `t_gl` 中位 1.500150（=1/(2s)，与变换一致）；旧 `maxt` 为正确值的 0.6666 倍（世界距离/变换距离），正确 GL 距离与世界距离比 1.0。
* SDF 有限可见率 GS 0.996/0.945/0.734/0.514（0004/0066/0104/0166），NeRF 0.995/0.949/0.726/0.525；旧 scene 口径恒为 1.0（漏遮挡）。正半球朝向 `du>0` 100 %，但真实表面法线朝外比例 GS 0.9996/0.9785/0.8798/0.5543、NeRF 0.9996/0.9823/0.8723/0.5394，0166 明显下降。
* dΩ 加权 N/A（亮度，修正 SDF 有限口径）：GS 0.8826/0.8451/0.9784/0.6618，NeRF 0.8696/0.8077/0.9324/0.6153；旧 2048 原点口径只有 2.0–4.9 % 覆盖，得到 GS 0.951/0.798/0.597/0.221、NeRF 0.927/0.822/0.553/0.230，不能用于新灯校准。单位检查（距离×1.5 期望因子 1.50015）通过。

## 4 纯 GS D/S/J：表示、校准、拟合与锁定（实测）

* 表示固定：d 单位化后 s=tanh(−(d·f1)/0.15)、t=tanh(−(d·f2)/0.15)，B=(1±s)(1±t)/4（顺序 --,-+,+-,++）；d 由物体指向灯，发光方向 −d；轴和椭圆仅从 A 元数据重建；无尺度搜索、无新增高斯。
* 校准（32 校准帧 GS host，256 原点×3 等面积带×64 点，seed 5901）：主积分误差 D 3.66e−16、S 3.05e−12、J 1.82e−16（≤1e−5）。独立 seed 5902 能量误差最大值 D 0.272 %、S 0.264 %、J 0.299 %（≤1 %）；q 矩阵相对 L1 1.57 %（稀疏条目噪声，能量积分稳定）。内部 16 帧迁移：A 的能量相对校准 q 在各组为 1.266/1.053/0.829/0.966（GS；NeRF 1.257/1.053/0.830/0.964），q 逐组相对 L1 0.27–0.54，>3 % 组漂移标记全部为 true（能量混杂）；D 的能量比 A 0.99–1.02，S/J 0.91–1.15。
* 收敛诊断（非门限）：nband 256 独立 seeds 5911/5912 的 q 矩阵相对 L1 2.01 %（64 点 1.57 %），能量积分 A 相对差 0.35 %（64 点 0.17 %），领头误差来自每帧 256 原点的蒙特卡洛而不是角采样；未用检查集回乘任何校准因子。
* 响应块（仅训练图像直接监督）：32 帧×2 种子（2001 拟合、3001 核验），256 spp，前景/核心/环带块 fg 32/32、core 11/32、ring15 11/32（空区域零填充）；n_need 21,796–262,144（全图验证帧）。三盏测试灯（全关、常数 DC、seed 5903 非负随机方向）在 4 个验证帧的预测与原图对比：全图/前景相对 L1 最大 3.83e−6，差分相对 L1 最大 9.58e−6（≤1e−4）。响应矩阵条件数 68–75，每通道 52 个奇异值均 >1 %。
* 四折（旋转组留一）：代理目标 J < S < D < A 在全部 4 折、两种子成立；例 GS 代理 combined：fold0 A 1.100 / D 0.851 / S 0.719 / J 0.661，fold180 A 1.100 / D 0.880 / S 0.916 / J 0.812（S 在 180° 局部差于 D，但 J 仍最小）。全量拟合目标三通道均满足 J≤S≤D≤A；S 三起点秩一解目标差 <2e−11（多起点一致）；J 通道奇异值 3.55/1.68/1.17/0.80（GS 通道0）；3001 种子复拟合相对 L2 D 1.38 %、S 2.07 %、J 4.59 %。
* 系数锁定（查看任何 Z/L 评分前）：`lights.lock.json` 写入时间 2026-12-14T17:12:21Z；D coeff_key fe09687529501454…，file SHA 245b1c49…；S 851f4e90b909dee1…，7f93751b…；J 6b498afb5eaae0c8…，file SHA 19ffadb6…。每行系数范围 [0,2×max_j e_Aj]，J 在 R 通道触及上界 4463.59。
* 原生 CUDA 前向接入与核验（两宿主 results/head_direction_59/checks/kernel_checks59_{gs,nerf}.json）：
  * A 路径核 vs Torch 两命中参考 rel L1 1.19e−15（maxabs 1.4e−11）；
  * J 方向核 IDs/valid/keep 与 A 完全一致；输出 vs Torch 方向参考 rel L1 7.9e−16；方向伸缩不变性成立；fallback 下方向模型正确求值（vs Torch 0.0，vs A 2.94）；
  * 系数哈希缓存键不同且文件 SHA 匹配；A→J→A 往返 IDs 完全一致，clear 后输出逐位一致；
  * 每行四个相同系数（A-equal）还原 A：IDs 一致，raw rel L1 4.7e−17（bitwise 91.4 %），正式图像 0004 seed1 256 spp 降噪图逐位一致、PSNR/SSIM/LPIPS/MAPE 完全相同（GS 25.724878/0.9796507/0.0269660/0.1035693；NeRF 20.840639/0.9794434/0.0231728/0.1598269）；A→Aeq→A 往返 raw rel L1 1.15e−12/1.50e−12（maxabs 1.5e−8，float32 累加顺序差），降噪图 bitwise 一致，指标相同；
  * 方向核前向计时 262,144 光线：GS off 3.49 ms / on 3.86 ms（1.107×），NeRF off 6.04 ms / on 6.73 ms（1.114×）。

## 5 诊断模式 Z/L 与纯 GS 正式评分

### 5.1 正式评分（16 帧×2 种子；官方 PSNR 等）

| 宿主 | 模式 | PSNR | fg PSNR | fg MAE | SSIM | LPIPS | wall 均值 s | hot 均值 s | 峰值 MiB（口径） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GS | A256 | 30.8115 | 30.4828 | 0.02073 | 0.9830 | 0.03311 | 1.747 | 1.762 | 4780（旧口径；重测 4779） |
| GS | O256 | 32.8094 | 32.4788 | 0.01505 | 0.9831 | 0.03198 | 15.051 | 15.066 | 8555（旧口径；重测 8059） |
| GS | Z256 | 30.2551 | 29.9253 | 0.02543 | 0.9826 | 0.03418 | 13.291 | 13.306 | 7925（新口径） |
| GS | L256 | 30.2818 | 29.9824 | 0.02324 | 0.9835 | 0.03094 | 14.298 | 14.313 | 8051（新口径） |
| GS | D256 | 30.9379 | 30.6102 | 0.02038 | 0.9816 | 0.03394 | 1.793 | 1.807 | 4844（新口径） |
| GS | S256 | 31.7620 | 31.4362 | 0.01789 | 0.9825 | 0.03309 | 1.793 | 1.808 | 4844（新口径） |
| GS | J256 | 32.4038 | 32.0613 | 0.01646 | 0.9826 | 0.03289 | 1.794 | 1.809 | 4844（新口径） |
| GS | N256 | 30.5981 | 30.5033 | 0.02262 | 0.9761 | 0.03831 | 70.834 | 70.849 | 6832（旧口径） |
| NeRF | A256 | 29.4595 | 29.0604 | 0.02997 | 0.9836 | 0.02720 | 1.726 | 1.741 | 4780（旧口径；重测 4779） |
| NeRF | O256 | 32.9075 | 32.4148 | 0.01611 | 0.9836 | 0.02667 | 14.972 | 14.986 | 7325（旧口径；重测 6735） |
| NeRF | Z256 | 28.8086 | 28.4321 | 0.03343 | 0.9826 | 0.02803 | 12.979 | 12.993 | 6645（新口径） |
| NeRF | L256 | 31.0361 | 30.5696 | 0.02173 | 0.9846 | 0.02567 | 14.388 | 14.403 | 6851（新口径） |
| NeRF | D256 | 29.6358 | 29.2343 | 0.02912 | 0.9821 | 0.02831 | 1.800 | 1.815 | 4844（新口径） |
| NeRF | S256 | 31.0817 | 30.6307 | 0.02265 | 0.9830 | 0.02739 | 1.798 | 1.813 | 4844（新口径） |
| NeRF | J256 | 31.3379 | 30.8863 | 0.02203 | 0.9832 | 0.02726 | 1.799 | 1.814 | 4844（新口径） |
| NeRF | N256 | 35.7394 | 35.5566 | 0.01086 | 0.9801 | 0.02815 | 70.891 | 70.905 | 5667（旧口径） |

新增 320 条正式记录（Z/L/D/S/J ×2 宿主 ×16 帧 ×2 种子），复用旧 A/O/N 192 条；复用通过四帧×两种子重放（A/O 指标差 0.0，raw rel L1 5.1–8.2e−12，降噪 0.0）及完整 N 绑定（两宿主 env=direct maxabs 0.0、subset 0.0、旧日志字段一致）。纯 GS A/D/S/J 进程内 NeRF 查询总数全部为 0；Z/L 仅按分区查询。Warmup 记录见 `warmup59.json`（纯 GS 2.0–2.1 s，Z/L 17–19 s，A 5.9–6.1 s 首次加载，其中含一次预热渲染）。

### 5.2 四个简单效应与交互（Z/L 干预，官方 PSNR，dB）

| host | Z−A | L−A | O−L | O−Z | 零路径均值 [(Z−A)+(O−L)]/2 | 有灯路径均值 [(L−A)+(O−Z)]/2 | 交互 O−Z−L+A | Z−L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GS | −0.5564 [−1.023,−0.103] | −0.5297 [−1.347,+0.238] | +2.5276 [+1.369,+3.774] | +2.5544 [+1.053,+4.055] | +0.9856 [+0.492,+1.485] | +1.0123 [+0.099,+1.947] | +3.0840 [+1.610,+4.670] | −0.0268 |
| NeRF | −0.6509 [−0.939,−0.357] | +1.5766 [+0.539,+2.669] | +1.8714 [+0.776,+3.112] | +4.0989 [+2.597,+5.550] | +0.6102 [+0.108,+1.195] | +2.8378 [+1.698,+3.941] | +2.5223 [+1.269,+3.892] | −2.2275 |

零路径边际均值与有灯边际均值之和等于 O−A；两宿主四简单效应符号明确，交互项大。Z/L 的分区与同种子同路径一致性已通过：两宿主 4 帧 pre T 逐位相等、active 相等、逐行 A+O=Z+L maxabs 0.0、raw 全图/前景相对 L1 ≤3.15e−8（≤1e−4）、Z/L 查询数分别等于 U_zero/U_nonzero 且等于 O 的对应分区（`zlcheck59_{gs,nerf}.json`）。Z 的 U_zero 行数与传输 A=0 行数逐帧完全一致（如 0004 GS 504,114）。

### 5.3 L20 核心/环带（先平均两种子 raw 后线性 Y MSE，8 个非空帧）

| host | 模式 | core / A | ring15 / A | ring5 / A | 0128 core MSE | 0128 ring15 MSE |
|---|---|---:|---:|---:|---:|---:|
| 两宿主相同 | A/O/Z/L | 1.000 | 1.000 | 1.000 | 840,225.9 | 42,809.2 |
| 两宿主 | D256 | 0.729 | 1.157 | 0.9735 | 306,594.8 | 32,081.5 |
| 两宿主 | S256 | 0.826 | 0.702 | 0.576 | 310,294.8 | 23,585.0 |
| 两宿主 | J256 | 0.601 | 0.230 | 0.212 | 248,652.8 | 6,387.0 |
| 两宿主 | N256 | 0.164 | 0.0095 | 0.0086 | 152,104.5 | 4.90 |

A=583,222.2（core）、11,234.0（ring15）。O/Z/L 只在椭圆内且物体命中路径替换为 N，故不影响非前景 L20 背景/灯区（比值恰为 1）；D/S/J 改变直视背景上的近灯发光，因而改变 L20。0128 逐帧单列如上（未删除；0041/0054 亦全部保留在均值内）。D 的 ring15 1.157× 超过 1.02 门限；S/J 通过。

### 5.4 时间与显存

| host | D/S/J wall 均值 | D/S/J hot 均值 | hot/A | N_hot/D-S-J | Z hot | L hot | O hot | N hot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GS | 1.793–1.794 s | 1.807–1.809 s | 1.026–1.027× | 39.16–39.21× | 13.306 s | 14.313 s | 15.066 s | 70.849 s |
| NeRF | 1.798–1.800 s | 1.813–1.815 s | 1.042–1.043× | 39.07–39.10× | 12.993 s | 14.403 s | 14.986 s | 70.905 s |

纯 GS 峰值 4844 MiB（A 重测 4779 MiB，+65 MiB）；N/Z/L/O 因加载 NeRF pipeline 峰值 5667–8555 MiB（旧 A/O/N 记录为旧口径；本轮 fresh 重测 A=4779、O=8059/6735；新口径 peak_full 与新峰值均记录在 JSON）。方向核前向计时 262,144 光线增加约 10.7 %（GS 3.49→3.86 ms、NeRF 6.04→6.73 ms）。

### 5.5 预注册决策（规则锁定，不事后调整）

| 决策 | 结果 | 关键证据 |
|---|---|---|
| 1 零路径证据 | **两宿主均 FAIL** | zero_marginal +0.986/+0.610，CI 下界 >0，双种子正，O−L>0；但 Z−A = −0.556/−0.651 为负，不满足“Z−A 与 O−L 都为正” |
| 2 联合项独立价值 | **两宿主 PASS** | J−D GS +1.466 [0.787,2.148]、NeRF +1.702 [1.028,2.385]，J−S GS +0.642 [0.409,0.874]、NeRF +0.256 [0.071,0.446]；双种子正、≥3/4 组正（GS J−S 4/4、NeRF J−S 3/4） |
| 3 纯 GS 候选（每灯 vs A） | **两宿主均无灯通过** | D：PSNR +0.126/+0.176<+0.20、LPIPS 升、ring15 1.157×；S：GS 通过、NeRF LPIPS +1.90e−4；J：GS 通过、NeRF LPIPS +6.03e−5。三灯积分/时间/MAE/PSNR/L20 其余项均过（J L20 0.60/0.23，热比 1.03–1.04×，39× faster N） |
| 4 完整替代 vs N | **两宿主均无灯通过**（J 仅 GS 单宿主 pass） | GS J−N +1.806 [0.814,2.828]、D +0.340、S +1.164、A +0.213；NeRF A−N −6.280、D −6.104、S −4.658、J −4.402。J−O：GS −0.406 [−0.933,+0.081]，NeRF −1.570 [−2.358,−0.767] |
| 5 零路径占比 | 已量化 | 两宿主 A=0 行占 ΣY|T⊙N| 31.6–38.2 %；A=0 中 w_j 全零 0 %、仅暗行有效 99.9994–99.9999 %（GS 1,820,244/1,820,245，NeRF 1,705,269/1,705,270）、活跃行有效 5.5–5.9e−7（各 1 行）；fixable（至少一个 w_j>0）100 %；四帧合计 U 4,526,270/4,485,071 |

统计诊断边界：上述 bootstrap 固定 seed 59、按四组内 4 帧重采样 10,000 次，区间只描述 16 内部帧；J/S 的 NeRF LPIPS 点估计 +6.0e−5/+1.9e−4 虽 bootstrap 区间含 0，但预注册阈值是均值 ≤0，故严格判为升高。响应矩阵条件数 68–75、52 奇异值全部 >1 %；四折代理 J<S<D<A 全部成立；S 秩一三起点一致；独立 seed 5902 的能量误差 ≤0.30 %（q 矩阵 rel L1 1.57 %，高采样诊断 2.01 %）。内部组能量漂移 >3 %（A 的组能量比 1.27/1.05/0.83/0.97）全部标记为能量混杂。

## 6 交付物与复现

见 `SUMMARY.md`、`manifest59.json`、`rerun_commands.md`、`eval/`、`scores59.json`、`scores59_split.json`、`summary59.json`、`fig_psnr59.png`、`fig_contrasts59.png`、`transport59_*.json`、`probes59_*.json`、`zlcheck59_*.json`、`calib59.json`、`fit/fit59.json`、`lights.lock.json`、`lights/{D,S,J}.npz`、`checks/kernel_checks59_*.json`、`reuse59.json`、`warmup59.json`、`native/witness59_*.npz`。大数组 blocks59.npz 与 eval lin npz 留本地（不提交）。

## 7 实测 / 统计诊断 / 机制假设 分栏

**实测**：旧 T 原地修改（old=post，pre≠post；常数灯双倍测试）；修正闭合 raw 全/前景 rel L1 ≤3.7e−8、post ≤3.6e−8；探针几何误差 ≤2.2e−16、非边正侧命中率 100 %；校准主积分误差 ≤3.1e−12、独立能量误差 ≤0.30 %；D/S/J 每行响应测试灯（关、DC、随机）最大差分相对 L1 9.58e−6；锁定三灯；方向核 A/J/fallback/往返/A-equal 全部数值验证；Z/L pre 逐位相等、A+O=Z+L 逐行 maxabs 0.0、raw 闭合 ≤3.15e−8、分区计数完全相等；432 条正式记录（含复用 192 条；新增 320 条）协议检查通过；A/O/N 复用 4 帧×两种子指标差 0.0、raw rel L1 ≤8.2e−12、N 绑定两宿主 0/0；纯 GS 进程内 NeRF 查询 0；速度/显存表如上。

**统计诊断**：规则 2 两宿主通过（J 对 D、S 的增益 CI 下界 >0、双种子正、组正数达标）；规则 1 两宿主因 Z−A<0 失败（零路径均值虽正但交互项 +3.08/+2.52 dB，说明指标层面强非可加）；规则 3/4 均无灯在两宿主同时通过；J 在 GS 宿主通过规则 3 和规则 4 单宿主侧（vs N +1.806 dB，39× 快），NeRF 宿主 J−N −4.402 dB，J−O −1.570 dB；四折代理排序一致、S 多起点差异 <2e−11、J 复拟合 L2 4.59 %；J 系数三通道均触及 2×max_j e_Aj 上界，S/J 内部组能量相对 A 漂移 0.91–1.15，D 0.99–1.02；Bootstrap 区间只覆盖 16 内部帧。

**机制假设（不是实测证明）**：S 的共享方向剖面已获得大部分 PSNR 收益（GS +0.95、NeRF +1.62 dB），而每行独立 J 再增加 +0.64/+0.26 dB，说明近灯方向响应不是单一行共享剖面能完全表示；但 J 的能量受探针积分约束而非全空间功率守恒，内部组能量漂移提示部分收益可能来自组间能量重分配。Z 单独替换 A=0 路径反而变差、而 O 整体替换大幅改善且交互项大，说明 A 与 N 的亮/暗行贡献在图像指标上强耦合，不能用“点亮零路径”解释 O 的收益。J 接近 GS 宿主的 O 但 NeRF 宿主仍远低于 O/N，提示剩余差距主要来自 O→N 的查询覆盖与宿主依赖，而非当前 52 维方向参数化本身。

## 8 未通过项与证据

1. **规则 1 未通过**：两宿主 Z−A 为负（−0.556/−0.651 dB；CI 均不含 0），虽 zero_marginal 为正、O−L 为正，但预注册要求 Z−A 与 O−L 同正；同时交互项 +3.084/+2.522 dB 远大于两个边际均值。
2. **规则 3 无灯在两宿主通过**：D PSNR 增益不足（+0.126/+0.176 < +0.20）且 LPIPS 升、L20 ring15 1.157×；S/J 在 GS 宿主全部通过，但 NeRF 宿主 LPIPS 均值分别 +1.895e−4 与 +6.03e−5（阈值 ≤0）。
3. **规则 4 无灯在两宿主通过**：NeRF 宿主 A/D/S/J−N 均大幅为负（−6.280/−6.104/−4.658/−4.402 dB）；仅 GS 宿主 J vs N +1.806 dB 通过单宿主侧。
4. **独立校准 q 矩阵误差**：seed 5902 vs 5901 的 q 矩阵 rel L1 1.57 %（>1 %），nband 256 独立种子诊断 2.01 %（能量积分 A 差异 0.17 % 与 0.35 %，独立能量误差 ≤0.30 % 达标）；未使用检查集回乘，原因是每帧 256 原点的稀疏采样噪声。
5. **内部组能量混杂**：A 的内部组能量相对校准 q 为 1.266/1.053/0.829/0.966（GS），>3 % 标记四组全 true；S/J 相对 A 的能量比 0.91–1.15。
6. **J 系数上界**：J 的 R/G/B 最大系数均达到 2×max_j e_Aj 上界（4463.59/4452.70/2224.78 三通道 row_max 分别等于对应 cap），存在外推/过拟合风险，且 NeRF LPIPS 微升阻断规则 3。
7. **旧峰值口径差**：旧 A/O/N JSON 的 peak_mib 为旧口径且与一次进程状态相关（O GS 8554.5 旧 vs 新 fresh 重测 8058.5；NeRF 7325.3 vs 6734.5）；本轮新记录与 A 重测用新口径 peak_full_mib（新旧 JSON 字段完整保留）。
8. **A-equal 路径 raw 非逐位**：A→Aeq→A 的 raw rel L1 1.15e−12/1.50e−12（maxabs 1.5e−8，float32 累加顺序差；bitwise 98–99.998 %），但降噪图逐位一致、正式四项指标完全一致，IDs/valid/keep 完全一致。

## 9 下一步唯一最值得继续的工作

按预注册规则 5 的触发条件：J 在 GS 宿主已接近 O（J−O −0.406 dB，CI [−0.933,+0.081] 跨 0；相对 A +1.592 dB 且通过 GS 侧候选门），但在 NeRF 宿主仍显著低于 O（−1.570 dB）和 N（−4.402 dB），且 O−N 在两宿主符号相反（GS +2.211 dB、NeRF −2.832 dB），完整替代与 LPIPS 门槛均未过。因此唯一优先工作是**分解 O→N 的剩余查询覆盖与宿主依赖**（尤其 NeRF 宿主上 O 相比 N 还缺哪些查询/路径、为何 GS 宿主 O>N 而 NeRF 宿主 N>O），而不是扩展更高阶 SH、改采样器或全量重训。J 的独立收益只在规则 2 通过、规则 3 被 NeRF LPIPS 6.0e−5 阻断，可在后续单独诊断该 LPIPS 差异，但本轮不越过锁定规则推荐方向 VJP/成对重训。

## 10 资产哈希与封存视角复核

* A.pt、两端点 checkpoint、两 eval_config、table57 的 SHA256 已在 `manifest59.json`
  写明，并由 `head_reuse59.py` 重算全部 `ok`；旧 A256/O256/N256 JSON、lin npz 与
  §5.8 逐文件哈希一致后复制到 `eval/`。
* 封存 20 视角：本轮所有脚本只使用 `audit59.CALIB`（32 帧）与 `audit59.FRAMES`
  （16 帧）；未将测试集 split 用于任何拟合、渲染、评分、掩码或输出。冻结入口沿用前轮
  的 datamanager 初始化（日志会列出 split 缓存，但所有取图、评分和渲染均经 train cache/固定帧列表）；
  数据目录中 200 张 EXR 的修改时间保持在 2026-11-07，未生成任何测试视角输出。

## §5.10 椭圆外查询的宿主分解与纯 GS 匹配对照 Q（2026-12-15，基线 03780d9）

### 0 结论摘要（先答七问）

**实测与配对分解（16 内部帧 × 2 种子，官方 PSNR；括号为配对 bootstrap 95% 区间，精确经验区间见 JSON/表）。** 本轮在冻结的两宿主（step-2319 GS / NeRF）上补齐 M/ME/MC/JE/JC/JEC/Q 七模式正式评分（448 张新图；A/O/N/D/S/J 经重放核对后复用），完成 8 帧×2 宿主×64 spp 单批闭合探针、三类故意错误拒绝测试、以及 4 帧×2 宿主×6 混合模式的无缓存对照验证。

1. **椭圆外物体光 E 与相机直视 C 各解释多少宿主差异？** M 系（起点 A）中，H(E_M)=**+4.297 dB**（[+3.209,+5.425]，精确 [3.210,5.409]；16/16 帧为正，4/4 组为正），H(C_M)=**+0.758 dB**（[−0.183,+1.745]；不显著），H(E_M−C_M)=+3.539（[+1.891,+5.048]），H(Int_M)=+0.472（[+0.153,+0.834]，绝对值 <0.50）。N−O 的 +5.043 dB 中 H(E_M) 占 **85.2%**、H(C_M) 占 15.0%、H(M−O)=−0.012 dB；两种替换顺序（E0/C1、E1/C0）同为正，无符号翻转，不触发条件规则。规则 1 判定 **outside_object_dominant**。
2. **该结论在当前最优纯 GS 光 J 上是否成立？** 成立。J 系 H(E_J)=**+3.145 dB**（[+2.475,+3.846]，16/16 帧正，4/4 组正），H(C_J)=**+0.732 dB**（[−0.195,+1.683]），H(E_J−C_J)=+2.413（[+1.287,+3.505]），H(Int_J)=+0.345（[+0.105,+0.626] <0.50），同样判定 **outside_object_dominant**。这是各自起点的条件效果：外区 A 与 J 实测逐行相同（除 nerf 0104 一条恰在边界的射线因 float32 GPU 坐标/float64 参考判 inside 不同出现 1/159,335 行非零外，A_vs_J=0）；M 系与 J 系起点不同。
3. **NeRF 宿主 N−J 的 4.402 dB 中，剩余多少来自椭圆内部？** N−J 的 NeRF 宿主均值为 **+4.4015 dB**（[+3.376,+5.402]）。其中外区物体 E_J=+1.612 dB、外区相机 C_J=+1.362 dB（外区合计 JEC−J=+2.974 dB [+2.314,+3.668]）；把所有外区都替换为 N 后仍余 **N−JEC=+1.4277 dB**（[+0.539,+2.286]，11/16 帧正）来自椭圆内部，占 N−J 的 **32.4%**。GS 宿主 N−J=−1.806、N−JEC=−0.902；两宿主外区效应方向相反（E_J GS −1.533 vs NeRF +1.612）。
4. **Q 在严格分组能量匹配后是否仍优于 S 和 D？** 仅部分通过，整体 **失败**。Q−D 在两宿主均显著为正：GS **+1.030**（[+0.518,+1.556]）、NeRF **+1.196**（[+0.657,+1.759]）。Q−S 在 GS 为 +0.205（[+0.036,+0.373]，12/16 帧、3/4 组正），在 NeRF 为 **−0.250**（[−0.435,−0.080]，4/16 帧、1/4 组正）。规则 3 要求 Q−S 与 Q−D 在两宿主同时达标，故失败。主分组积分误差 3.8e−16（相对）；独立响应种子的同总体积分误差 0.239%（组）/0.268%（全局）。但内部 16 帧迁移在 0° 与 270° 组两宿主多通道 Q/S 相对差 >3%（GS 0° 4.78/4.25/4.62%，270° 5.13/3.99/4.99%；NeRF 0° 4.71/4.22/4.58%，270° 5.45/4.31/5.28%），按预注册口径只能声称“训练校准集匹配”。Q 仍显著不如 J（Q−J GS −0.436、NeRF −0.506）。
5. **Q 能否通过 §5.9 的全部纯 GS 候选门槛？** **不能。** 通过项：两宿主 Q−A 为 **+1.156**（[+0.614,+1.710]）与 **+1.372**（[+0.825,+1.947]），双种子正、各组 ≥−0.10、前景 MAE 下降（−0.00326/−0.00581），L20 core/ring15 为 A 的 0.579–0.580/0.2685，积分/核函数/方向键绑定通过，热启动 Q/A 为 1.007×/1.029×（≤1.25），N/Q=38.96×/38.99×（≥1.5），Q−A 的 L20、积分、核函数、绑定与时间检查均通过。**失败项：** 平均 LPIPS 相对 A 上升（GS +0.000143、NeRF +0.000414，180° 组 +0.001452/+0.001038），不满足“平均 LPIPS 不升”；且规则 3 Q−S 在 NeRF 未过。按旧规则 4 对完整 N 另行裁定：GS Q−N +1.369 dB 但 270° 组 −0.689 dB（<−0.10）失败；NeRF Q−N −4.908 dB、0/16 帧正失败。按规则 5，本轮不进入方向 VJP，也不改变默认入口。
6. **180° 的 LPIPS 退化是否解决？** **没有。** 原 §5.9 数字原样保留：J−A 在 NeRF 的 180° 组为 +0.001205（LPIPS 单位，正=更差），GS 为 +0.001685；J−A 种子值 +0.000231/−0.000111（NeRF），−0.000116/−0.000329（GS）保持。Q 未解决：Q−A 的 180° 组 GS +0.001452、NeRF +0.001038；Q−S 的 180° 组 GS +0.000186、NeRF +0.000195。没有纯 GS 灯消除 180° LPIPS 退化。
7. **下一阶段唯一优先方向（规则 2）。** 两宿主 E_J 方向相反：NeRF **+1.612**（95% CI 下界 1.092>0），GS **−1.533**，**禁止将任一宿主的 NeRF 光当作共同最优目标**。探针 8 帧汇总中 |T⊙(N−J)| 的亮度绝对量：真实近灯命中（near_hit）占 **57.5%**，仅壳命中（shell_only）占 **42.5%**（GS 10.45M vs 7.72M；NeRF 10.46M vs 7.76M），不是 shell 主导。因此下一步定为：**不进入固定近灯 shell 拟合；先在真实近灯命中（outside 椭圆外 near_hit 多数）上按能量与线性 SSE 定位 E_J，不得把 NeRF 光当共享目标**。当前仍无共同赢家；不改变默认入口/不做方向 VJP。
**证据分级。** 上述 1–6 数值为冻结协议实测或配对统计诊断；未使用 N 输出作为纯 GS 训练标签，未按内部评分调参，未访问 20 个封存视角，未重训物体、未改原光源/checkpoint、未增加 SH 阶、未实现方向 VJP。机制解释（宿主依赖的条件效果及材质/几何成因）仅作为假设，未完成分离控制。

### 1 预注册、资产与边界

* 基线提交 `03780d97e777241a59090085b570a53379803486`。`plan510.json` 在任何新拟合/正式评分前冻结 75 项输入哈希、协议、模式表、复用/闭合门、Q 拟合门与规则 1–5。
* 用户指令及附录原样保存：`Head_5_10/RUN_5_10.md`、`Head_5_10/q510.py`、`Head_5_10/check510.cjs`；`q510.py` smoke OK；`node Head_5_10/check510.cjs test` → OK；`check510.cjs audit` 输出 n=512/tests=512，exit 0。
* 75 项注册输入（原始 A/pt、GS/NeRF step-2319 端点、table57、eval 配置、旧正式结果与原型文件）哈希核对：`manifest510.json` 中 changed=[]、missing=[]；20 个封存测试视角未访问（仅使用 32 校准帧与 16 内部帧；未读取测试 split 图像；未写入测试目录）。
* 未修改 Teapot、采样器、高斯数、原始光源或正式 checkpoint；新增代码仅在 `experiments/head_*510.py` 与 `Head_5_10/`。
### 2 复算与协议审计

* `audit510.json` 独立复算 §5.9 的 512 条评分记录与逐帧配对：n=512,tests=512,exit 0；关键配对复算 J−S GS +0.641713 / NeRF +0.256184，O−J +0.405671/+1.569598，M−O +0.057911/+0.046139，N−M −2.269243/+2.785766，N−O −2.211333/+2.831905，N−J −1.805662/+4.401503。
* §5.7 与 §5.9/§5.10 协议审计（`crossround510.json`）：A、O 在 16 帧×2 种子上的六项官方指标（psnr、fg_srgb_psnr、fg_srgb_psnr_raw、fg_srgb_mae、ssim、lpips）逐帧最大绝对差均为 **0.0**；§5.7 旧记录缺 filter/power_of_two/primal_spp_mult/denoise/eval_use_mask 五字段。旧 §5.7 M 与重测 M256 的 PSNR 最大差 1.62e−4 dB（GS）/3.40e−4 dB（NeRF），均值差 −3.7e−6/−9.7e−6 dB；旧 M 仅作数值参考，正式记录使用本轮 M256。
* 复用旧 A/O/N/D/S/J 的 12 组合 ×2 宿主 ×4 帧 ×seed1 原样重放（`reuse510.json`）：raw 相对 L1 4.94e−12–6.20e−11，降噪相对 L1 ≤1e−11，PSNR/LPIPS 差 0.0；旧标签 gs/mix57/full/dir*→A/O/N/D/S/J 记为显式别名；128 个旧 JSON 与 npz 逐字节复制入 `eval/`。
* 新正式评分 7 模式×2 宿主×16 帧×2 种子=**448 张**（512²、box、256 spp=4×64、`power_of_two=False`、`primal_spp_mult=1`、普通 OptiX 降噪、`eval_use_mask=True`、克隆 batch、官方指标）；GS 纯模式 A/D/S/J/Q 的 N 查询数逐条为 0；Q 纯直接路径用 `--no-fp`，其分区指纹由 8 帧探针独立核对。
### 3 纯 GS Q：拟合、锁定与方向核测试

* 拟合设计：沿用 §5.9 的 13×4×3 逐高斯方向模型、tanh 方向核、宽度 0.15、cap=2.0、正则/区域权重；唯一新增约束是每个训练旋转组每 RGB 通道的探针积分等于固定 S 的组积分；不使用 N 输出、不使用检查帧调参。输入仅为 `blocks59` 训练图像响应块与 `calib59` 的固定探针（种子 5901 主拟合；5902 独立总体；2001/3001 响应种子，3001 仅稳定性报告）。
* 主拟合与独立集：`q510.py` 锁定候选块 q 与 5901 唯一解吻合；主组 Q/S 相对差最大 3.78e−16（门限 ≤1e−5），主全局 Q/A 3.13e−14/3.14e−13/3.05e−12；独立 5902 全局 Q/A 0.268%/0.203%/0.230%，逐组 Q/S 最大 0.239%（≤1%）；稀疏 q 矩阵 5901 vs 5902 相对 L1 6.205%（单列筛选噪声，积分目标才稳定）。全目标 J<Q<S 三通道：ch0 −4.9934 < −4.9537 < −4.7121；ch1 −4.5641 < −4.5291 < −4.2628；ch2 −4.9751 < −4.9311 < −4.6979；条件数 15.09–15.27；零系数 64/156，触顶 2；通道上限 4463.59/4452.70/2224.78；响应种子 3001 复拟合 Q/S/J 系数相对 L2 5.13%/2.07%/4.59%，仅稳定性报告。
* 四折留一旋转组验证（24 训练帧重拟合 S/J/Q；每个 val 组 8 帧，两个响应种子）：
| 留出组 | val_group | 响应种子 | A | D | S | J | Q |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | 0 | 2001 | 1.1000 | 0.8508 | 0.7185 | 0.6614 | 0.6638 |
| 0 | 0 | 3001 | 1.1000 | 0.8590 | 0.7288 | 0.6712 | 0.6738 |
| 90 | 90 | 2001 | 1.1000 | 0.8735 | 0.6947 | 0.6423 | 0.6797 |
| 90 | 90 | 3001 | 1.1000 | 0.9036 | 0.7121 | 0.6565 | 0.6969 |
| 180 | 180 | 2001 | 1.1000 | 0.8802 | 0.9161 | 0.8123 | 0.8074 |
| 180 | 180 | 3001 | 1.1000 | 0.8849 | 0.9266 | 0.8185 | 0.8140 |
| 270 | 270 | 2001 | 1.1000 | 0.7225 | 0.7131 | 0.6771 | 0.6788 |
| 270 | 270 | 3001 | 1.1000 | 0.7332 | 0.7251 | 0.6912 | 0.6918 |
  训练约束最大相对残差 5.71e−16。验证损失逐折观察（2001/3001 两种子一致）：四折中 Q 均低于 S；与 J 相比，折 180 的 Q 更低（即更好，例如 0.8074 vs 0.8123），折 270 略高（0.6788 vs 0.6771），折 0/90 高于 J（0.6638 vs 0.6614；0.6797 vs 0.6423）。因此留一验证下 Q 并非始终优于 S/J。
* 内部 16 帧迁移 Q/S 逐通道相对差：GS 组 0/90/180/270 = [4.78,4.25,4.62]/[1.08,1.33,0.93]/[2.45,2.30,2.22]/[5.13,3.99,4.99]%；NeRF = [4.71,4.22,4.58]/[1.08,1.27,0.98]/[2.60,2.42,2.38]/[5.45,4.31,5.28]%；0°与270°两宿主均多通道 >3%，按预注册只允许校准集匹配结论。
* 系数与文件先于任何新正式评分锁定：`lights510.lock.json` 时间 2026-12-15T03:23:13Z；`lights/Q.npz` SHA256 `eb99d490c5add5e230cf96c397ac9ec8fe425a2506d07f5e4b2e0ac62a67010e`；Q 系数键 `fd2be4b4df023ab30148218d873e58433669412a7357adbf6e049531fe5bb742`，14 个部署脚本 SHA 核对全部匹配（`all_scripts_match=true`）。
* 方向核数值/回归测试（`checks/kernel_checks510_{gs,nerf}.json`，两宿主 `all_numeric_pass=true`）：Q 安装键/文件与锁匹配；前向 vs 参考 rel L1 1.18e−15，Q vs 参考 1.01e−15；ids/valid/keep/fallback 与 A 相同；Q 系数用在 J 核 vs J 系数用在 Q 核相对差 0.190；方向归一化 1.00e−15；fallback 相对参考 0.0、相对 A 0.911；常数 A 还原 rel L1 4.68e−17；clear 往返逐位一致；缓存键区分 Q/J/Aeq/alt；空命中 0/65,536 且空输入形状通过；相切：r<1 inside=True，r>1 False，r==1(t=0)/背面/平行 False；边界与平行有限且 ids/keep 与 A 相同；原生 0004 64spp A vs A-equal raw rel L1 2.07e−12（maxabs 2.98e−8，1 ULP 级，非逐位）。
### 4 闭合探针、拒绝测试、缓存等价

* 探针：8 帧×2 宿主×seed1×64spp 单批原生渲染，10 模式（A,J,Q,N,M,ME,MC,JE,JC,JEC）逐帧保存完整指纹、film、四区计数、光源行和线性闭合。全部模式在同一宿主/帧的压缩活跃序列、p/wi/valid、mapping、strategy、pre-T、gw、camera、W、scale、film 逐字段一致（指纹一致性 True）；三处故意错误全部被抓到（`reject510.json`: shuffled indices → active index desync；wrong direction key → mismatch；tampered N cache camera_idx → cache fingerprint mismatch；all_raised=True）。
* 四区每批压缩行数（active=16,777,216，M 模式，其余模式同）：
| 帧 | GS in_obj | GS in_cam | GS out_E | GS out_C | NeRF in_obj | NeRF in_cam | NeRF out_E | NeRF out_C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0004 | 1,311,710 | 0 | 1,660,404 | 13,805,102 | 1,297,283 | 0 | 1,653,741 | 13,826,192 |
| 0104 | 828,929 | 0 | 1,161,497 | 14,786,790 | 816,791 | 0 | 1,159,420 | 14,801,005 |
| 0128 | 2,602,872 | 7,428 | 3,502,632 | 10,664,284 | 2,612,446 | 7,428 | 3,470,812 | 10,686,530 |
| 0166 | 1,423,307 | 0 | 1,764,525 | 13,589,384 | 1,418,320 | 0 | 1,764,153 | 13,594,743 |
| 0041 | 780,460 | 5,442 | 1,037,087 | 14,954,227 | 771,746 | 5,518 | 1,031,402 | 14,968,550 |
| 0054 | 1,332,804 | 7,562 | 2,010,551 | 13,426,299 | 1,328,960 | 7,563 | 1,993,152 | 13,447,541 |
| 0116 | 1,244,457 | 18,818 | 1,945,473 | 13,568,468 | 1,230,677 | 18,818 | 1,937,231 | 13,590,490 |
| 0078 | 1,095,609 | 6,585 | 1,436,491 | 14,238,531 | 1,097,047 | 6,585 | 1,438,914 | 14,234,670 |
* 原生闭合（16 个 host-frame 最大相对 L1）：raw 恒等式 M+N=ME+MC 全图 3.03e−10（GS）/3.28e−10（NeRF）、前景 2.33e−9/7.15e−9；J+JEC=JE+JC 全图 6.19e−10/1.44e−10、前景 3.09e−9/1.88e−9；film 重建全图 3.42e−8/3.39e−8、前景 3.71e−8/3.65e−8（若误用 1/spp 归一化会出现 ~8.8e−5 误差；按逐像素实际样本数归一化后闭合）；光源行 rel L1 0.0；N 子集=全 N rows maxabs 0.0；原始图像级闭合 max full 2.25e−7/2.24e−7、fg 3.01e−7/3.12e−7。
* 坐标精度诊断：HL 坐标 float32 GPU 与 float64 参考 P 最大差 3.97e−8、D 最大差 2.98e−8；仅 nerf 0104 一条椭圆边界射线参考判 outside 而 GPU 判 inside（`p_agree_inside` 该帧 False，其余 15 帧 True）。全部内部原生闭合检查（指纹、film、路由、分区、source-row、图像闭合）在 16/16 host-frame 通过；不得把该边界分类诊断当作闭合失败。外区 A vs J 因此在 nerf 0104 有 1/159,335 行非零（其余外区逐位相同），GS 全部外区逐行 0。
* 探针子类汇总（8 帧，亮度 Y 的 RGB 绝对和按 |T⊙...| 求和）：
| 子类 | GS 行数 | GS absY(N−A) | GS absY(N−J) | GS near/shell | NeRF 行数 | NeRF absY(N−A) | NeRF absY(N−J) | NeRF near/shell |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| in_obj | 10,620,148 | 985,021 | 519,384 | 10,620,148/0 | 10,573,269 | 1,011,326 | 523,527 | 10,573,269/0 |
| in_cam | 45,835 | 23,961,783 | 15,460,249 | 45,835/0 | 45,912 | 23,981,980 | 15,594,220 | 45,912/0 |
| out_fwd_r_gt1 / near_hit | 1,960,393 | 10,447,585 | 10,447,585 | 1,960,393/80,061 | 1,928,597 | 10,463,832 | 10,463,831 | 1,928,597/85,175 |
| out_fwd_r_gt1 / shell_only_hit | 78,360,125 | 6,996,441 | 6,996,441 | 0/78,360,125 | 78,279,832 | 7,042,794 | 7,042,794 | 0/78,279,832 |
| out_rest / shell_only_hit | 43,231,227 | 719,945 | 719,945 | 0/43,231,227 | 43,390,118 | 714,255 | 714,255 | 0/43,390,118 |
| out_fwd_r_gt1 / no_valid_hit | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0/0 |
| out_rest / near_hit | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0/0 |
  注：每个模式的 keep_false_near_rows 全落在 near_hit（GS 1,960,393；NeRF 1,928,597），fallback 0，no_valid_hit 0；按 N−J 的 out_near/out_shell_only 绝对 Y 和计，GS 为 10,447,585/7,716,387、NeRF 为 10,463,831/7,757,048，shell 份额 42.48%/42.57%，均值 42.53%（near_hit 份额 57.47%），故规则 2 的“非 shell 主导”判据成立。
* 无缓存对照验证（`validation510.json`，4 帧 0004/0104/0128/0166×seed1×6 混合模式×2 宿主，正式缓存 vs `--nocache` 原生重跑）：全部 12 组 `all_ok=true`；最大 raw 相对 L1 3.174e-11、raw maxabs 4.768e-07、den 相对 L1 4.795e-05、PSNR 差 6.294e-05 dB、LPIPS 差 2.274e-06；源行数、区域、指纹逐字段相等。缓存计时只属于实验吞吐，不用于部署或相对 N 的加速声明。
### 5 正式评分与宿主差分解

官方指标（16 帧等权均值，先平均两种子）：
| 宿主 | 模式 | PSNR | fg PSNR | fg PSNR raw | fg MAE | SSIM | LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|
| GS | A | 30.8115 | 30.4828 | 28.3310 | 0.02073 | 0.9830 | 0.03311 |
| GS | O | 32.8094 | 32.4788 | 30.7018 | 0.01505 | 0.9831 | 0.03198 |
| GS | N | 30.5981 | 30.5033 | 29.9129 | 0.02262 | 0.9761 | 0.03831 |
| GS | D | 30.9379 | 30.6102 | 29.3334 | 0.02038 | 0.9816 | 0.03394 |
| GS | S | 31.7620 | 31.4362 | 29.9542 | 0.01789 | 0.9825 | 0.03309 |
| GS | J | 32.4038 | 32.0613 | 30.3240 | 0.01646 | 0.9826 | 0.03289 |
| GS | M | 32.8673 | 32.5358 | 30.7272 | 0.01504 | 0.9831 | 0.03171 |
| GS | ME | 30.0814 | 29.8477 | 29.2786 | 0.02277 | 0.9777 | 0.04057 |
| GS | MC | 33.7030 | 33.5398 | 31.5113 | 0.01491 | 0.9819 | 0.02910 |
| GS | JE | 30.9628 | 30.7038 | 29.6711 | 0.01980 | 0.9783 | 0.04050 |
| GS | JC | 33.1258 | 32.9785 | 31.0929 | 0.01632 | 0.9815 | 0.03046 |
| GS | JEC | 31.5003 | 31.3889 | 30.3464 | 0.01970 | 0.9768 | 0.03847 |
| GS | Q | 31.9675 | 31.6327 | 30.1058 | 0.01747 | 0.9822 | 0.03325 |
| NeRF | A | 29.4595 | 29.0604 | 27.3693 | 0.02997 | 0.9836 | 0.02720 |
| NeRF | O | 32.9075 | 32.4148 | 30.6780 | 0.01611 | 0.9836 | 0.02667 |
| NeRF | N | 35.7394 | 35.5566 | 33.9306 | 0.01086 | 0.9801 | 0.02815 |
| NeRF | D | 29.6358 | 29.2343 | 28.1303 | 0.02912 | 0.9821 | 0.02831 |
| NeRF | S | 31.0817 | 30.6307 | 29.2477 | 0.02265 | 0.9830 | 0.02739 |
| NeRF | J | 31.3379 | 30.8863 | 29.4424 | 0.02203 | 0.9832 | 0.02726 |
| NeRF | M | 32.9536 | 32.4603 | 30.7002 | 0.01610 | 0.9836 | 0.02648 |
| NeRF | ME | 34.2289 | 33.6624 | 32.3418 | 0.01104 | 0.9818 | 0.03071 |
| NeRF | MC | 34.3115 | 34.1601 | 32.0671 | 0.01571 | 0.9819 | 0.02393 |
| NeRF | JE | 32.8697 | 32.3377 | 30.9358 | 0.01630 | 0.9822 | 0.03084 |
| NeRF | JC | 32.6196 | 32.4868 | 30.7352 | 0.02166 | 0.9816 | 0.02485 |
| NeRF | JEC | 34.3117 | 34.1458 | 32.4392 | 0.01607 | 0.9807 | 0.02839 |
| NeRF | Q | 30.8318 | 30.3886 | 29.0833 | 0.02416 | 0.9827 | 0.02761 |
主要配对对比（官方 PSNR，dB；bootstrap 区间由 `analysis510.json` 生成，完整 34 对不同见 JSON）：
| 对比 | GS 宿主 PSNR 差（均值 [bootstrap 95%]） | NeRF 宿主 PSNR 差（均值 [bootstrap 95%]） | 跨宿主 H = NeRF − GS |
|---|---:|---:|---:|
| J-S | +0.6417 [+0.406, +0.873] | +0.2562 [+0.068, +0.445] | -0.3855 |
| J-D | +1.4659 [+0.783, +2.132] | +1.7020 [+1.022, +2.374] | +0.2362 |
| O-J | +0.4057 [-0.086, +0.925] | +1.5696 [+0.749, +2.342] | +1.1639 |
| M-O | +0.0579 [-0.000, +0.144] | +0.0461 [-0.001, +0.112] | -0.0118 |
| N-M | -2.2692 [-3.432, -1.148] | +2.7858 [+2.020, +3.595] | +5.0550 |
| N-O | -2.2113 [-3.402, -1.077] | +2.8319 [+2.032, +3.673] | +5.0432 |
| N-J | -1.8057 [-2.839, -0.807] | +4.4015 [+3.376, +5.402] | +6.2072 |
| N-JEC | -0.9022 [-1.359, -0.497] | +1.4277 [+0.539, +2.286] | +2.3298 |
| Q-A | +1.1559 [+0.614, +1.710] | +1.3723 [+0.825, +1.947] | +0.2164 |
| Q-D | +1.0296 [+0.518, +1.556] | +1.1960 [+0.657, +1.759] | +0.1664 |
| Q-S | +0.2054 [+0.036, +0.373] | -0.2499 [-0.435, -0.080] | -0.4553 |
| Q-J | -0.4363 [-0.677, -0.202] | -0.5061 [-0.729, -0.271] | -0.0698 |
| Q-N | +1.3694 [+0.393, +2.394] | -4.9076 [-6.009, -3.757] | -6.2769 |
四个简单效应/顺序分解（PSNR 差，H(x)=x_NeRF−x_GS；因子均值按各自宿主；H 的 bootstrap 与精确经验 CI）：
| 因子 | 定义（PSNR 差） | GS 均值 | NeRF 均值 | H = NeRF−GS [bootstrap 95%] | 精确 CI | H>0 帧数 |
|---|---|---:|---:|---:|---:|---:|
| mE0 | ME−M (M 系顺序 0 的 E) | -2.7860 | +1.2753 | +4.0613 [+2.895,+5.278] | [+2.906,+5.258] | 16/16 |
| mE1 | N−MC (M 系顺序 1 的 E) | -3.1050 | +1.4279 | +4.5328 [+3.490,+5.602] | [+3.491,+5.581] | 16/16 |
| mE | E_M=(mE0+mE1)/2 | -2.9455 | +1.3516 | +4.2971 [+3.209,+5.425] | [+3.210,+5.409] | 16/16 |
| mC0 | MC−M (M 系顺序 0 的 C) | +0.8357 | +1.3579 | +0.5222 [-0.483,+1.514] | [-0.462,+1.501] | 13/16 |
| mC1 | N−ME (M 系顺序 1 的 C) | +0.5167 | +1.5105 | +0.9937 [+0.072,+2.007] | [+0.078,+1.993] | 12/16 |
| mC | C_M=(mC0+mC1)/2 | +0.6762 | +1.4342 | +0.7580 [-0.183,+1.745] | [-0.175,+1.735] | 12/16 |
| mInt | N−MC−ME+M = mE1−mE0 | -0.3190 | +0.1526 | +0.4716 [+0.153,+0.834] | [+0.151,+0.827] | 11/16 |
| jE0 | JE−J (J 系顺序 0 的 E) | -1.4410 | +1.5318 | +2.9728 [+2.271,+3.724] | [+2.272,+3.727] | 16/16 |
| jE1 | JEC−JC (J 系顺序 1 的 E) | -1.6255 | +1.6922 | +3.3177 [+2.657,+3.984] | [+2.655,+3.984] | 16/16 |
| jE | E_J=(jE0+jE1)/2 | -1.5332 | +1.6120 | +3.1452 [+2.475,+3.846] | [+2.476,+3.844] | 16/16 |
| jC0 | JC−J (J 系顺序 0 的 C) | +0.7220 | +1.2817 | +0.5596 [-0.367,+1.472] | [-0.351,+1.463] | 13/16 |
| jC1 | JEC−JE (J 系顺序 1 的 C) | +0.5375 | +1.4420 | +0.9045 [-0.044,+1.914] | [-0.031,+1.902] | 12/16 |
| jC | C_J=(jC0+jC1)/2 | +0.6298 | +1.3619 | +0.7321 [-0.195,+1.683] | [-0.181,+1.676] | 13/16 |
| jInt | JEC−JE−JC+J = jE1−jE0 | -0.1845 | +0.1604 | +0.3449 [+0.105,+0.626] | [+0.097,+0.630] | 13/16 |
| inCam | M−O | +0.0579 | +0.0461 | -0.0118 [-0.034,-0.000] | [-0.034,-0.000] | 3/16 |
| outside | N−M | -2.2692 | +2.7858 | +5.0550 [+3.682,+6.398] | [+3.709,+6.372] | 15/16 |
| net | N−O | -2.2113 | +2.8319 | +5.0432 [+3.670,+6.391] | [+3.695,+6.363] | 15/16 |
| insideLast | N−JEC | -0.9022 | +1.4277 | +2.3298 [+1.172,+3.519] | [+1.168,+3.528] | 14/16 |
| netJ | N−J | -1.8057 | +4.4015 | +6.2072 [+4.683,+7.739] | [+4.696,+7.716] | 16/16 |
逐帧恒等核对：两宿主 N−O = (M−O)+E_M+C_M 与 N−J = E_J+C_J+(N−JEC) 均成立；H(net)=H(inCam)+H(E)+H(C)=−0.0118+4.2971+0.7580=5.0432，H(outside)=H(E)+H(C)=5.0550；H(netJ)=H(insideLast)+H(E_J)+H(C_J)=2.3298+3.1452+0.7321=6.2072。M 系 E 的宿主差 +4.297（85.2% 的 N−O），J 系 E +3.145（83.7% 的 N−J），相机 C 均较弱且 CI 包含 0；内部项均 <0.50 dB（实测 H(mInt)=+0.472，H(jInt)=+0.345）。两宿主符号对 E：M 系 GS −2.946/NeRF +1.352；J 系 GS −1.533/NeRF +1.612；C 均正（GS +0.676/+0.630，NeRF +1.434/+1.362）。上述结论为对固定内部帧与冻结协议的统计归因，未能单独识别材质、几何或训练历程机制。
LPIPS（差值正=更差）：Q−A 均值 GS +0.000143（CI [−0.000596,+0.000907]），NeRF +0.000414（[−0.000528,+0.001466]）；180° 组 GS +0.001452、NeRF +0.001038。J−A 均值 GS −0.000222（[−0.000903,+0.000453]），NeRF +0.000060（[−0.000812,+0.000989]），180° 组 GS +0.001685、NeRF +0.001205；Q−S 均值 GS +0.000161（[−0.000132,+0.000484]），NeRF +0.000224（[−0.000006,+0.000446]）。旧 §5.9 的 180° LPIPS 失败数字未修改。
### 6 raw 层区域误差与线性 SSE 诊断（实测归因，不替代官方指标）

原生 raw 层按 GT 像素集合的逐帧 MSE 均值（先平均两种子；16 帧；单位与 raw 像素线性 MSE一致；注意混合/边界像素会主导均值）：
| 宿主 | 模式 | fg | fg_eroded2 | fg_inner2 | mixed_fg | mixed_bg | pure_obj_fg |
|---|---|---:|---:|---:|---:|---:|---:|
| GS | A | 1.132 | 0.0034 | 19.975 | 64.327 | 272.365 | 0.0160 |
| GS | M | 0.299 | 0.0005 | 4.685 | 13.966 | 90.370 | 0.0132 |
| GS | N | 0.233 | 0.0010 | 3.349 | 9.472 | 22.079 | 0.0137 |
| GS | J | 2.922 | 0.0008 | 60.697 | 204.297 | 315.939 | 0.0134 |
| GS | Q | 1.233 | 0.0008 | 25.120 | 83.721 | 145.219 | 0.0134 |
| NeRF | A | 1.125 | 0.0053 | 19.857 | 49.506 | 197.230 | 0.0109 |
| NeRF | M | 0.199 | 0.0005 | 3.333 | 8.093 | 71.735 | 0.0062 |
| NeRF | N | 0.106 | 0.0003 | 1.561 | 3.656 | 2.420 | 0.0060 |
| NeRF | J | 8.561 | 0.0010 | 138.836 | 347.090 | 760.002 | 0.0066 |
| NeRF | Q | 4.456 | 0.0011 | 68.951 | 172.094 | 136.548 | 0.0068 |
混合像素（同一像素同时含相机与物体有效样本）在 raw 误差中远高于纯物体前景；内缩 2px 的前景接近纯物体/前景内区，边界环带最高。降噪前后对比：GS J 的 mixed_fg 均值 204.30→165.99（fg 2.922→2.322），NeRF J 347.09→265.09（fg 8.561→6.40）；A/M 的 mixed_fg 变化很小（GS A 64.33→64.39、M 13.97→14.48；NeRF A 49.51→49.44、M 8.09→8.30）。这些数值仅表明降噪对边界/混合像素的 raw 误差有强烈作用（尤其 J/Q），不能据此断言路径发光已修复；官方协议保留统一降噪，机制未由本轮单独识别。
单帧线性 SSE（种子平均；r=a−GT，e=b−a，c′=c−a，d=最终，a/b/c/d 对 M 系为 M/ME/MC/N，J 系为 J/JE/JC/JEC；SSE 为 RGB 三通道和；残差 res=d−a−(e+c′)，Δnative=d−a 的实测线性 SSE 差）：
| 宿主 | 系 | 帧 | fg px | mixed_fg px | 2〈r,e〉 | ‖e‖² | 2〈r,c′〉 | ‖c′‖² | 2〈e,c′〉 | Δnative | Δterms 和 | 2〈r,res〉 | res² | mixed 2〈r,c′〉 | den Δnative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GS | M | 0041 | 28,586 | 688 | 3.03 | 0.9773 | -49,950 | 20,462 | 0.2383 | -29,484 | -29,484 | 1.61e-04 | 5.06e-11 | -49,950 | -6,296 |
| GS | J | 0041 | 28,586 | 688 | 1.89 | 0.9773 | -49,950 | 20,462 | 0.2383 | -29,485 | -29,485 | 2.61e-04 | 6.56e-11 | -49,950 | -73,314 |
| GS | M | 0054 | 52,379 | 650 | 0.4837 | 2.07 | -188,440 | 76,307 | 0.7369 | -112,130 | -112,130 | -0.0014 | 1.20e-09 | -188,440 | -145,975 |
| GS | J | 0054 | 52,379 | 650 | 3.46 | 2.07 | 102,935 | 76,307 | 0.7459 | 179,248 | 179,248 | -0.2140 | 3.97e-08 | 102,935 | 953,482 |
| GS | M | 0128 | 95,544 | 674 | -9.94 | 34.75 | -1.63 | 1.09 | 0.0545 | 24.31 | 24.31 | 3.80e-09 | 7.41e-14 | -1.12 | 24.74 |
| GS | J | 0128 | 95,544 | 674 | -9.90 | 34.75 | -1.64 | 1.09 | 0.0545 | 24.36 | 24.36 | 1.71e-08 | 6.82e-14 | -1.12 | 24.79 |
| GS | M | 0104 | 31,250 | 670 | -43.26 | 50.45 | 0.2539 | 0.3309 | 0.4291 | 8.21 | 8.21 | -1.56e-07 | 3.26e-13 | 0.2539 | 28.44 |
| GS | J | 0104 | 31,250 | 670 | -50.90 | 50.45 | 0.1159 | 0.3309 | 0.4291 | 0.4320 | 0.4320 | 1.18e-07 | 3.57e-13 | 0.1159 | 19.44 |
| GS | M | 0116 | 49,924 | 626 | -6.61 | 14.55 | -0.6716 | 0.6853 | -0.0817 | 7.87 | 7.87 | -6.19e-08 | 2.47e-13 | -0.6716 | 14.22 |
| GS | J | 0116 | 49,924 | 626 | -13.80 | 14.55 | -0.6795 | 0.6853 | -0.0817 | 0.6772 | 0.6772 | -5.76e-08 | 2.11e-13 | -0.6795 | 7.33 |
| GS | M | 0166 | 50,122 | 728 | -35.08 | 30.30 | -1.80 | 1.26 | 0.1549 | -5.16 | -5.16 | 3.62e-08 | 3.05e-13 | -0.6334 | 14.73 |
| GS | J | 0166 | 50,122 | 728 | -52.25 | 30.30 | -1.78 | 1.26 | 0.1549 | -22.31 | -22.31 | -8.11e-08 | 3.20e-13 | -0.6106 | -1.46 |
| NeRF | M | 0041 | 28,586 | 832 | -1.90 | 1.60 | -141,907 | 86,706 | 0.4163 | -55,200 | -55,200 | -0.0053 | 3.39e-09 | -141,506 | -39,915 |
| NeRF | J | 0041 | 28,586 | 832 | 6.81 | 1.60 | -108,079 | 86,706 | 0.4173 | -21,364 | -21,364 | -0.0869 | 6.13e-08 | -107,678 | -830,141 |
| NeRF | M | 0054 | 52,379 | 886 | -7.63 | 3.85 | -255,568 | 124,724 | 0.2118 | -130,848 | -130,848 | 7.81e-05 | 1.08e-09 | -255,320 | -163,938 |
| NeRF | J | 0054 | 52,379 | 886 | -10.05 | 3.85 | 12,329 | 124,724 | 0.2152 | 137,047 | 137,047 | -0.0334 | 1.04e-08 | 12,577 | 807,216 |
| NeRF | M | 0128 | 95,544 | 914 | -4.52 | 2.62 | -13.37 | 6.73 | 0.1489 | -8.38 | -8.38 | -1.19e-08 | 1.25e-13 | -6.95 | -6.57 |
| NeRF | J | 0128 | 95,544 | 914 | -4.57 | 2.62 | -13.37 | 6.73 | 0.1489 | -8.43 | -8.43 | 9.70e-09 | 1.20e-13 | -6.96 | -6.63 |
| NeRF | M | 0104 | 31,250 | 857 | -101.55 | 64.53 | -8.03 | 3.63 | 1.11 | -40.30 | -40.30 | -1.80e-08 | 4.72e-13 | -6.84 | -15.06 |
| NeRF | J | 0104 | 31,250 | 857 | -105.42 | 64.53 | -8.40 | 3.63 | 1.11 | -44.55 | -44.55 | 1.00e-07 | 4.53e-13 | -7.21 | -20.78 |
| NeRF | M | 0116 | 49,924 | 871 | -25.30 | 15.73 | -7.79 | 4.44 | 0.0659 | -12.86 | -12.86 | -7.34e-08 | 3.45e-13 | -6.28 | -4.83 |
| NeRF | J | 0116 | 49,924 | 871 | -28.15 | 15.73 | -7.86 | 4.44 | 0.0659 | -15.78 | -15.78 | 4.13e-09 | 3.25e-13 | -6.35 | -6.72 |
| NeRF | M | 0166 | 50,122 | 887 | -87.34 | 43.32 | -5.93 | 2.83 | 0.6513 | -46.48 | -46.48 | 8.04e-08 | 3.61e-13 | -5.16 | -20.32 |
| NeRF | J | 0166 | 50,122 | 887 | -102.34 | 43.32 | -5.95 | 2.83 | 0.6513 | -61.49 | -61.49 | 5.02e-08 | 3.85e-13 | -5.18 | -34.23 |
检验：所有列出单帧 `Δnative == Δterms 和` 到 ≤1e−9，`2〈r,res〉` 与 `res²` 近 0（≤0.21、≤0.001），线性归因恒等式精确成立（`raw_region_singles` 给出 6 帧×2 宿主×M/J 全部数值）。以 GS M 0041 为例：2〈r,c′〉=−49,950 主导 Δterms −29,484；其 mixed 项 −49,950 几乎等于全体 fg 的同一项，说明该项来自混合像素上的相机路径变化；GS J 0054 的 2〈r,c′〉=+102,935 为总 +179,248 的主项，而 NeRF J 0054 的 2〈r,c′〉 仅 +12,329（相机项弱）而 2〈r,e〉 −10.1、e² 3.8、混合项 12,577，总 +137,047；GS M 0054 为 −188,440 主导总 −112,130。0128 与 0116 的线性项远小。降噪后的 Δnative 与 raw 幅度显著不同（例如 GS J 0054 +179,248→+953,482，NeRF J 0041 −21,364→−830,141，GS M 0166 −5.16→+14.73 符号翻转），说明 OptiX 非线性与 raw 线性归因不能互相替代；这些数值仅作诊断。
探针子类中，规则 2 的能量证据为：|T⊙(N−J)| 的 Y 绝对量按椭圆外 near_hit 与 shell_only 划分，near_hit 57.47%（GS 10,447,585 vs shell 7,716,387；NeRF 10,463,831 vs 7,757,048）。规则 2 触发条件“外部物体主导（两宿主对 E 符号相反）且非 shell 主导”成立，故不进入 shell fit，也不将 NeRF 光当共同目标。
### 7 L20 核心/环带与 0128 九像素

L20 为背景线性亮度 Y>20 的像素集合（先平均两种子 raw，再 per-frame MSE 的 8 非空帧均值；A 基线 core=583,222.21 GS / 583,222.19 NeRF，ring15=11,234.02，ring5=53,046.77）：
| 宿主 | 模式 | core MSE | core/A | ring15 MSE | ring15/A | ring5 MSE | ring5/A |
|---|---|---:|---:|---:|---:|---:|---:|
| GS | A | 583,222.2 | 1.0000 | 11,234.0 | 1.0000 | 53,046.8 | 1.0000 |
| GS | N | 95,854.0 | 0.1644 | 107.2 | 0.0095 | 455.1 | 0.0086 |
| GS | D | 425,348.4 | 0.7293 | 12,995.9 | 1.1568 | 51,642.9 | 0.9735 |
| GS | S | 481,424.9 | 0.8255 | 7,886.6 | 0.7020 | 30,567.2 | 0.5762 |
| GS | J | 350,508.3 | 0.6010 | 2,583.7 | 0.2300 | 11,241.5 | 0.2119 |
| GS | M | 228,755.2 | 0.3922 | 64.1 | 0.0057 | 268.6 | 0.0051 |
| GS | Q | 337,603.3 | 0.5789 | 3,016.6 | 0.2685 | 13,453.6 | 0.2536 |
| NeRF | A | 583,222.2 | 1.0000 | 11,234.0 | 1.0000 | 53,046.8 | 1.0000 |
| NeRF | N | 95,797.9 | 0.1643 | 107.2 | 0.0095 | 455.1 | 0.0086 |
| NeRF | D | 425,297.3 | 0.7292 | 12,995.9 | 1.1568 | 51,642.9 | 0.9735 |
| NeRF | S | 481,518.8 | 0.8256 | 7,886.6 | 0.7020 | 30,567.2 | 0.5762 |
| NeRF | J | 351,208.7 | 0.6022 | 2,583.7 | 0.2300 | 11,241.5 | 0.2119 |
| NeRF | M | 228,716.9 | 0.3922 | 64.1 | 0.0057 | 268.6 | 0.0051 |
| NeRF | Q | 338,011.4 | 0.5796 | 3,016.6 | 0.2685 | 13,453.6 | 0.2536 |
Q 的 core/A=0.579–0.580、ring15/A=0.2685、ring5/A=0.2536，全部 ≤1.02 通过；D 的 ring15/A=1.1568 仍 >1.02（旧失败保留）；N、M 极低 core/ring（core 0.164/0.392，ring15 0.0095/0.0057）。0128 的 L20 ring15 盒 rows 116–121、cols 297–302 内 36 个 ring15 像素中，9 个高误差像素如下（两宿主的 listed 数值存档相同；九像素占 0128 ring15 总平方误差份额 A 0.2571、S 0.4377、J 0.3057、D 0.4443、Q 0.3460）：
| # | 像素 (row,col) | obs 亮度 Y | A 预测亮度 Y | 两 seed 平方误差和 |
|---|---|---:|---:|---:|
| 1 | (121,297) | 6.81782 | 1499.23 | 4,455,082 |
| 2 | (120,297) | 0.01776 | 1033.96 | 2,142,352 |
| 3 | (121,298) | 1.13925 | 860.63 | 1,477,601 |
| 4 | (121,299) | 0.20528 | 611.65 | 747,866 |
| 5 | (121,300) | 0.02125 | 461.98 | 427,378 |
| 6 | (120,298) | 0.00548 | 352.10 | 248,210 |
| 7 | (121,301) | 0.00696 | 165.28 | 54,778 |
| 8 | (120,299) | 0.00764 | 56.52 | 6,780 |
| 9 | (121,302) | 0.00791 | 24.30 | 1,340 |
这 9 个像素 obs 亮度 0.00548–6.818 而 A 预测 24.30–1499.23，是 0128 环带误差尖峰；未删除该帧或其余三个校准帧，L20 与官方指标均按全数据报告。
### 8 时间与显存

干净纯 GS 计时（4 帧×seed1、独立进程、`--no-cache --no-fp`；Q/A 使用同时段 fresh 结果，N 为同四帧新鲜重测）：
| 宿主 | Q/A hot | Q/A wall | N/Q hot | 峰值 full Q/A MiB |
|---|---:|---:|---:|---:|
| GS | 1.007 | 1.005 | 38.958 | 4724/4708 |
| NeRF | 1.029 | 1.030 | 38.990 | 4724/4708 |
Q/A 热启动 1.007×（GS）/1.029×（NeRF）≤1.25，N/Q 热启动 38.96×/38.99× ≥1.5；纯 GS Q 峰值 full 4724 MiB vs A 4708 MiB（+16 MiB，1.0034×）。
正式 16 帧×2 种子新测混合模式均值（进程内逐行缓存；**仅实验吞吐，含缓存收益，不作部署或相对 N 加速声明**）：
| 宿主 | M wall/hot | ME | MC | JE | JC | JEC | Q | 混合峰值 max MiB | Q 峰值 max MiB |
|---|---|---|---|---|---|---|---|---|---|
| GS | 33.51/33.53 | 20.41/20.43 | 69.54/69.56 | 11.18/11.20 | 11.87/11.89 | 11.89/11.90 | 2.04/2.05 | 9179 | 4833 |
| NeRF | 33.72/33.74 | 20.31/20.33 | 69.72/69.74 | 11.25/11.27 | 11.95/11.97 | 11.92/11.94 | 2.05/2.07 | 8077 | 4833 |
缓存命中/未命中逐图计数保存在 `eval/` JSON 中；混合模式峰值包含 NeRF 宿主挂载（约 7–9 GB），Q 纯 GS 模式峰值 4703 mean/4833 max MiB。旧复用模式下 A/O/N/D/S/J 的计时与峰值在 `analysis510.json` timing 中保留，未与 Q 混用。
### 9 预注册规则判定

* **规则 1（宿主差外部光主导，M 与 J 独立）：两条均 PASS，verdict=outside_object_dominant。** M：H(E)=4.297（CI 低 3.209>0，16/16 帧正、4/4 组正）、H(C)=0.758（CI 低 <0）、H(E−C)=3.539（CI 低 1.891>0）、H(Int)=0.472<0.50、顺序 E0/C1 与 E1/C0 同向；J：H(E)=3.145（CI 低 2.475>0，16/16）、H(C)=0.732、H(E−C)=2.413（CI 低 1.287>0）、H(Int)=0.345。条件规则未触发，结论无条件成立。
* **规则 2（下一阶段第一优先）：不把 N 光当共享目标；先定位真实近灯命中的 E_J 能量/线性 SSE，不进入固定近灯 shell 拟合。** 事实：NeRF E_J=+1.612（CI 低 1.092>0；≥0.20），GS E_J=−1.533，两宿主方向相反；探针 shell_only 份额 42.53%<50%（near_hit 57.47%）；N−JEC NeRF +1.428（CI[0.539,2.286]）而 GS −0.902，不满足两宿主同时 ≥0.20。
* **规则 3（Q 相对 S 和 D 的独立收益）：FAIL。** 积分主门（分组相对误差 ≤1e−5、独立总体 ≤1%）通过；Q−D 两宿主均通过（+1.030/+1.196，双种子正、CI 低 >0、4/4 组正）；Q−S GS 通过（+0.205，CI 低 0.036>0，双种子 +0.208/+0.202，3/4 组正），**NeRF 失败**（−0.250，CI 高 −0.080<0，双种子负 −0.247/−0.253，仅 1/4 组正）；迁移 0°/270° 两宿主 >3% 使“跨组排除能量混杂”的主张失败，仅保留校准集匹配。
* **规则 4（Q 进入下一阶段/§5.9 规则 3 全套门槛）：两宿主均 FAIL。** Q−A 的均值/CI/双种子/组下界/前景 MAE/L20/积分/核/绑定/时间均通过；但平均 LPIPS 未满足不升（GS +0.000143；NeRF +0.000414），且 Q−S NeRF 未过。Q 对 N 旧规则另判：GS 270° 组 −0.689<−0.10 失败，NeRF −4.908（0/16 帧正，双种子负）失败。
* **规则 5（禁止项）：全部未触发。** 未以 N 输出监督 Q（Q 仅用训练图像响应块与 seed-5901 固定积分）；未用检查帧调参、未搜索阈值/宽度/阶数、未用重复 spp 选优；§5.9 旧 LPIPS/180° 失败数字未改写；未实现方向 VJP、未重训物体、未改光源或 checkpoint、未读封存视角。
### 10 交付物与可复现路径

* 归档 `results/head_coverage_510/`：`plan510.json`、`audit510.json`、`q_fit510.json`、`fit/q510_coeff_lock_candidate.json`、`lights510.lock.json`、`checks/kernel_checks510_{gs,nerf}.json`、`closure510_{gs,nerf}.json`、`reject510.json`、`reuse510.json`、`crossround510.json`、`validation510.json`、`core_verify510.json`、`score_verify510.json`、`analysis510.json`、`decisions510.json`、`report510.txt`、`manifest510.json`、`fig_psnr510.png`、`fig_decomposition510.png`、`fig_Q510.png`、`eval/{gs,nerf}_{tag}256.json`（26 个正式记录；A/O/N/D/S/J 为字节复制并重放核对的旧记录），以及 `rerun_commands.md`、`SUMMARY.md`。原始大 npz/日志不提交，存本地并由 JSON 中 SHA 记录。
* 复跑命令全表见 `rerun_commands.md`（含锁定、拟合、基线、探针、正式评分、无缓存验证、分析、图、报告、manifest 与 `check510.cjs`）。`node Head_5_10/check510.cjs core ...` 与 `score ...` 均 exit 0；`head_manifest510_finalize.py` 检查 26 个正式评分 JSON 的协议/帧/种子、14 个锁定哈希与 75 项输入哈希均通过（`manifest510.json` 中 `final_all_ok=true`、正式 eval 问题列表为空）。
* **边界与限制：** ① 两宿主 E_J 符号相反是条件效果，不能解释为同一物理机制；② 20 个封存测试视角未使用，结论限于 16 内部帧与 32 校准帧；③ 少量 float32/float64 坐标边界差已在 §4 明示；④ 内部迁移 0°/270° 组 Q/S >3%，积分匹配只在已见校准集严格成立；⑤ 无缓存验证覆盖 4 帧×6 混合模式×2 宿主，其他帧由指纹/闭合探针覆盖；⑥ Q 的 LPIPS 均值与 180° 组均未改善，规则 3 未全过，故不推荐 Q 或方向 VJP。
