# 3DGS Environment Emitter — validation of "3DGS doing the NeRF-Emitter job"

Replacing the environment NeRF in [NeRF Emitter](https://github.com/gerwang/nerf-emitter)
(`diff-sdf`) with a 3D Gaussian environment, while keeping the target object as
SDF + BSDF.

This repository is the **first-round validation harness** (P0–P3 of the plan).
It contains a faithful PyTorch implementation of PTIR-Mitsuba's Gaussian
radiance query, an independent slow reference, a harness that runs the *real*
PTIR/Mitsuba backend, and the three controlled near-field scenes.

```
third_party/PTIR-Mitsuba     pinned b981fb5   (reference backend)
third_party/diff-sdf         pinned 9122375   (NeRF Emitter interface)
gs_env/                      the query backend + emitter interface
tests/                       P0/P1/P2/P3
experiments/p3_nearfield.py  three controlled scenes
docs/                        design contract and measured results
```

## Quick start

```bash
python -m venv --system-site-packages .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt

PYTHONPATH=. .venv/Scripts/python.exe -m pytest -q
PYTHONPATH=. .venv/Scripts/python.exe experiments/p3_nearfield.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round2_generalization.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round2_shading.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round2_recovery.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round3_learned_env.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round3_fine_scan.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round3_quad_check.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round3_mc_convergence.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round4_sdf_recovery.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round5_image_env.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round5_brightness_diag.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round5_joint.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round6_coverage.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round7_image_init.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round7_recovery.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round8_radiance_and_select.py
PYTHONPATH=. .venv/Scripts/python.exe experiments/round8_recovery.py
# Head scene (download head.zip from the nerf-emitter release first)
OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. .venv/Scripts/python.exe experiments/head_env.py
OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. .venv/Scripts/python.exe experiments/head_shading.py
OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. .venv/Scripts/python.exe experiments/head_visual_hull.py
OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. .venv/Scripts/python.exe experiments/head_three_lighting.py
OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. .venv/Scripts/python.exe experiments/head_same_task.py
```

`PYTHONPATH=.` is only needed because the package lives at the repository root.

### Optional: LLVM backend for the Dr.Jit bridge

`tests/test_bridge.py` needs a Dr.Jit variant that can exchange tensors with
PyTorch.  With the LLVM backend:

```bash
export DRJIT_LIBLLVM_PATH="D:/path/to/LLVM-C.dll"   # the file, not the directory
```

Without it the test skips; `cuda_ad_rgb` would instead need a CUDA PyTorch.

## What is implemented

* `gs_env.query` — vectorised, differentiable Gaussian radiance query that
  reproduces `integrators/volprim_rf.py` exactly: peak-response density, SH
  colour with the `+0.5` offset, front-to-back alpha compositing by support hit
  distance, transmittance cutoff, `max(1, max_depth)` steps.
* `gs_env.reference` — independent per-ray NumPy implementation (triangle
  intersection, own SH/quaternion code) used as a cross-check.
* `gs_env.mitsuba_oracle` — builds an `ellipsoidsmesh` + `volprim_rf` scene and
  traces rays through the real backend.
* `gs_env.emitter.GSEmitter` — the NeRF-Emitter-shaped boundary
  `L_i(x, w, t_near)` with target-region exclusion (`center` / `support`).
* `experiments/p4_recover_env.py` — reduced P4: environment-only recovery,
  demonstrating both that `dL/dtheta` drives optimisation and that a small ray
  set leaves the parameters ambiguous.
* `experiments/round2_generalization.py` — train/test split, position-gradient
  error on held-out rays, three initialisations.
* `experiments/round2_shading.py` — diffuse + rough GGX on the three P3
  environments, separating interface / sampling / representation error.
* `experiments/round2_recovery.py` — minimal target recovery (plane height and
  albedo) with a `detach_ray` ablation.
* `experiments/round3_learned_env.py` — the A/B/C/D comparison: does a *learned*
  environment mis-recover the target geometry?  Loss curve over height, image
  derivative `dI/dh`, independent reference.
* `experiments/round3_fine_scan.py`, `round3_quad_check.py`,
  `round3_mc_convergence.py` — fine 0.140-0.155 scan with the optimiser's own
  estimator, a consistent quadrature reference, and a sample-count sweep.
* `experiments/round4_sdf_recovery.py` — sphere SDF target (centre height and
  radius) with true / freeze / prior / free environment constraints.
* `experiments/round5_image_env.py` — environment pre-fitted only from the
  training views' background pixels, then used to recover target shape and
  albedo; oracle control, held-out views and relighting.
* `experiments/round5_brightness_diag.py` — global brightness correction of the
  illumination error, with bright/dark/terminator residuals.
* `experiments/round5_joint.py` — fixed image-fitted environment vs joint
  environment-radiance + target update with background supervision.
* `experiments/round6_coverage.py` — importance-weighted coverage of the light
  that illuminates the target, and a same-pixel-budget comparison of more
  views vs higher resolution.
* `experiments/round7_image_init.py` — environment initialised from background
  correspondences (no true-shell prior), plus a true-geometry / constant-
  radiance least-squares control.
* `experiments/round7_recovery.py` — sphere recovery with the image-derived
  environment.
* `experiments/round8_radiance_and_select.py` — radiance re-solve on the same
  288 Gaussians, bright-bin refinement, and candidate selection by direct
  albedo least squares.
* `experiments/round8_recovery.py` — long recovery with the radiance-re-solved
  environment.
* `experiments/head_env.py` — Head scene: environment GS checkpoint from the
  training views' background pixels (96x48 shell, assigned radiance).
* `experiments/head_shading.py` — fixed initial-SDF, constant-albedo held-out
  shading with self-occlusion, GS vs the GT environment map.
* `experiments/head_visual_hull.py` — 64^3 visual hull from the 200 masks
  (shared proxy geometry; mean IoU 0.835 over the 20 eval views, clean masks).
* `experiments/head_three_lighting.py` — map vs GS-at-centre vs GS-at-surface,
  same geometry / BSDF / self-occlusion / sampling.
* `experiments/head_same_task.py` — GS-side same-task evaluation: fixed visual
  hull, recovered albedo, held-out views and three relighting environments
  (`SAME_TASK_ENV=map` runs the GT-env-map ablation).
* `experiments/head_v3_emitter_compare.py` — emitter-only comparison on v3's
  exported SDF and albedo: v3 NeRF emitter vs GS centre/surface queries vs the
  GT env map, same shading points/directions/visibility.
* `experiments/head_fit_env2d.py` — 2D HDR environment map fitted from the same
  training background pixels as the GS shell (96x48, per-bin mean).
* `experiments/head_env2d_sweep.py` — resolution/sampling sweep (96x48 /
  192x96 x stride 8/4) and solid-angle official references.
* `experiments/head_env_192.py` — the selected 192x96 GS environment from the
  clean training frames.
* `gs_env/angular.py` — conservative angular candidate index for the shell
  (theta_i = arcsin((B+s_i)/R), direction grid, brute-force fallback).
* `experiments/bench_gs_index.py` — indexed-vs-brute-force RGB/gradient/
  candidate-count/memory/time table.
* `experiments/eval_paired.py`, `experiments/geometry_paired.py`,
  `experiments/silhouette_paired.py`, `experiments/analyze_paired96.py` —
  the paired held-out/relight/geometry evaluation of the 96-step runs.
* `configs/config_pair_{nerf,gs}.yml`, `experiments/geometry_pair.py`,
  `experiments/analyze_pair.py`, `tools/run_pair_eval.sh` — the common-init
  paired reconstruction (§2.35); the annealed-lr rerun adds
  `config_pair_{nerf,gs}_anneal.yml`, `tools/make_pair_eval_cfgs.py`,
  `tools/run_pair_anneal_eval.sh` and `tools/run_pair_anneal_analysis.sh`
  (§2.37).
* `experiments/head_depth_phase1.py` — Phase 1 of the depth branch: the
  chandelier's 3D position from multi-view centroids, its depth scan and
  held-out prediction, the radius-10 far-field null model, the illumination
  share, and the dense background-depth split-half test.
* `experiments/head_phase2b_lamp.py` — Phase 2 B: bright core from the
  training background pixels, far (r=10, corrected direction) and near
  (r=0.7596) lamps, centre equivalence, and the fixed-target far/near x
  centre/surface shading table with seed and NS=32 checks.

## What is *not* implemented

The full P4 (material, real target geometry, joint optimisation, multiple
perturbed initialisations beyond the plane experiment).  The controlled-scene
target is an analytic sphere SDF (`|p-c|-r`, two parameters), not a voxel grid,
and the BSDF is a minimal Lambertian / single-scattering GGX.  The cross-framework Dr.Jit ↔
PyTorch bridge runs on `llvm_ad_rgb` with LLVM 18 but has not been tested under
`cuda_ad_rgb` or in forward mode.  P5 ran the original NeRF Emitter on the
original Head scene and a GS-side fixed-hull proxy (docs/RESULTS.md §2.18), the
emitter-only step-1 comparison on v3's exported SDF/albedo (§2.19), and the GS
environment is wired into the original SDF+BSDF optimiser via a Dr.Jit
custom op with a conservative angular candidate index (§2.22-2.23).  The
formal 2320-step replacement training is **not run**: the real-trajectory
diagnostic (§2.24) puts it at ~26-51 h.  The 96-step paired continuation at
the corrected SDF lr (§2.31-§2.32) is the reduced-budget test: the GS
held-out gain is transient (+1.4 dB at 32 steps, gone by 64) and the relight
degrades monotonically, ~2x faster than the NeRF control (-9.5 vs -5.8 dB at
96 steps), so a kernel-accelerated longer run is not justified by the trend.
The depth branch (§2.33-§2.34) recovered the chandelier's position (0.7596 GL,
1.3 px reprojection) and moved it to that depth with a fixed target.  The
frame-corrected MIS recheck gives the depth-as-distance effect **+0.89 dB**
(16/20 frames), below the pre-registered 1 dB bar.  In the correct frame the
object-centred "corrected" source does *not* beat the old 16-view camera-ray
shell (20.58 vs 23.05); the earlier +4.81/+0.74 were frame artifacts and are
withdrawn.  The same-data control survives (the object-centred source beats a
plain shell from the same 163 views by +1.50; more camera-ray observations
alone hurt by -3.97).  The best GS light remains the old 16-view shell (23.05),
0.88 dB below the official map and 3.40 dB below the v3 NeRF.  The paired
reconstruction from the common TSDF/flat-albedo init
(§2.35, 240 steps at 64x64/spp1, one hour) then shows the GS light is worse for
target recovery: held-out -1.84 dB and relight mean -4.16 dB vs the init
(2.79 dB below the NeRF control, max 3.47), with the foreground pred/obs
brightness driven from 1.46 to 2.58 (the target compensating for the light
error; the NeRF control is 1.19 -> 1.23); the NeRF control also dips
(-1.2 / -1.37), so the protocol itself is not yet a converged reconstruction.
The annealed-lr rerun (§2.37) largely removes that caveat: the NeRF control
now loses only 0.31 dB held-out and 0.30 dB relight (the pre-registered +1 dB
bar is still missed), while the GS light loses 1.63 dB held-out and 3.45 dB
relight, 3.10 dB more than the control, and drives the pred/obs brightness
from 1.49 to 3.34.  A cross-relight of the step-239 checkpoints (§2.38)
attributes the gap to the material: NeRF SDF + GS albedo gives 19.33 dB (2.82
of the 3.10 dB gap), GS SDF + NeRF albedo gives 22.17 dB (the gap disappears).
Under this Head protocol the current near-lamp+shell produces the extra loss
through the learned albedo, so the next round targets the brightness fit and
albedo constraints.  The step-0 diagnostic (§2.39) shows the GS light's G/B
error is two-tailed -- most of the object is over-lit (2.1x/2.9x the observed
on the dark side) while a much larger tail is rendered nearly black -- and
relative-L1's 1/p^2 weight turns that tail into the albedo brightening.  A
background-only two-component calibration (§2.40) improves the held-out
background (relative error 1.26 -> 0.95) but fails the target gate: the fitted
lamp gain (~0.037) fixes the bright-side G/B over-lighting, flips R to
under-lit, and leaves the shell-dominated dark side unchanged, so the
120-step retrain was not entered.  A fixed-init per-pixel decomposition
(§2.41) locates the newly under-estimated tail on lamp-dominated pixels
(median lamp share 0.78-0.91) and shows that batch 0's dark-side
over-brightness is shell-only (identical with the lamp scaled), while batch
1's is lamp-dominated.  The incident-direction probes (§2.42) do **not**
localise that dark-side excess to a repeatable shell direction (the shell
probes vary with pixel and seed; only the lamp-affected controls share a
coarse low-elevation azimuth range), so the next step would be importance
sampling rather than a targeted shell edit.  The offline recheck (§2.43) found
a cosine-sampling weight bug (fixed), confirmed the repeatable cam 102 bin is
lamp- not shell-dominated, but the three-pixel bins still do not reproduce
the 16x16 render (0.12-12x), so the render side must be instrumented before
any importance-sampling switch.  The single-pixel reconciliation (§2.44) now
shows why: the training integrator draws one strategy per film sample and a
spp=1 pixel contains a single MIS-weighted path, so the probe/pixel ratios
are single-sample variance; an exact account did not close (13% residual from
the film/wavefront bookkeeping), so direction attribution ends here.  A
16-seed averaging experiment (§2.45) then shows the severe-underestimate tail
shrinking ~10x (batch 0) and ~2.5x (batch 1) on the averaged prediction, with
the tail's G/B up-push falling from 114-126% to 3-13% of the full gradient:
the material drift is the low-sampling x relative-L1 interaction, not a
persistent shading bias.  The direct backward on the averaged prediction
(§2.46) confirms it: at K=16 the G/B albedo gradient of the loss on the mean
prediction flips to a down-push in batch 0 (+5.8/+6.7e-6) and halves in batch
1, while the average of the per-sample-loss gradients stays up (-1.2e-5).  A
24-update paired run (§2.47) gives K16 +1.49 dB relight over K1, and the
continuation to update 120 (§2.48) is +1.64 dB better than the original K=1
protocol at the same stage -- but still 1.75 dB below the init and 2.75 dB
below the +1 dB bar, with R albedo up and G/B down, so the drift direction
changed rather than disappeared.  Swapping the albedo between u24 and u120
reproduces 75-77% of the drop (§2.49), and a 24-update linear-L1 vs
relative-L1 test from u24 (§2.50) shows linear L1 at u48 is 22.95 dB,
+1.04 dB over the same-stage relative-L1 control and above the init, with
the R-brightening drift halved.  Continuing it to update 120 (§2.51) keeps
the same-stage advantage (+0.91 dB over relative-L1, +1.08 held-out) but the
arm itself falls from 22.95 to 21.66 and misses the 23.50 bar by 1.84 dB, so
it stops at u120: linear L1 delays and reshapes the material drift, it does
not remove it.  The u120 comparison is also implementation-limited: the
64-spp batched render used after u48 is not equivalent to the K-render mode
(gradient differences 3-7 seed-stds, ~1 effective sample per seed; §2.52), so
that +0.91 dB is a path-level, not a pure loss-function, result.  The branch
is archived at u48 (22.95 dB).  A NeRF control under the identical protocol
(§2.53) reaches 24.75 dB at u48, above the 23.50 bar, and beats the GS arm on
all 60 relight frames by -1.81 +- 0.72 dB (GS-NeRF): with the same init,
updates, schedule and loss switch, the reconstruction protocol is sufficient
and the GS light is the remaining bottleneck.  Two follow-ups narrow it
further: the Mitsuba GS emitter and the Python reference query agree per ray
(median ratio 0.999, correlation 0.98-0.9986; the earlier 1.3x was an
aggregation over bright lamp rays, §2.54), and against the authors' v1.1 GT
head mesh the NeRF and GS u48 shapes differ by 0.0003 in the global mean
but by ~14% in the one-way p95 while their relight differs by 1.81 dB (§2.55).
A u48 cross-swap (§2.56) splits the gap into 1.04-1.37 dB following the
albedo and 0.43-0.76 dB following the SDF: material-dominant but mixed.  The
same-batch timing (§2.57) puts GS at +35 s/step (forward +21, backward +14
over ~187k GS rays/step), explaining the ~25 min difference.  Against the
released HDR light (env.exr, §2.58) the near lamp is at the right direction
and only ~7% high in total flux, but its angular size is 21.9 deg against
2.11 deg (106x solid angle) and its core radiance ~100x low: the lamp is
smeared into a broad dim halo, with the surround 1.4-3.3x too bright.  The
query-level trace (§2.59) shows the forward query itself is 25 s/step
(130 us/ray over 192k rays), explaining the forward delta, while the query's
backward is only 2.85 s -- the remaining backward delta is the custom op's
AD plumbing.  The next quality change was tested against that reference in
three forward variants (§2.60-2.61): the reference core is az 175.07 /
el 45.21, r90 2.24 deg, integral [2.33/2.35/1.16]; the current light (A) has
zero flux there and the whole-sphere integral is only 8-11% high, so the
earlier "total flux close" held only in the whole-sphere convention.  B, the
lamp rotated 4.08 deg so its centroid matches the reference (width
unchanged), improves the fixed-target foreground linear error repeatably:
-29% (batch 0) and -33% (batch 1), G/B pred/obs from 1.8-2.4x to 1.3-1.7x.
C, a compact 86-Gaussian lamp filling the reference core (r90 2.62 deg,
core-integral 87% of the reference), is not repeatable: batch 0 over-brightens
5-6x while batch 1 is slightly better than B, because a compact near-field
lamp subtends a larger solid angle at surfaces close to it.  The
pre-registered gate for a short training on C is not met; the repeatable
change is B's centre alignment, and the width needs a near-field-aware
calibration.  The 4.08-deg rotation was then re-derived **from the training
images alone** (§2.63): comparing the observed bright-pixel centroid on 56
chandelier-seeing cameras with the lamp's emission-weighted projection, a
rigid rotation fitted on half the cameras returns 4.61 deg in the same
direction (held-out reprojection 16.2 -> 2.6 px; direction cosine 1.000 with
the HDR rotation), and the image-fitted lamp reproduces B's fixed-target
gain (batch 0 0.0407, batch 1 0.0949 vs A 0.0572/0.1303).  The correction is
therefore data-supported, not a GT-light artifact.  A u24->u48 paired short
training with only the lamp centre changed (§2.64) then shows the correction
does **not** transfer: relight mean 22.85 vs 22.95 dB (paired -0.10 +- 0.34,
23/60 frames better) and F-vs-NeRF -1.90 +- 0.67 dB (A: -1.81 +- 0.72, 0/60),
so the 1.81 dB gap is not explained by the 4-deg offset; the held-out
foreground moves +0.25 dB (about 1 sigma).
The same-run query profile (§2.65) puts 69% of the query in the 16-step
gather/composite loop and only 1.2% in the sort; the query is device-bound,
the 128-ray chunk makes 4 chunks per call, and raising it to 512 cuts the
query from 31.8 to 12.6 s/step (-60%) and the whole step by 19% against the
profiled 131 s (17% against the unprofiled 128 s).  A full A/512 run (§2.66)
takes the 48-update arm from 100.0 to **82.4 min** (-17.6%; 101.7 vs ~125
s/step) but does not clearly preserve quality: relight 22.78 vs 22.95 dB
(paired -0.17 +- 0.35, 12/60 frames better) and held-out foreground 21.93 vs
22.45; it remains 7.9 min slower than the NeRF arm (74.5 min).  A/128 stays
the quality baseline; chunk 512 is not adopted without a seed-replicated
check.  Letting the light take part in the fit (§2.68: a global per-channel
gain on the near lamp, everything else fixed) does not recover quality: the
gain dims the lamp to x0.66 (still falling at u48), the held-out foreground
under that light rises to 24.04, but the official-map relight is 22.79 vs
22.95 (paired -0.15 +- 0.18) and the GS-NeRF gap is unchanged (-1.96 vs
-1.81) - the light absorbs the residual instead of improving the material,
at +3.0 s/step.  A fixed-checkpoint gain scan (§2.69) attributes the +1.59 dB
almost entirely to the dimmer light: A@0.66 already gives 23.93 dB while the
light arm at gain 1.0 gives 22.63, so the material/geometry contributes only
+0.11-0.18 dB.  The training foreground error decreases monotonically as the
lamp dims to 0.037, while the object-centred background integral wants a
periphery gain of 0.35-0.60 and a whole-sphere gain of 0.86-0.88 and cannot
fill the empty core, so no global gain reconciles the domains; the global-gain
branch is closed and the next target is the near lamp's angular
distribution, constrained by multi-view background.  The multi-view lamp
measurement (§2.70) finds the observed core ~6x narrower than A in
second-moment size (centroid off by 16-21 px) but with ~80% per-view
brightness scatter; a compact lamp fitted to the images then over-illuminates
the object in the fixed-target test (MAE 0.114 vs A's 0.080, pred/obs
2.4-3.0) because the same source subtends ~2.4x more solid angle at the
object than at the cameras.  A single isotropic 3D lamp cannot explain both;
the next quantified check is the shell's periphery excess (+5.4/13.5/19.0%).  The batch-size replay of the same 192k rays (§2.62) shrinks the
480 calls to 30 for only 3.7% (68.1 -> 65.6 s, bit-identical output), so
call-level batching is a low-value lever; the per-phase split (sort, the
16-step gather loop, allocation, sync) still has to be measured inside one
real training forward, since the replay and the §2.59 device trace are
different runs and cannot be subtracted.
On the same common init the old16 shell and the near lamp are statistically
tied (22.06 vs 21.97, 10/20), so an old16 training arm is not justified.
The engineering feasibility is proven; under the current budget the quality
and speed do not support this GS replacement.  A verified GT geometry
(`shape_data.zip`) could not be downloaded in this session, so the geometry
proxies remain the v3 SDF and the visual hull.

See [docs/DESIGN.md](docs/DESIGN.md) and [docs/RESULTS.md](docs/RESULTS.md).
