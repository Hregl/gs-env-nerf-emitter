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
On the same common init the old16 shell and the near lamp are statistically
tied (22.06 vs 21.97, 10/20), so an old16 training arm is not justified.
The engineering feasibility is proven; under the current budget the quality
and speed do not support this GS replacement.  A verified GT geometry
(`shape_data.zip`) could not be downloaded in this session, so the geometry
proxies remain the v3 SDF and the visual hull.

See [docs/DESIGN.md](docs/DESIGN.md) and [docs/RESULTS.md](docs/RESULTS.md).
