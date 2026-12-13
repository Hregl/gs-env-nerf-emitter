# 3DGS Environment Emitter for Physics-Based Inverse Rendering

Research code for one question: **can a 3D Gaussian-splatting environment
replace the environment NeRF in neural inverse rendering, and what does that
replacement cost in quality, speed and training stability?**

The setting follows [NeRF Emitter](https://github.com/gerwang/nerf-emitter)
(Ling et al., SIGGRAPH 2023): the scene is a target object with an SDF and a
spatially varying BSDF, optimized jointly with an unknown environment light
inside a differentiable Mitsuba 3 renderer.  Here the environment light's
radiance query is rewritten as a differentiable Gaussian-splatting query
(`gs_env/`), optionally trained itself, and compared against the original
NeRF emitter on paired, pre-registered experiments.

The repository contains the full validation harness, the modified
world-facing emitter code (as a vendored fork under
`third_party/nerf-emitter-main/`), the experiment scripts and **the complete
lab notebook** (`docs/RESULTS.md`, ~12k lines, rounds §2–§4), including the
negative results.

## Headline results (formal endpoints)

| scene | readout | 3DGS env (this work) | complete NeRF env | diff |
|---|---|---:|---:|---:|
| Teapot | relight mean, 3 envs | **27.3344 dB** | 29.0995 dB | −1.77 |
| Teapot | novel views, 20 frames, 256 spp + denoise | **27.7021 dB** | 29.7005 dB | −2.00 |
| Head | relight mean, 3 envs | **26.9634 dB** | 29.7124 dB | −2.75 |
| Head | novel views, 20 frames, 256 spp + denoise | **31.2491 dB** | 34.9472 dB | −3.70 |

Complete end-to-end training walls on Teapot: **12.50 h (GS light) vs
14.29 h (NeRF light)**, so the GS arm is ~1.8x cheaper but pays ~1.8 dB of
relight quality; on Head the gap is larger.

## What was learned (selected)

* **Where the light representation matters.**  Freezing the object and
  swapping only the light shows both objects prefer the NeRF capture light
  (paired +1.99 dB GS-trained, +6.98 dB NeRF-trained).  A ray-class split
  attributes the gain to lamp-face rays (linear share ≈ 0.92), and a native
  four-class decomposition shows the 13 near-lamp Gaussians carry up to 73%
  of the foreground radiance on a no-lamp frame.
* **A correction that passed internally but failed formally.**  A per-row
  emission correction selected on training-side frames raised the internal
  foreground by +0.46 dB (GS object) and +0.65 dB (frozen NeRF object), but
  the formal 20-view novel test gave −0.66 dB.  A protocol-bridge experiment
  then showed the internal gain was mostly a 64-spp artifact: under the
  formal 256-spp protocol the same candidate gives +0.027 dB.  Internal
  low-sample screening cannot predict formal quality; the screening protocol
  was fixed accordingly.
* **Training-cost anatomy of the tail.**  On the Teapot GS trajectory the
  last 70 updates (59% of the 12.50 h) carry all of the gain (+3.23 dB,
  16/16 frames), while the preceding 90 updates are flat.  In-situ CUDA
  events attribute the end-stage step (~408 s) to the forward Gaussian query
  (71%), the query backward (23%) and the rest.  Replacing the per-candidate
  rotation-matrix contraction with an equivalent quaternion rotation is
  **bit-identical on 16.8 M real training rays** and removes **15.2%** of the
  step time.
* **Material levers that did not pay.**  Paired albedo-only updates from the
  endpoint degrade even the original-loss control; a four-cell base-color
  decomposition shows only the global channel scale helps (+0.25 dB on four
  diagnostic cameras, and its hit-point calibration is unresolved); the truth
  roughness improves the brightest 10% of pixels but lowers the full
  foreground PSNR by 0.28 dB.  These negative results are documented with
  controls in `docs/RESULTS.md` (§4.70–§4.83).

## Repository layout

```
gs_env/                        differentiable Gaussian radiance query (PyTorch),
                               angular candidate index, NumPy reference,
                               Mitsuba oracle, emitter interface
experiments/                   research scripts (346 files; §2–§4 rounds)
tools/                         launcher shells (train/eval/profile) for the
                               experiments; logs are not included
configs/                       experiment configuration files
docs/RESULTS.md                the complete lab notebook (all measurements)
docs/README_development_log.md the earlier round-by-round README (P0–P3)
SETUP.md                       environment and machine setup notes
requirements.txt               CPU-side requirements of gs_env
third_party/nerf-emitter-main/ vendored modified NeRF Emitter fork: the
                               runnable SDF+BSDF + Mitsuba pipeline.  Datasets,
                               outputs, checkpoints and upstream docs excluded
results/                       curated evidence trail: **all JSON result
                               files** plus the figures under results/phd_figs/
```

Not in the repository (large or machine-specific): the datasets
(`third_party/nerf-emitter-main/data/`), trained checkpoints (`outputs/`),
the packed conda environment, rendering `.exr`/`.npz`/`.ckpt` artifacts, and
the unrelated DiffReg prior experiments under `third_party/` (excluded).

## Running

See `SETUP.md` for the environment (Mitsuba 3.4.1 `cuda_ad_rgb`, Dr.Jit
0.4.4, torch 2.0.1+cu118, nerfstudio fork) and the data/checkpoint layout.
Every launcher under `tools/run_*.sh` names the config and log it used, and
the corresponding round in `docs/RESULTS.md` records the exact protocol and
numbers.

## Attribution and status

The pipeline, the NeRF emitter interface and the scene assets build on
[gerwang/nerf-emitter](https://github.com/gerwang/nerf-emitter) (Apache-2.0;
its LICENSE is kept in the vendored fork), Mitsuba 3 and nerfstudio.  The
Gaussian environment query, the angular index, the experiments and the
documentation in `docs/RESULTS.md` are this project's work.

This is research code: absolute paths in the configs point at
`D:/projPaperNew`, and some scripts assume the machine described in
`SETUP.md`.  No license file is currently declared for the project's own
code — add one before redistribution beyond review.
