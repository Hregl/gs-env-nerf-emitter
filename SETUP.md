# Running this project on a new machine

## What is in the repository

* `gs_env/` — the differentiable Gaussian-radiance query backend (PyTorch), the
  angular candidate index, the independent NumPy reference and the Mitsuba
  oracle.
* `experiments/`, `probe/`, `tests/` — the validation scripts (CPU/GPU).
* `docs/` — the design contract and `RESULTS.md` (all measurements).
* `third_party/nerf-emitter-main/` — the **modified NeRF Emitter fork**: the
  runnable SDF+BSDF + Mitsuba pipeline (nerfstudio, the differentiable SDF
  rendering code, the scenes/assets).  This is the copy used by every
  experiment; the upstream clones are not needed to run.
* `configs/` — the 50 run configs (copied from the original
  `outputs/.../v3/` directory so they survive the repository upload).
* `results/` — the small JSON/PNG artefacts and the environment `.pt`
  checkpoints (a few MB).
* `requirements.txt` — the CPU-side requirements of `gs_env`.

Not in the repository (too large / machine-specific): `data/`, `outputs/`,
the v3 checkpoint (444 MB), the `.venv*`, `tools/bin/`, the upstream clones.

## Portable offline copy (external drive)

The files needed to continue the experiments are on the external drive at
`E:\projPaperNew`:

* the project tree (code, `configs/`, `results/`, `docs/`);
* the Head data (`third_party/nerf-emitter-main/data/instant-ngp/` and
  `scenes/`);
* the v3 checkpoint
  (`third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt`);
* the packed `nerfemitter` conda environment
  (`E:\projPaperNew\nerfemitter_env.tar.gz`, conda-pack).

On the new machine:

```bash
# 1. keep the original absolute path so the configs/checkpoint paths stay valid
#    (otherwise edit the paths as described below)
robocopy E:\projPaperNew D:\projPaperNew /E

# 2. unpack the environment
mkdir -p D:\anaconda\envs\nerfemitter
tar -xzf E:\projPaperNew\nerfemitter_env.tar.gz -C D:\anaconda\envs\nerfemitter
D:\anaconda\envs\nerfemitter\Scripts\conda-unpack.exe
```

The environment contains mitsuba 3.4.1 (PTIR build) + drjit 0.4.4,
torch 2.0.1+cu118, tinycudann 2.0, nerfacc 0.5.2 (CUDA GPU required).  If the
environment is rebuilt instead, see the version table below.

## Environment

The pipeline runs in a conda environment `nerfemitter` (Python 3.8, CUDA) with:

| package | version |
|---|---|
| mitsuba | 3.4.1 (built from PTIR-Mitsuba, pinned `b981fb5`) |
| drjit | 0.4.4 |
| torch | 2.0.1+cu118 |
| numpy / scipy | 1.24.4 / 1.10.1 |
| tinycudann / nerfacc / cholespy | 2.0 / 0.5.2 / 0.1.6 |
| trimesh / tensorboard | 4.12.2 / 2.14.0 |

The Mitsuba build must include the custom integrators/emitters from
`differentiable-sdf-rendering/python` (the fork in this repository) and the
`nerf_emitter_op`/`gs_env_op` Dr.Jit custom ops.  The upstream references are
pinned to:

* PTIR-Mitsuba `b981fb5` — https://github.com/junkzhu/PTIR-Mitsuba
* diff-sdf `9122375` — https://github.com/gerwang/diff-sdf
* NeRF Emitter — https://github.com/gerwang/nerf-emitter (this fork is the
  working copy in `third_party/nerf-emitter-main`)

The CPU-side `gs_env` tests use the repository-level virtualenv
(`.venv`, Python 3.12, torch 2.6, numpy 2.x, pytest, opencv).

## Data

The Head scene comes from the NeRF Emitter v1.1 release:

```bash
# head.zip from https://github.com/gerwang/nerf-emitter/releases (v1.1)
unzip head.zip -d data/head
```

The pipeline expects (relative to `third_party/nerf-emitter-main/`):

```
data/instant-ngp/head_in_staircase_v2_rotated/   # 200 views, masks, env.exr
data/instant-ngp/relight_evaluate/               # 3 relight GT datasets
scenes/emitters/{ballroom,cathedral_prerotate,lythwood}/scene.xml
scenes/init_voxels/head/sdf-data-.vol
```

On Windows the simplest is to copy/junction `data/head/data/instant-ngp/*`
into `third_party/nerf-emitter-main/data/instant-ngp/` and
`data/head/scenes/*` into `third_party/nerf-emitter-main/scenes/`.

The authors' separate `shape_data.zip` (v1.1, GT/baseline geometries) was not
verified in this session; the geometry results use the v3 SDF and the
mask-based visual hull as proxies (see `docs/RESULTS.md` §2.35).

## Checkpoints

* Included: `results/head_env_final_near.pt` (the final GS light), the other
  environment `.pt` files and the per-experiment JSONs/PNGs.
* Not included: `third_party/nerf-emitter-main/outputs/...` (30 GB of runs).
  The v3 checkpoint is
  `outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt`
  (444 MB) — regenerate it with the original training config or transfer it.
  The paired-reconstruction checkpoints are
  `outputs/synthetic/pair_{nerf,gs}/sdf-nerfacto/pair/nerfstudio_models/step-000000{000,120,239}.ckpt`.

## Absolute paths

The configs in `configs/` carry the original `D:/projPaperNew/...` paths.
On a new machine edit at least:

* `pipeline.gs_env_checkpoint` — point it to `results/head_env_final_near.pt`;
* `pipeline.datamanager.dataparser.data` — the instant-ngp data path;
* `output_dir` / `load_dir` / `experiment_name` / `timestamp` — the output and
  checkpoint locations.

The eval configs pick their checkpoint by `experiment_name`/`timestamp`/
`load_step`.

## Run

```bash
# CPU-side tests
OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. .venv/Scripts/python.exe -m pytest -q

# rebuild the final GS light (needs the Head data)
OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. .venv/Scripts/python.exe experiments/build_gs_light_final.py

# paired reconstruction (from the common TSDF/flat-albedo init)
cd third_party/nerf-emitter-main
PAIRED_RESET_INIT=1 GS_MAX_DEPTH=16 EXTRA_SAVE_STEPS=0,120,240 \
  /path/to/conda/envs/nerfemitter/python.exe nerfstudio/scripts/train.py sdf-nerfacto \
  --load-config ../../configs/config_pair_gs.yml      # or config_pair_nerf.yml

# held-out + relight evaluation of the paired checkpoints
bash ../../tools/run_pair_eval.sh                     # edit the paths first

# frame-corrected MIS recheck of the GS environment candidates
EVAL_CFG=.../config_pair_nerf_s0.yml \
  /path/to/conda/envs/nerfemitter/python.exe ../../experiments/head_phase2b_mis.py
```

Important environment variables used by the pipeline patches:

* `PAIRED_RESET_INIT=1` — keep the common initial SDF/albedo on checkpoint
  load (only the environment parameters are loaded).
* `GS_MAX_DEPTH` / `GS_CANDIDATE_K` — the GS query compositing depth and
  candidate count (use 16 for the evaluations).
* `GS_NO_INDEX=1` — disable the angular index for a brute-force reference.
* `EXTRA_SAVE_STEPS` — comma-separated extra checkpoint steps.

See `docs/RESULTS.md` for what each experiment measured and the current
verdict.
