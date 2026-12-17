# §5.10 reproduction commands

Environment (run from `D:/projPaperNew/third_party/nerf-emitter-main`):

```bash
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8
PY=D:/anaconda/envs/nerfemitter/python.exe
```

From repository root `D:/projPaperNew`:

```bash
# protocol packages / replication (already archived; do not overwrite old paths)
$PY Head_5_10/q510.py
node Head_5_10/check510.cjs test
node Head_5_10/check510.cjs audit results/head_coverage_510/audit510.json

# plan, Q fit, kernel checks, lock
$PY experiments/head_plan510.py
$PY experiments/head_fit510.py
$PY experiments/head_kernel_checks510.py      # both hosts; writes checks/kernel_checks510_{gs,nerf}.json
# lock must be written before any new formal scoring:
rm -f results/head_coverage_510/lights510.lock.json
$PY experiments/head_lock510.py               # preserves existing lights/Q.npz bytes, verifies contents

# baseline reproduction + fresh pure timing + old-record reuse verification
for h in gs nerf; do
  $PY experiments/head_render510.py --host $h --tags A256,O256,N256,D256,S256,J256 \
     --frames 0004,0104,0128,0166 --seeds 1 \
     --outdir D:/projPaperNew/results/head_coverage_510/repro_baseline \
     --masks-dir D:/projPaperNew/results/head_coverage_510/repro_baseline/masks \
     --nocache --resume
done
for h in gs nerf; do
  $PY experiments/head_render510.py --host $h --tags A256 --frames 0004,0104,0128,0166 \
     --seeds 1 --no-fp --nocache --resume \
     --outdir D:/projPaperNew/results/head_coverage_510/timing510/pureA_$h \
     --masks-dir D:/projPaperNew/results/head_coverage_510/timing510/masks
  $PY experiments/head_render510.py --host $h --tags Q256 --frames 0004,0104,0128,0166 \
     --seeds 1 --no-fp --nocache --resume \
     --outdir D:/projPaperNew/results/head_coverage_510/timing510/pureQ_$h \
     --masks-dir D:/projPaperNew/results/head_coverage_510/timing510/masks
done
$PY experiments/head_reuse510.py

# native closure probe (8 internal frames, seed 1, 64 spp, uncached, ledger + fingerprints + film)
$PY experiments/head_verify510.py --host gs
$PY experiments/head_verify510.py --host nerf --skip-reject

# formal campaign: new mixed modes with in-process per-row cache (both hosts, all 16 frames x 2 seeds)
for h in gs nerf; do
  $PY experiments/head_render510.py --host $h --tags M256,ME256,MC256,JE256,JC256,JEC256 \
     --outdir D:/projPaperNew/results/head_coverage_510/eval \
     --masks-dir D:/projPaperNew/results/head_coverage_510/masks --resume
done
# pure-GS Q: separate process, no fingerprint capture (pure direct path, zero NeRF queries)
for h in gs nerf; do
  $PY experiments/head_render510.py --host $h --tags Q256 --no-fp \
     --outdir D:/projPaperNew/results/head_coverage_510/eval \
     --masks-dir D:/projPaperNew/results/head_coverage_510/masks --resume
done

# cache-equivalence validation (4 frames seed 1, no cache, both hosts)
for h in gs nerf; do
  $PY experiments/head_render510.py --host $h --tags M256,ME256,MC256,JE256,JC256,JEC256 \
     --frames 0004,0104,0128,0166 --seeds 1 --nocache --resume \
     --outdir D:/projPaperNew/results/head_coverage_510/validation_uncached \
     --masks-dir D:/projPaperNew/results/head_coverage_510/validation_uncached/masks
done
$PY experiments/head_validate510.py

# official-score checker (writes new JSON files; output paths must not pre-exist)
node Head_5_10/check510.cjs core results/head_coverage_510/core_verify510.json
node Head_5_10/check510.cjs score results/head_coverage_510/score_verify510.json

# analysis, figures, tables, manifest
$PY experiments/head_analyze510.py
$PY experiments/head_figures510.py
$PY experiments/head_report510.py
$PY experiments/head_manifest510_finalize.py
```

Notes:
- `head_lock510.py` refuses to overwrite an existing lock; delete the JSON (not `lights/Q.npz`)
  before re-locking so the preserved coefficient file bytes stay identical.
- Formal mixed renderings share the in-process per-row NeRF query cache only within the same
  host/frame/seed/batch/fingerprint. All timings with the cache are experimental throughput only.
- Pure Q timing runs use `--no-fp` and `--nocache` in clean processes; N timing comes from the
  fresh four-frame `repro_baseline` N256 runs.
- Only the 16 internal frames (and the 32 calibration training frames for the Q fit) are read;
  the 20 sealed views are never accessed.
