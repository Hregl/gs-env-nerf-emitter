# §5.12 rerun commands (local, Windows Git Bash; renderer must run in third_party/nerf-emitter-main)

```bash
cd /d/projPaperNew
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11;D:/projPaperNew/Head_5_12"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="D:/anaconda/envs/nerfemitter/python.exe"

# execution package CPU tests and external audit reproduction
"$PY" Head_5_12/test512.py
"$PY" Head_5_12/audit512.py --repo . --reference Head_5_12/reference512.json --out results/head_shared_512/audit512.json

# 32 training-frame responses, four-arm fit, response closure, lights lock + host/negative checks
"$PY" experiments/head_build512.py
"$PY" Head_5_12/fit512.py --blocks results/head_shared_512/blocks --out results/head_shared_512/fit
"$PY" experiments/head_closure512.py
"$PY" experiments/head_lock512.py

# near-light integral recheck, negative rejections, GT/native mask check, fast/full route checks
cd /d/projPaperNew/third_party/nerf-emitter-main
"$PY" ../../experiments/head_calib512.py
"$PY" ../../experiments/head_reject512.py
"$PY" ../../experiments/head_maskcheck512.py
"$PY" ../../experiments/head_fastcheck512.py --host gs --frames 0004,0128
"$PY" ../../experiments/head_fastcheck512.py --host nerf --frames 0004,0128

# full-ledger verification and uncached check, 4 frames seed 1 both hosts (64 spp probe)
"$PY" ../../experiments/head_verify512.py --host gs --compare-uncached
"$PY" ../../experiments/head_verify512.py --host nerf --compare-uncached
cp ../../results/head_shared_512/validation/verify512_gs_uncached.json ../../results/head_shared_512/validation/verify512_gs.json
cp ../../results/head_shared_512/validation/verify512_nerf_uncached.json ../../results/head_shared_512/validation/verify512_nerf.json

# pre-registered plan lock (must exist before any new formal scoring; never overwrite)
# locked 2026-12-18T05:02:26Z; sha256 1a216f3ab351291497b07237ab4bc8e10d28890432a70c9dd1ebc527c6481646
cd /d/projPaperNew
"$PY" experiments/head_plan512.py

# verified reuse of old A/S/N/J/JC formal captures (protocol hashes + 4-frame replay)
cd /d/projPaperNew/third_party/nerf-emitter-main
"$PY" ../../experiments/head_reuse512.py

# optional 1-frame fast-formal renderer smoke into local smoke_diag256/ (not formal)
# "$PY" ../../experiments/head_render512.py --host gs --tags CT256,CZ256,UC256,UO256 \
#   --frames 0004 --seeds 1 --warmup 0 \
#   --outdir ../../results/head_shared_512/smoke_diag256 \
#   --masks-dir ../../results/head_shared_512/smoke_diag256/masks \
#   --logdir ../../results/head_shared_512/smoke_diag256/logs

# formal campaign: 8 pure-GS arms (one isolated process per host x arm; direct, zero NeRF queries)
for h in gs nerf; do
  for arm in SL SB SF SU; do
    "$PY" ../../experiments/head_render512.py --host $h --tags ${arm}256 \
      --lightpath D:/projPaperNew/results/head_shared_512/lights/${arm}.pt \
      --seeds 1,1001 --resume --warmup 1 \
      > ../../results/head_shared_512/logs/formal_${h}_${arm}.log 2>&1
  done
done
# formal diagnostics: per host, tag order CT,CZ,UC,UO in one process (fast_formal default)
for h in gs nerf; do
  "$PY" ../../experiments/head_render512.py --host $h --tags CT256,CZ256,UC256,UO256 \
    --seeds 1,1001 --resume --warmup 1 \
    > ../../results/head_shared_512/logs/formal_${h}_diag.log 2>&1
done

# official scoring and formal paired closure
cd /d/projPaperNew
"$PY" Head_5_12/score512.py --eval-dir results/head_shared_512/eval --out results/head_shared_512/scores512.json
"$PY" experiments/head_pairclosure512.py

# clean timing: 4-frame and 16-frame independent processes per host x base (A/J/SU/N)
cd /d/projPaperNew/third_party/nerf-emitter-main
for h in gs nerf; do
  for base in A J SU N; do
    lp="D:/projPaperNew/results/head_capacity_55/lights/A.pt"
    if [ "$base" = "SU" ]; then lp="D:/projPaperNew/results/head_shared_512/lights/SU.pt"; fi
    "$PY" ../../experiments/head_render512.py --host $h --tags ${base}256 \
      --lightpath "$lp" --frames 0004,0078,0116,0128 --seeds 1 \
      --clean --skip-npz --no-fp --resume --warmup 1 \
      --outdir D:/projPaperNew/results/head_shared_512/timing_clean \
      --masks-dir D:/projPaperNew/results/head_shared_512/timing_clean/masks \
      --logdir D:/projPaperNew/results/head_shared_512/timing_clean/logs
    "$PY" ../../experiments/head_render512.py --host $h --tags ${base}256 \
      --lightpath "$lp" --seeds 1 \
      --clean --skip-npz --no-fp --resume --warmup 1 \
      --outdir D:/projPaperNew/results/head_shared_512/timing_clean16 \
      --masks-dir D:/projPaperNew/results/head_shared_512/timing_clean16/masks \
      --logdir D:/projPaperNew/results/head_shared_512/timing_clean16/logs
  done
done
cd /d/projPaperNew
"$PY" experiments/head_timing512.py

# formal deposited-image row statistics (supplementary, post-lock helper)
"$PY" experiments/head_rowstats512.py

# analysis (post-lock thin wrapper; locked head_analyze512.py unchanged),
# pre-registered decisions, figures, manifest
"$PY" experiments/head_analyze512_run.py
"$PY" experiments/head_decision512.py
"$PY" experiments/head_plot512.py
"$PY" experiments/head_manifest512.py
```

Post-lock notes:
- `plan512.json` contains hashes of all locked scripts. No locked script was edited after lock.
- `head_analyze512_run.py` imports the locked `head_analyze512` module and replaces only
  `validation_summary()` at runtime because the locked draft assumed an older nested
  `verify512` JSON schema (the actual checker writes per-frame `checks`/`cross`/`modes`
  dictionaries). The locked `main()` and all other analysis functions are invoked unchanged.
- `head_rowstats512.py` computes the formal 16x2 deposited-image statistics (signed/abs Y,
  squared RGB/Y sums, deposited pixels) from the native formal raw renders relative to J;
  actual/selected rows and label partition come from formal diagnostic counters.
- Large raw `.npz`, masks, logs, `blocks/`, `lights/` checkpoints and `smoke_diag256/` remain
  local (gitignored under `/results/`). Do not overwrite `plan512.json` or formal evidence.
