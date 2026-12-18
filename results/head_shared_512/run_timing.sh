#!/usr/bin/env bash
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11;D:/projPaperNew/Head_5_12"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=D:/anaconda/envs/nerfemitter/python.exe
R=D:/projPaperNew/results/head_shared_512
fail=0
for h in gs nerf; do
  for base in A J SU N; do
    lp="D:/projPaperNew/results/head_capacity_55/lights/A.pt"
    if [ "$base" = "SU" ]; then lp="$R/lights/SU.pt"; fi
    echo "[timing] start clean4 $h $base $(date)"
    $PY ../../experiments/head_render512.py --host $h --tags ${base}256 \
      --lightpath "$lp" --frames 0004,0078,0116,0128 --seeds 1 \
      --clean --skip-npz --no-fp --resume --warmup 1 \
      --outdir $R/timing_clean --masks-dir $R/timing_clean/masks \
      --logdir $R/timing_clean/logs > $R/logs/timing_clean_${h}_${base}.log 2>&1
    st=$?; echo "[timing] end clean4 $h $base exit=$st $(date)"
    if [ $st -ne 0 ]; then fail=1; break 2; fi
  done
done
if [ $fail -eq 0 ]; then
for h in gs nerf; do
  for base in A J SU N; do
    lp="D:/projPaperNew/results/head_capacity_55/lights/A.pt"
    if [ "$base" = "SU" ]; then lp="$R/lights/SU.pt"; fi
    echo "[timing] start clean16 $h $base $(date)"
    $PY ../../experiments/head_render512.py --host $h --tags ${base}256 \
      --lightpath "$lp" --seeds 1 \
      --clean --skip-npz --no-fp --resume --warmup 1 \
      --outdir $R/timing_clean16 --masks-dir $R/timing_clean16/masks \
      --logdir $R/timing_clean16/logs > $R/logs/timing_clean16_${h}_${base}.log 2>&1
    st=$?; echo "[timing] end clean16 $h $base exit=$st $(date)"
    if [ $st -ne 0 ]; then fail=1; break 2; fi
  done
done
fi
echo "TIMING_DONE fail=$fail $(date)"
