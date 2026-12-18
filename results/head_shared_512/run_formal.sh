#!/usr/bin/env bash
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11;D:/projPaperNew/Head_5_12"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=D:/anaconda/envs/nerfemitter/python.exe
R=D:/projPaperNew/results/head_shared_512
LOG=$R/logs
fail=0
for h in gs nerf; do
  for arm in SL SB SF SU; do
    echo "[driver] start $h $arm $(date)"
    $PY ../../experiments/head_render512.py --host $h --tags ${arm}256 --lightpath D:/projPaperNew/results/head_shared_512/lights/${arm}.pt --seeds 1,1001 --resume --warmup 1 > $LOG/formal_${h}_${arm}.log 2>&1
    st=$?
    echo "[driver] end $h $arm exit=$st $(date)"
    if [ $st -ne 0 ]; then fail=1; break 2; fi
  done
done
if [ $fail -eq 0 ]; then
  for h in gs nerf; do
    echo "[driver] start $h diag $(date)"
    $PY ../../experiments/head_render512.py --host $h --tags CT256,CZ256,UC256,UO256 --seeds 1,1001 --resume --warmup 1 > $LOG/formal_${h}_diag.log 2>&1
    st=$?
    echo "[driver] end $h diag exit=$st $(date)"
    if [ $st -ne 0 ]; then fail=1; fi
  done
fi
echo "DRIVER_DONE fail=$fail $(date)"
