#!/bin/bash
set -e
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8
PY="D:/anaconda/envs/nerfemitter/python.exe"
for h in gs nerf; do
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h --tags J256,JE256,JC256,JEC256 \
    --frames 0004,0104,0116,0128 --seeds 1 --resume --no-fp \
    --outdir /d/projPaperNew/results/head_partition_511/repro_baseline \
    --masks-dir /d/projPaperNew/results/head_partition_511/repro_baseline/masks \
    --logdir /d/projPaperNew/results/head_partition_511/logs
done
"$PY" /d/projPaperNew/experiments/head_reuse511.py
