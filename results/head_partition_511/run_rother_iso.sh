#!/bin/bash
set -e
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8
PY="D:/anaconda/envs/nerfemitter/python.exe"
R="/d/projPaperNew/results/head_partition_511"
"$PY" /d/projPaperNew/experiments/head_r_other_iso511.py --host gs \
  --frames 0016,0054,0091,0141 > "$R/rother_iso_gs.log" 2>&1
echo "[rother] gs done $(date -u +%FT%TZ)"
"$PY" /d/projPaperNew/experiments/head_r_other_iso511.py --host nerf \
  --frames 0016,0041,0066,0116,0128 > "$R/rother_iso_nerf.log" 2>&1
echo "[rother] nerf done $(date -u +%FT%TZ)"
