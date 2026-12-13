#!/bin/bash
# §4.79 acceptance: two unmodified replays and one bmm replays of the same step.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=297
PY=/d/anaconda/envs/nerfemitter/python.exe
L=/d/projPaperNew/tools
echo "=== off1 $(date)"
PAIR_TIMING=1 $PY nerfstudio/scripts/train.py sdf-nerfacto --load-config configs/teapot_prof79_off.yml > "$L/teapot_prof79_off1.log" 2>&1; echo "  off1 exit=$?"
echo "=== off2 $(date)"
PAIR_TIMING=1 $PY nerfstudio/scripts/train.py sdf-nerfacto --load-config configs/teapot_prof79_off.yml > "$L/teapot_prof79_off2.log" 2>&1; echo "  off2 exit=$?"
echo "=== quat $(date)"
PAIR_TIMING=1 GS_QUAT_ROT=1 $PY nerfstudio/scripts/train.py sdf-nerfacto --load-config configs/teapot_prof79_quat.yml > "$L/teapot_prof79_quat.log" 2>&1; echo "  quat exit=$?"
echo PROF79_DONE
