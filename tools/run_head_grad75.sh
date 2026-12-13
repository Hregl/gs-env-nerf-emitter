#!/bin/bash
# §4.75 reading 2: base-color gradients (reference = A at 16x64 spp; arms at 64 spp).
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
S=/d/projPaperNew/experiments/head_grad_75.py
L=/d/projPaperNew/tools
echo "=== ref $(date)"
unset GS_NEAR_MIS
$PY "$S" --tag ref --spp 64 --seeds 16 > "$L/head_grad75_ref.log" 2>&1; echo "  ref exit=$?"
echo "=== A64 $(date)"
$PY "$S" --tag A64 --spp 64 --seeds 1 > "$L/head_grad75_A64.log" 2>&1; echo "  A exit=$?"
echo "=== B64 $(date)"
GS_NEAR_MIS=1 $PY "$S" --tag B64 --spp 64 --seeds 1 > "$L/head_grad75_B64.log" 2>&1; echo "  B exit=$?"
echo GRAD75_DONE
