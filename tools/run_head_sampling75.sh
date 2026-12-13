#!/bin/bash
# §4.75 A/B matrix: one frame, 64/256/1024 spp, existing sampler vs near-lamp MIS.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
S=/d/projPaperNew/experiments/head_sampling_75.py
L=/d/projPaperNew/tools
SPP=64,256,1024
echo "=== A $(date)"
unset GS_NEAR_MIS
$PY "$S" --tag A --spp "$SPP" > "$L/head_sampling75_A.log" 2>&1; echo "  A exit=$?"
echo "=== B $(date)"
GS_NEAR_MIS=1 $PY "$S" --tag B --spp "$SPP" > "$L/head_sampling75_B.log" 2>&1; echo "  B exit=$?"
echo SAMPLING75_DONE
