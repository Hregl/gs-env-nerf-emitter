#!/bin/bash
# §4.74 protocol bridge: 16 internal frames, two lights, 64 vs 256+denoise.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
S=/d/projPaperNew/experiments/head_bridge_74.py
ORIG=/d/projPaperNew/results/head_build_180/lp/head_redistributed.pt
CAND=/d/projPaperNew/results/head_row_69/head_light_row69.pt
L=/d/projPaperNew/tools
echo "=== orig74 $(date)"
$PY "$S" --light "$ORIG" --tag orig74 > "$L/head_bridge74_orig.log" 2>&1; echo "  exit=$?"
echo "=== cand74 $(date)"
$PY "$S" --light "$CAND" --tag cand74 > "$L/head_bridge74_cand.log" 2>&1; echo "  exit=$?"
echo BRIDGE74_DONE
