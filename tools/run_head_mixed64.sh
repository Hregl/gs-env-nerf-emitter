#!/bin/bash
# §4.64 full mixed-light diagnostics: two object hosts, 4 modes, 16 frames, 2 seeds.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
S=/d/projPaperNew/experiments/head_mixed_light_64.py
L=/d/projPaperNew/tools
echo "=== gs64 $(date)"
$PY "$S" --host gs --tag gs64 > "$L/head_mixed64_gs64.log" 2>&1; echo "  exit=$?"
echo "=== nerf64 $(date)"
$PY "$S" --host nerf --tag nerf64 > "$L/head_mixed64_nerf64.log" 2>&1; echo "  exit=$?"
echo MIXED64_DONE
