#!/bin/bash
# §4.76 Teapot quality-vs-wall-clock: u160 / u250 / u320, formal protocol.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
S=/d/projPaperNew/experiments/teapot_curve_76.py
L=/d/projPaperNew/tools
for pair in "2160 u160" "2250 u250" "2319 u320"; do
  set -- $pair
  echo "=== $2 step $1 $(date)"
  $PY "$S" --step "$1" --tag "$2" > "$L/teapot_curve76_$2.log" 2>&1
  echo "  $2 exit=$?"
done
echo CURVE76_DONE
