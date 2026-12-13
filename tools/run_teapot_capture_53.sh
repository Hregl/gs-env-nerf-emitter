#!/bin/bash
# §4.53 internal capture-light views for A0 and A1.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
for arm in a0 a1; do
  echo "=== capture views $arm $(date)"
  $PY /d/projPaperNew/experiments/teapot_capture_views_53.py --arm "$arm" \
    > "/d/projPaperNew/tools/teapot_capture_53_${arm}.log" 2>&1
  echo "  exit=$?"
done
echo CAPTURE_53_DONE
