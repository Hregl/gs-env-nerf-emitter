#!/bin/bash
# §4.72 step 1: per-pixel lamp-face swap accounting on all 16 internal frames.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
S=/d/projPaperNew/experiments/head_mixed_light_64.py
L=/d/projPaperNew/tools
FR=0004,0016,0028,0041,0054,0066,0078,0091,0104,0116,0128,0141,0154,0166,0178,0191
echo "=== p72 $(date)"
$PY "$S" --host gs --tag p72 --modes base,shellgs,lamp_nerf --seeds 1 \
  --lin-frames "$FR" > "$L/head_penumbra72_render.log" 2>&1
echo "  exit=$?"
echo PENUMBRA72_RENDER_DONE
