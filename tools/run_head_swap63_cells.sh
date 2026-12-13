#!/bin/bash
# §4.63 four cells: 16 internal frames x 2 seeds, 512^2, 64 spp.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
S=/d/projPaperNew/experiments/head_light_swap_63.py
L=/d/projPaperNew/tools
for cell in "gs gs gs_gs" "gs nerf gs_nerf" "nerf gs nerf_gs" "nerf nerf nerf_nerf"; do
  set -- $cell
  echo "=== cell $3 $(date)"
  $PY "$S" --host "$1" --light "$2" --tag "$3" > "$L/head_swap63_$3.log" 2>&1
  echo "  exit=$?"
done
echo CELLS_DONE
