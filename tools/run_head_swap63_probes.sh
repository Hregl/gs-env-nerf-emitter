#!/bin/bash
# §4.63 light-entry probes: four cells, environment radiance at fixed queries.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
PY=/d/anaconda/envs/nerfemitter/python.exe
S=/d/projPaperNew/experiments/head_light_swap_63.py
L=/d/projPaperNew/tools
echo "=== probe gs_gs $(date)"
$PY "$S" --host gs --light gs --tag gs_gs --probe-only > "$L/head_swap63_probe_gs_gs.log" 2>&1; echo "  exit=$?"
echo "=== probe gs_nerf $(date)"
$PY "$S" --host gs --light nerf --tag gs_nerf --probe-only > "$L/head_swap63_probe_gs_nerf.log" 2>&1; echo "  exit=$?"
echo "=== probe nerf_gs $(date)"
$PY "$S" --host nerf --light gs --tag nerf_gs --probe-only > "$L/head_swap63_probe_nerf_gs.log" 2>&1; echo "  exit=$?"
echo "=== probe nerf_nerf $(date)"
$PY "$S" --host nerf --light nerf --tag nerf_nerf --probe-only > "$L/head_swap63_probe_nerf_nerf.log" 2>&1; echo "  exit=$?"
echo PROBES_DONE
