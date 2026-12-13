#!/bin/bash
# Post-training analysis for the annealed paired reconstructions.
# Run AFTER tools/run_pair_anneal_eval.sh has produced the renders/metrics:
#   held-out PSNR  -> results/eval_paired_anneal.json
#   Chamfer        -> results/geometry_pair_anneal.json
#   table          -> results/head_pair_table_anneal.json
set -u
cd /d/projPaperNew
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
PY=/d/anaconda/envs/nerfemitter/python.exe
ROOT=D:/projPaperNew/results/head_eval_anneal
EVAL=D:/projPaperNew/results/eval_paired_anneal.json
GEO=D:/projPaperNew/results/geometry_pair_anneal.json
TABLE=D:/projPaperNew/results/head_pair_table_anneal.json

echo "=== held-out PSNR"
PAIR_EVAL_ROOT=$ROOT PAIR_EVAL_JSON=$EVAL \
TAGS=pair_anneal_nerf_s0,pair_anneal_gs_s0,pair_anneal_nerf_s120,pair_anneal_gs_s120,pair_anneal_nerf_s239,pair_anneal_gs_s239 \
  $PY experiments/eval_paired.py || echo "eval_paired failed"

echo "=== geometry (Chamfer)"
PAIR_TIMESTAMP=pair_anneal PAIR_LAST_TAG=239 PAIR_LAST_STEP=239 \
PAIR_GEOM_JSON=$GEO \
  $PY experiments/geometry_pair.py || echo "geometry_pair failed"

echo "=== table"
PAIR_EVAL_ROOT=$ROOT PAIR_EVAL_JSON=$EVAL PAIR_GEOM_JSON=$GEO \
PAIR_TAG_PREFIX=pair_anneal PAIR_LAST_TAG=239 PAIR_TABLE_JSON=$TABLE \
  $PY experiments/analyze_pair.py || echo "analyze_pair failed"

echo PAIR_ANNEAL_ANALYSIS_DONE
