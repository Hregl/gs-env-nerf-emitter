#!/bin/bash
# §4.70 readouts: B relight, then capture-light internal evals for both arms.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
REL=/d/projPaperNew/experiments/head_relight70.py
EV=/d/projPaperNew/experiments/head_row_eval_69.py
ORIG=/d/projPaperNew/results/head_build_180/lp/head_redistributed.pt
CAND=/d/projPaperNew/results/head_row_69/head_light_row69.pt
L=/d/projPaperNew/tools
echo "=== relight b70 $(date)"
$PY "$REL" --experiment head_alb70_b --load-step 2328 --tag b70 > "$L/head_relight70_b.log" 2>&1; echo "  exit=$?"
echo "=== eval albA70 $(date)"
$PY "$EV" --light "$ORIG" --load-dir head_alb70_a --load-step 2328 --tag albA70 > "$L/head_alb70_evalA.log" 2>&1; echo "  exit=$?"
echo "=== eval albB70 $(date)"
$PY "$EV" --light "$CAND" --load-dir head_alb70_b --load-step 2328 --tag albB70 > "$L/head_alb70_evalB.log" 2>&1; echo "  exit=$?"
echo ALB70_EVAL_DONE
