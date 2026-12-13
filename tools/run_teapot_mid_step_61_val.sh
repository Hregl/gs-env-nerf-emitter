#!/bin/bash
# §4.61 validation: the 16 internal frames at two paired render seeds (1 and 2),
# original and the selected candidate light, same protocol as §4.60.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
CFG=outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u160/sdf-nerfacto/v1/eval_config.yml
FWD=/d/projPaperNew/experiments/teapot_bounded_forward_54.py
ORIG=/d/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt
CAND=/d/projPaperNew/results/teapot_mid_step_61/teapot_light_midstep.pt
LOG=/d/projPaperNew/tools

echo "=== original seed 2 $(date)"
$PY "$FWD" --light "$ORIG" --tag mid_original_s2 --config "$CFG" --load-step 2159 --seed 2 \
  > "$LOG/teapot_mid_step_61_orig_s2.log" 2>&1
echo "  exit=$?"
echo "=== candidate seed 1 $(date)"
$PY "$FWD" --light "$CAND" --tag mid_step_s1 --config "$CFG" --load-step 2159 --seed 1 \
  > "$LOG/teapot_mid_step_61_cand_s1.log" 2>&1
echo "  exit=$?"
echo "=== candidate seed 2 $(date)"
$PY "$FWD" --light "$CAND" --tag mid_step_s2 --config "$CFG" --load-step 2159 --seed 2 \
  > "$LOG/teapot_mid_step_61_cand_s2.log" 2>&1
echo "  exit=$?"
echo VALIDATION_DONE
