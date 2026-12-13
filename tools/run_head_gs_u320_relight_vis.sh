#!/bin/bash
# §4.49 relight visual dumps: same frames and settings for both arms, linear
# float predictions (PAIR_EVAL_FLOAT_DIR), all three official environments.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
PY=/d/anaconda/envs/nerfemitter/python.exe
GS_CFG=outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml
NR_CFG=outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml
DATA=data/instant-ngp/relight_evaluate
OUT=/d/projPaperNew/results/head_gs_u320/relight_floats
for env in lythwood ballroom cathedral_prerotate; do
  for arm in gs nerf; do
    CFG=$GS_CFG; RUN="$PY /d/projPaperNew/tools/head_gs_bounded_eval.py eval"
    if [ "$arm" = nerf ]; then CFG=$NR_CFG; RUN="$PY nerfstudio/scripts/eval.py"; fi
    mkdir -p "$OUT/$arm/$env" "$OUT/$arm/$env/dump"
    echo "=== $arm $env $(date)"
    PAIR_EVAL_FLOAT_DIR="$OUT/$arm/$env/dump" $RUN --load-config "$CFG" \
      --output-path "$OUT/$arm/$env/metric.json" \
      --test-data "${DATA}/head_in_${env}/" \
      --emitter-xml-path "scenes/emitters/${env}/scene.xml" \
      --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
      --load-mask True --eval-use-mask True \
      > "/d/projPaperNew/tools/head_gs_u320_vis_${arm}_${env}.log" 2>&1
    echo "  exit=$?"
  done
done
echo VIS_DONE
