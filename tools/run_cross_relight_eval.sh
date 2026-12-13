#!/bin/bash
# Cross-relight evaluation of the mixed step-239 checkpoints:
#   pair_mix_nerf_sdf_gs_alb : NeRF arm SDF   + GS arm albedo
#   pair_mix_gs_sdf_nerf_alb : GS arm SDF     + NeRF arm albedo
# Same 20 frames, same seed and the same three official env maps as the
# original relight evals; outputs metric.json next to the pair_anneal ones.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export OPENCV_IO_ENABLE_OPENEXR=1
export GS_MAX_DEPTH=16
PY=/d/anaconda/envs/nerfemitter/python.exe
CFG=/d/projPaperNew/configs
OUT=/d/projPaperNew/results/head_eval_anneal
EMIT=scenes/emitters
DATA=data/instant-ngp/relight_evaluate

for mix in pair_mix_nerf_sdf_gs_alb pair_mix_gs_sdf_nerf_alb; do
  for env in ballroom cathedral_prerotate lythwood; do
    tag=${mix}_s239
    echo "=== relight $tag $env $(date)"
    mkdir -p $OUT/${tag}_${env}
    $PY nerfstudio/scripts/eval.py --load-config $CFG/config_${mix}_s239.yml \
      --output-path $OUT/${tag}_${env}/metric.json \
      --test-data ${DATA}/head_in_${env} \
      --emitter-xml-path ${EMIT}/${env}/scene.xml --spp 8 --eval-mode all \
      > /d/projPaperNew/tools/cross_relight_${tag}_${env}.log 2>&1
    echo "  exit=$?"
  done
done
echo CROSS_RELIGHT_DONE
