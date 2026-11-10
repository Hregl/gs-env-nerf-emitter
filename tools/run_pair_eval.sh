#!/bin/bash
# Held-out (64^2/spp1) + relight (20 frames, spp8) evals for the paired
# reconstructions at steps 0/120/239.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export OPENCV_IO_ENABLE_OPENEXR=1
export GS_MAX_DEPTH=16
PY=/d/anaconda/envs/nerfemitter/python.exe
V3=outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3
EMIT=/d/projPaperNew/data/head/scenes/emitters
DATA=data/instant-ngp/relight_evaluate

for g in pair_nerf pair_gs; do
  for st in 0 120 240; do
    tag=${g}_s${st}
    echo "=== render $tag"
    $PY nerfstudio/scripts/render.py eval --load-config $V3/config_${g}_s${st}.yml \
      --output-path results/head_eval/${tag} --output-format images \
      --image-format exr --rendered-output-names rgb --downscale-factor 8 \
      > /d/projPaperNew/tools/pair_render_${tag}.log 2>&1
    for env in ballroom cathedral_prerotate lythwood; do
      echo "=== relight $tag $env"
      mkdir -p results/head_eval/${tag}_${env}
      $PY nerfstudio/scripts/eval.py --load-config $V3/config_${g}_s${st}.yml \
        --output-path results/head_eval/${tag}_${env}/metric.json \
        --test-data ${DATA}/head_in_${env} \
        --emitter-xml-path ${EMIT}/${env}/scene.xml --spp 8 --eval-mode all \
        > /d/projPaperNew/tools/pair_eval_${tag}_${env}.log 2>&1
    done
  done
done
echo PAIR_EVAL_DONE
