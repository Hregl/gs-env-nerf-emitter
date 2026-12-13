#!/bin/bash
# §2.47: held-out (64^2/spp1) + relight (official env maps, spp8) evals for the
# K=1 and K=16 arms at update 0 (true init), update 8 (step 7) and update 24
# (step 23).  Run after both 24-update runs have written their checkpoints.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export OPENCV_IO_ENABLE_OPENEXR=1
export GS_MAX_DEPTH=16
PY=/d/anaconda/envs/nerfemitter/python.exe
CFG=/d/projPaperNew/configs
OUT=/d/projPaperNew/results/k24_eval
EMIT=scenes/emitters
DATA=data/instant-ngp/relight_evaluate
mkdir -p "$OUT"

declare -A MANY=(
  [init]=config_pair_init_exact_s0.yml
  [k1_u8]=config_k24_k1_u8.yml
  [k1_u24]=config_k24_k1_u24.yml
  [k16_u8]=config_k24_k16_u8.yml
  [k16_u24]=config_k24_k16_u24.yml
)
for tag in init k1_u8 k1_u24 k16_u8 k16_u24; do
  cfg=${MANY[$tag]}
  echo "=== render $tag $(date)"
  $PY nerfstudio/scripts/render.py eval --load-config $CFG/$cfg \
    --output-path $OUT/$tag --output-format images \
    --image-format exr --rendered-output-names rgb --downscale-factor 8 \
    > /d/projPaperNew/tools/k24_render_${tag}.log 2>&1
  echo "  render exit=$?"
  for env in ballroom cathedral_prerotate lythwood; do
    echo "=== relight $tag $env $(date)"
    mkdir -p $OUT/${tag}_${env}
    $PY nerfstudio/scripts/eval.py --load-config $CFG/$cfg \
      --output-path $OUT/${tag}_${env}/metric.json \
      --test-data ${DATA}/head_in_${env} \
      --emitter-xml-path ${EMIT}/${env}/scene.xml --spp 8 --eval-mode all \
      > /d/projPaperNew/tools/k24_eval_${tag}_${env}.log 2>&1
    echo "  relight exit=$?"
  done
done
echo K24_EVAL_DONE
