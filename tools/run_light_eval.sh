#!/bin/bash
# §2.68: held-out (64^2/spp1) + relight (official env maps, spp8) evals for the
# trainable-light arm at update 48.  The held-out render uses the trained GS
# light exported by the run (results/head_env_trained.pt); the relight evals
# replace the environment with the official maps, as in the other arms.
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
tag=light_u48
echo "=== render $tag $(date)"
$PY nerfstudio/scripts/render.py eval --load-config $CFG/config_l48_light_u48.yml \
  --output-path $OUT/$tag --output-format images \
  --image-format exr --rendered-output-names rgb --downscale-factor 8 \
  > /d/projPaperNew/tools/light_render_${tag}.log 2>&1
echo "  render exit=$?"
for env in ballroom cathedral_prerotate lythwood; do
  echo "=== relight $tag $env $(date)"
  mkdir -p $OUT/${tag}_${env}
  PAIR_EVAL_DUMP=/d/projPaperNew/results/nerf_vs_gs/${tag}_${env}_perimage.json \
  $PY nerfstudio/scripts/eval.py --load-config $CFG/config_l48_light_u48.yml \
    --output-path $OUT/${tag}_${env}/metric.json \
    --test-data ${DATA}/head_in_${env} \
    --emitter-xml-path ${EMIT}/${env}/scene.xml --spp 8 --eval-mode all \
    > /d/projPaperNew/tools/light_eval_${tag}_${env}.log 2>&1
  echo "  relight exit=$?"
done
echo LIGHT_EVAL_DONE
