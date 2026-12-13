#!/bin/bash
# Held-out (64^2/spp1) + relight (20 frames, spp8) evals for the annealed
# paired reconstructions at steps 0/120/239.
#
# Paths are the ones valid on D:\projPaperNew (all data live under
# third_party/nerf-emitter-main/).  Outputs:
#   results/head_eval_anneal/<tag>/            held-out renders (64^2 exr)
#   results/head_eval_anneal/<tag>_<env>/      relight metric.json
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

mkdir -p "$OUT"

for arm in nerf gs; do
  for st in 0 120 239; do
    tag=pair_anneal_${arm}_s${st}
    echo "=== render $tag $(date)"
    $PY nerfstudio/scripts/render.py eval --load-config $CFG/config_pair_${arm}_anneal_s${st}.yml \
      --output-path $OUT/$tag --output-format images \
      --image-format exr --rendered-output-names rgb --downscale-factor 8 \
      > /d/projPaperNew/tools/pair_anneal_render_${tag}.log 2>&1
    echo "  render exit=$?"
    for env in ballroom cathedral_prerotate lythwood; do
      echo "=== relight $tag $env $(date)"
      mkdir -p $OUT/${tag}_${env}
      $PY nerfstudio/scripts/eval.py --load-config $CFG/config_pair_${arm}_anneal_s${st}.yml \
        --output-path $OUT/${tag}_${env}/metric.json \
        --test-data ${DATA}/head_in_${env} \
        --emitter-xml-path ${EMIT}/${env}/scene.xml --spp 8 --eval-mode all \
        > /d/projPaperNew/tools/pair_anneal_eval_${tag}_${env}.log 2>&1
      echo "  relight exit=$?"
    done
  done
done
echo PAIR_ANNEAL_EVAL_DONE
