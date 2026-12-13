#!/bin/bash
# §4.52 endpoint evaluation for one arm (a/b): novel 20 frames (256 spp +
# denoise, official metric) and three-environment relight (effective 512 spp,
# official flags), same protocol as the Teapot GS endpoint 27.3344 / 27.7021.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
ARM=${1:?usage: run_teapot_alb_srgb_eval.sh a|b}
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
PY=/d/anaconda/envs/nerfemitter/python.exe
RUN=outputs/synthetic/teapot_alb_srgb_${ARM}_u320/sdf-nerfacto/v1
OUT=/d/projPaperNew/results/teapot_alb_srgb_${ARM}
DATA=data/instant-ngp/relight_evaluate
$PY /d/projPaperNew/tools/clean_eval_config.py "$RUN/config.yml" "$RUN/eval_config.yml"
mkdir -p "$OUT"
echo "=== novel render $(date)"
$PY nerfstudio/scripts/render.py eval --load-config "$RUN/eval_config.yml" \
  --output-path "$OUT/novel256" --spp 256 --spp-per-batch 64 --primal_spp_mult 1 \
  --output-format images --image-format exr --denoise True --hide_emitters False \
  > "/d/projPaperNew/tools/teapot_alb_srgb_${ARM}_novel_render.log" 2>&1
echo "  novel render exit=$?"
$PY /d/projPaperNew/experiments/exr_novel_metric.py --config "$RUN/eval_config.yml" \
  --exr-dir "$OUT/novel256" --out "$OUT/novel256/official.json" \
  > "/d/projPaperNew/tools/teapot_alb_srgb_${ARM}_novel_score.log" 2>&1
echo "  novel score exit=$?"
for env in lythwood ballroom cathedral_prerotate; do
  mkdir -p "$OUT/relight/$env"
  echo "=== relight $env $(date)"
  $PY nerfstudio/scripts/eval.py --load-config "$RUN/eval_config.yml" \
    --output-path "$OUT/relight/$env/metric.json" \
    --test-data "${DATA}/teapot-unirough-0.2_in_${env}/" \
    --emitter-xml-path "scenes/emitters/${env}/scene.xml" \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > "/d/projPaperNew/tools/teapot_alb_srgb_${ARM}_relight_${env}.log" 2>&1
  echo "  relight exit=$?"
done
echo EVAL_DONE_${ARM}
