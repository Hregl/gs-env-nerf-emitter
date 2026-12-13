#!/bin/bash
# §4.49 Head GS u320 endpoint: three-environment relight, same protocol as the
# complete Head NeRF row (eval.py defaults = effective 512 spp, official flags).
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
PY=/d/anaconda/envs/nerfemitter/python.exe
CFG=outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml
OUT=/d/projPaperNew/results/head_gs_u320/relight
DATA=data/instant-ngp/relight_evaluate
for env in lythwood ballroom cathedral_prerotate; do
  mkdir -p "$OUT/$env"
  echo "=== relight $env $(date)"
  "$PY" /d/projPaperNew/tools/head_gs_bounded_eval.py eval --load-config "$CFG" \
    --output-path "$OUT/$env/metric.json" \
    --test-data "${DATA}/head_in_${env}/" \
    --emitter-xml-path "scenes/emitters/${env}/scene.xml" \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > "/d/projPaperNew/tools/head_gs_u320_relight_${env}.log" 2>&1
  echo "  relight exit=$?"
done
echo RELIGHT_DONE
