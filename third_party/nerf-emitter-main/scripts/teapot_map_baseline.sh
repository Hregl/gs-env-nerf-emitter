#!/bin/bash
# Full-budget native GT envmap baseline (the far-field light assumption).
# Same protocol/data/config as the NeRF baseline, but the environment light is
# the dataset's own env.exr (authors' lookup) instead of the NeRF field.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew;D:/projPaperNew/experiments;D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"
export OPENCV_IO_ENABLE_OPENEXR=1
export TMP=D:/_tmp/tmp_drjit TEMP=D:/_tmp/tmp_drjit
unset GS_TRAIN_LIGHT GS_LIGHT_LR GS_LIGHT_OUT
PY=/d/anaconda/envs/nerfemitter/python.exe
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
exp=${object}_${emitter}_mapbase
out=outputs/synthetic/${exp}/sdf-nerfacto/v1
res=results/synthetic/${exp}/sdf-nerfacto/v1
t0=$(date +%s)
echo "=== train mapbase $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  --pipeline.env-map-path data/instant-ngp/${object}_in_${emitter}_rotated/env.exr \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations 2320 \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/teapot_mapbase_train.log 2>&1
echo "  train exit=$? wall=$(( $(date +%s) - t0 ))s"
echo "=== mesh $(date)"
$PY nerfstudio/scripts/exporter.py mi-marching-cubes \
  --load-config $out/config.yml --output-dir $res \
  > /d/projPaperNew/tools/teapot_mapbase_mesh.log 2>&1
echo "  mesh exit=$?"
for env in lythwood ballroom cathedral_prerotate; do
  mkdir -p $res/$env
  $PY nerfstudio/scripts/eval.py --load-config $out/config.yml \
    --render-output-path $res/$env --output-path $res/$env/metric.json \
    --emitter-xml-path scenes/emitters/$env/scene.xml \
    --test-data data/instant-ngp/relight_evaluate/${object}_in_$env/ \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > /d/projPaperNew/tools/teapot_mapbase_relight_$env.log 2>&1
  echo "  relight $env exit=$?"
done
echo "  total wall = $(( $(date +%s) - t0 ))s"
echo TEAPOT_MAPBASE_DONE
