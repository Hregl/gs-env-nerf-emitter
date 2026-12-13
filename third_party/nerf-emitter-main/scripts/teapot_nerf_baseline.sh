#!/bin/bash
# Teapot NeRF baseline (authors' "ours" path, adapted to 1 GPU).
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export OPENCV_IO_ENABLE_OPENEXR=1
PY=/d/anaconda/envs/nerfemitter/python.exe
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
timestamp=v1
out=outputs/synthetic/${object}_${emitter}/sdf-nerfacto/${timestamp}
echo "=== train $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${object}_${emitter} \
  --output-dir outputs/synthetic \
  --timestamp ${timestamp} \
  --machine.num-devices 1 \
  --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/teapot_nerf_train.log 2>&1
echo "  train exit=$?"
echo "=== mesh $(date)"
$PY nerfstudio/scripts/exporter.py mi-marching-cubes \
  --load-config $out/config.yml \
  --output-dir results/synthetic/${object}_${emitter}/sdf-nerfacto/${timestamp} \
  > /d/projPaperNew/tools/teapot_nerf_mesh.log 2>&1
echo "  mesh exit=$?"
echo "=== novel view $(date)"
$PY nerfstudio/scripts/render.py eval \
  --load-config $out/config.yml \
  --output-path results/synthetic/${object}_${emitter}/sdf-nerfacto/${timestamp}/novel_view \
  --spp 256 --spp-per-batch 64 --primal_spp_mult 1 \
  --machine.num-devices 1 --output-format images --image-format exr --denoise True \
  > /d/projPaperNew/tools/teapot_nerf_novel.log 2>&1
echo "  novel exit=$?"
for env in lythwood ballroom cathedral_prerotate; do
  echo "=== relight $env $(date)"
  $PY nerfstudio/scripts/eval.py \
    --load-config $out/config.yml \
    --render-output-path results/synthetic/${object}_${emitter}/sdf-nerfacto/${timestamp}/${env} \
    --output-path results/synthetic/${object}_${emitter}/sdf-nerfacto/${timestamp}/${env}/metric.json \
    --emitter-xml-path scenes/emitters/${env}/scene.xml \
    --test-data data/instant-ngp/relight_evaluate/${object}_in_${env}/ \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > /d/projPaperNew/tools/teapot_nerf_relight_${env}.log 2>&1
  echo "  relight exit=$?"
done
echo TEAPOT_NERF_DONE
