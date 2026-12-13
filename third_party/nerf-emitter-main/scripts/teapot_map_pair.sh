#!/bin/bash
# Native GT map vs same-map GS: 24 paired Mitsuba updates from the same init.
#   arm=map    environment light = env.exr via the authors' lookup
#   arm=gsmap  environment light = teapot_env_gs.pt (shell built from the same EXR)
# Shared: init voxels, 2000-step pretrain (light-independent), optimiser state,
# 24 Mitsuba updates, 3-environment relight evaluation.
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
arm=$1
exp=${object}_${emitter}_mappair_${arm}
out=outputs/synthetic/${exp}/sdf-nerfacto/v1
res=results/synthetic/${exp}/sdf-nerfacto/v1
map=data/instant-ngp/${object}_in_${emitter}_rotated/env.exr
extra=""
if [ "$arm" = "map" ]; then
  extra="--pipeline.env-map-path ${map}"
elif [ "$arm" = "gsmap" ]; then
  export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=3 GS_CANDIDATE_K=128
  export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
  extra="--pipeline.gs-env-checkpoint /d/projPaperNew/results/teapot_env_gs.pt"
else
  echo "unknown arm $arm"; exit 2
fi
t0=$(date +%s)
echo "=== train $arm $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  ${extra} \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations 2024 \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/teapot_mappair_${arm}_train.log 2>&1
te=$?
t1=$(date +%s)
echo "  train exit=$te wall=$((t1-t0))s"
for env in lythwood ballroom cathedral_prerotate; do
  echo "=== relight $arm $env $(date)"
  mkdir -p $res/$env
  $PY nerfstudio/scripts/eval.py --load-config $out/config.yml \
    --render-output-path $res/$env --output-path $res/$env/metric.json \
    --emitter-xml-path scenes/emitters/$env/scene.xml \
    --test-data data/instant-ngp/relight_evaluate/${object}_in_$env/ \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > /d/projPaperNew/tools/teapot_mappair_${arm}_relight_$env.log 2>&1
  echo "  relight $env exit=$?"
done
t2=$(date +%s)
echo "  total wall (train + 3 relights) = $((t2-t0))s"
echo TEAPOT_MAPPAIR_${arm^^}_DONE
