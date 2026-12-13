#!/bin/bash
# Shared-init native-map vs same-map-GS pair.
#   arm=init   -> one 2000-step pretrain, saved as the common initialisation
#   arm=map    -> resume 2000 -> 2024 with the native env.exr light
#   arm=gsmap  -> resume 2000 -> 2024 with teapot_env_gs.pt (same EXR, GS shell)
# Both arms load the SAME step-2000 checkpoint (pipeline + optimizer state).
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
map=data/instant-ngp/${object}_in_${emitter}_rotated/env.exr
arm=$1
init_models=outputs/synthetic/${object}_${emitter}_mappair_init/sdf-nerfacto/v1/nerfstudio_models

if [ "$arm" = "init" ]; then
  $PY nerfstudio/scripts/train.py sdf-nerfacto \
    --experiment-name ${object}_${emitter}_mappair_init --output-dir outputs/synthetic --timestamp v1 \
    --machine.num-devices 1 --machine.seed ${SEED:-42} --pipeline.mi-opt-config-name ${optconfig} \
    --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
    --pipeline.env-map-path ${map} \
    --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
    --max-num-iterations 2000 \
    instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
    > /d/projPaperNew/tools/teapot_mappair_init.log 2>&1
  echo "  init exit=$? (checkpoint: ${init_models})"
  exit 0
fi

exp=${object}_${emitter}_mappair_shared_${arm}${EXP_SUFFIX:-}
out=outputs/synthetic/${exp}/sdf-nerfacto/v1
res=results/synthetic/${exp}/sdf-nerfacto/v1
if [ "$arm" = "map" ]; then
  extra="--pipeline.env-map-path ${map}"
elif [ "$arm" = "nerf" ]; then
  extra=""
elif [ "$arm" = "gsmap" ]; then
  export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=3 GS_CANDIDATE_K=128
  export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
  extra="--pipeline.gs-env-checkpoint /d/projPaperNew/results/teapot_env_gs.pt"
elif [ "$arm" = "gsfit" ]; then
  export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=2 GS_CANDIDATE_K=64
  export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
  extra="--pipeline.gs-env-checkpoint ${GS_FIT_CKPT:-/d/projPaperNew/results/teapot_gs_light_fit.pt}"
else
  echo "unknown arm $arm"; exit 2
fi
t0=$(date +%s)
echo "=== resume-train $arm from step 2000 $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --machine.seed ${SEED:-42} --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  ${extra} \
  --load-dir ${init_models} --load-step 1999 \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations 2024 \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/teapot_mappair_shared_${arm}_train.log 2>&1
te=$?
t1=$(date +%s)
echo "  train exit=$te wall=$((t1-t0))s"
$PY /d/projPaperNew/tools/clean_eval_config.py $out/config.yml $out/eval_config.yml
for env in lythwood ballroom cathedral_prerotate; do
  mkdir -p $res/$env
  $PY nerfstudio/scripts/eval.py --load-config $out/eval_config.yml \
    --render-output-path $res/$env --output-path $res/$env/metric.json \
    --emitter-xml-path scenes/emitters/$env/scene.xml \
    --test-data data/instant-ngp/relight_evaluate/${object}_in_$env/ \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > /d/projPaperNew/tools/teapot_mappair_shared_${arm}_relight_$env.log 2>&1
  echo "  relight $env exit=$?"
done
PAIR_EVAL_SEED=0 PAIR_EVAL_DUMP=$res/novel_perframe64.json PAIR_EVAL_FLOAT_DIR=$res/novel_float64 $PY nerfstudio/scripts/eval.py --load-config $out/eval_config.yml --spp 16   --render-output-path $res/novel_view64 --output-path $res/novel_metric64.json   --test-data data/instant-ngp/${object}_in_${emitter}_rotated/   --load-mask True --eval-use-mask True   > /d/projPaperNew/tools/teapot_mappair_shared_${arm}_novel.log 2>&1
echo "  novel exit=$?"
echo "  total wall = $(( $(date +%s) - t0 ))s"
echo TEAPOT_MAPPAIR_SHARED_${arm^^}_DONE
