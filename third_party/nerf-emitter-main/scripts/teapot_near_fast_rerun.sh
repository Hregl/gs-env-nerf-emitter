#!/bin/bash
# Full rerun of the near-field path with the accelerated query.
# 24 light-fit steps + 24 joint updates from the shared step-1999, then the
# three-environment relight and the 20-frame / 64-spp novel view.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew;D:/projPaperNew/experiments;D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"
export OPENCV_IO_ENABLE_OPENEXR=1
export TMP=D:/_tmp/tmp_drjit TEMP=D:/_tmp/tmp_drjit
export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=2 GS_CANDIDATE_K=64
export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
unset GS_TRAIN_LIGHT
PY=/d/anaconda/envs/nerfemitter/python.exe
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
init_models=outputs/synthetic/${object}_${emitter}_mappair_init/sdf-nerfacto/v1/nerfstudio_models
fit_exp=${object}_${emitter}_lightfit_fast
fit_out=outputs/synthetic/${fit_exp}/sdf-nerfacto/v1
joint_exp=${object}_${emitter}_mappair_shared_gsfit_fast
joint_out=outputs/synthetic/${joint_exp}/sdf-nerfacto/v1
joint_res=results/synthetic/${joint_exp}/sdf-nerfacto/v1
LIGHT=/d/projPaperNew/results/teapot_gs_light_fit_fast.pt

echo "=== fit start $(date)"
t0=$(date +%s)
GS_FIT_LIGHT=1 MI_FREEZE_OBJECT=1 GS_LIGHT_LR=0.02 GS_LIGHT_OUT=${LIGHT} \
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${fit_exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  --pipeline.gs-env-checkpoint /d/projPaperNew/results/teapot_env_gs_near4k.pt \
  --load-dir ${init_models} --load-step 1999 \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations 2024 \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/fast_rerun_fit.log 2>&1
t1=$(date +%s)
echo "  fit exit=$? wall=$((t1-t0))s $(date)"

echo "=== joint start $(date)"
t2=$(date +%s)
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${joint_exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  --pipeline.gs-env-checkpoint ${LIGHT} \
  --load-dir ${init_models} --load-step 1999 \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations 2024 \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/fast_rerun_joint.log 2>&1
t3=$(date +%s)
echo "  joint exit=$? wall=$((t3-t2))s $(date)"

$PY /d/projPaperNew/tools/clean_eval_config.py ${joint_out}/config.yml ${joint_out}/eval_config.yml

echo "=== relight + novel $(date)"
t4=$(date +%s)
for env in lythwood ballroom cathedral_prerotate; do
  mkdir -p ${joint_res}/${env}
  $PY nerfstudio/scripts/eval.py --load-config ${joint_out}/eval_config.yml \
    --render-output-path ${joint_res}/${env} --output-path ${joint_res}/${env}/metric.json \
    --emitter-xml-path scenes/emitters/${env}/scene.xml \
    --test-data data/instant-ngp/relight_evaluate/${object}_in_${env}/ \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > /d/projPaperNew/tools/fast_rerun_relight_${env}.log 2>&1
  echo "  relight $env exit=$?"
done
PAIR_EVAL_SEED=0 PAIR_EVAL_DUMP=${joint_res}/novel_perframe64_fast.json \
PAIR_EVAL_FLOAT_DIR=${joint_res}/novel_float64_fast \
$PY nerfstudio/scripts/eval.py --load-config ${joint_out}/eval_config.yml --spp 16 \
  --render-output-path ${joint_res}/novel_view64_fast --output-path ${joint_res}/novel_metric64_fast.json \
  --test-data data/instant-ngp/${object}_in_${emitter}_rotated/ \
  --load-mask True --eval-use-mask True \
  > /d/projPaperNew/tools/fast_rerun_novel.log 2>&1
echo "  novel exit=$?"
t5=$(date +%s)
echo "  eval wall=$((t5-t4))s"
echo "  total wall=$((t5-t0))s"
echo TEAPOT_NEAR_FAST_DONE
