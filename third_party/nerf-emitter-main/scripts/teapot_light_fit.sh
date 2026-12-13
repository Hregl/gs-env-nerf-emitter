#!/bin/bash
# Fit a near-field GS emitter from the training images (object frozen at the
# shared step-1999 init).  The light is the near shell (radius 1.5 GL) built
# from the map; its per-Gaussian DC emission is optimised by the photometric
# loss on the training images (MI_FREEZE_OBJECT=1).
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew;D:/projPaperNew/experiments;D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"
export OPENCV_IO_ENABLE_OPENEXR=1
export TMP=D:/_tmp/tmp_drjit TEMP=D:/_tmp/tmp_drjit
export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=2 GS_CANDIDATE_K=64
export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
export GS_FIT_LIGHT=1 MI_FREEZE_OBJECT=1
export GS_LIGHT_LR=${GS_LIGHT_LR:-0.02}
unset GS_TRAIN_LIGHT
PY=/d/anaconda/envs/nerfemitter/python.exe
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
steps=${1:-64}
init_models=outputs/synthetic/${object}_${emitter}_mappair_init/sdf-nerfacto/v1/nerfstudio_models
exp=${object}_${emitter}_lightfit
out=outputs/synthetic/${exp}/sdf-nerfacto/v1
export GS_LIGHT_OUT=${GS_LIGHT_OUT:-D:/projPaperNew/results/teapot_gs_light_fit.pt}
t0=$(date +%s)
echo "=== light fit ${steps} steps $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  --pipeline.gs-env-checkpoint ${GS_FIT_INIT:-/d/projPaperNew/results/teapot_env_gs_near4k.pt} \
  --load-dir ${init_models} --load-step 1999 \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations $((2000 + steps)) \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/teapot_lightfit_train.log 2>&1
echo "  fit exit=$? wall=$(( $(date +%s) - t0 ))s"
echo TEAPOT_LIGHTFIT_DONE
