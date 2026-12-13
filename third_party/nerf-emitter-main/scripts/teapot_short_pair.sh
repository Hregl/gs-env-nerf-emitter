#!/bin/bash
# Teapot short paired training: centre shell vs K=12 probe light.
# 2000 pretrain steps + 24 Mitsuba updates from the same init voxels.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew;D:/projPaperNew/experiments;D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"
export OPENCV_IO_ENABLE_OPENEXR=1
export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=3 GS_CANDIDATE_K=128
export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
export TMP=D:/_tmp/tmp_drjit TEMP=D:/_tmp/tmp_drjit
unset GS_TRAIN_LIGHT GS_LIGHT_LR GS_LIGHT_OUT
PY=/d/anaconda/envs/nerfemitter/python.exe
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
arm=$1
if [ "$arm" = "shell" ]; then GSENV=/d/projPaperNew/results/teapot_env_gs3.pt; else GSENV=/d/projPaperNew/results/teapot_probe_K12_c1.pt; fi
exp=${object}_${emitter}_short_${arm}
out=outputs/synthetic/${exp}/sdf-nerfacto/v1
res=results/synthetic/${exp}/sdf-nerfacto/v1
echo "=== train $arm $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  --pipeline.gs-env-checkpoint ${GSENV} \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations 2024 \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/teapot_short_${arm}_train.log 2>&1
echo "  train exit=$?"
for env in lythwood ballroom cathedral_prerotate; do
  echo "=== relight $arm $env $(date)"
  mkdir -p $res/$env
  $PY nerfstudio/scripts/eval.py --load-config $out/config.yml \
    --render-output-path $res/$env --output-path $res/$env/metric.json \
    --emitter-xml-path scenes/emitters/$env/scene.xml \
    --test-data data/instant-ngp/relight_evaluate/${object}_in_$env/ \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > /d/projPaperNew/tools/teapot_short_${arm}_relight_$env.log 2>&1
  echo "  relight exit=$?"
done
echo TEAPOT_SHORT_${arm^^}_DONE
