#!/bin/bash
# §3.9 GS-only long trajectory on Teapot (seed 43, sampled 1/16 + 2k light).
# Stages resume the previous stage's final checkpoint along the original
# 320-update schedule (2000 pretrain + 320 SDF updates):
#   u160: cont64 step-2063 -> 2160 (96 updates, crosses the u128 resolution step)
#   u320: u160   step-2159 -> 2320 (160 updates; step-2288 = u288 is kept by the
#         every-10-step save, final checkpoint step-2319)
# Each stage evaluates three-environment relight and the 20 held-out novel
# frames at effective 64 spp.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew;D:/projPaperNew/experiments;D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"
export TMP=D:/_tmp/tmp_drjit TEMP=D:/_tmp/tmp_drjit
unset GS_TRAIN_LIGHT GS_FIT_LIGHT GS_LIGHT_LR GS_LIGHT_OUT MI_FREEZE_OBJECT
export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=2 GS_CANDIDATE_K=64
export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
PY=/d/anaconda/envs/nerfemitter/python.exe
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
root=${object}_${emitter}_brightcal_s16est_s43
light=/d/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt
stage=$1

if [ "$stage" = "u160" ]; then
  base=${root}_cont64; load_step=2063; exp=${root}_u160; maxiter=2160
elif [ "$stage" = "u320" ]; then
  base=${root}_u160; load_step=2159; exp=${root}_u320; maxiter=2320
else
  echo "unknown stage $stage"; exit 2
fi

src=outputs/synthetic/${base}/sdf-nerfacto/v1/nerfstudio_models
out=outputs/synthetic/${exp}/sdf-nerfacto/v1
res=results/synthetic/${exp}/sdf-nerfacto/v1
t0=$(date +%s)
echo "=== $stage: ${base} step-${load_step} -> max ${maxiter} $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --machine.seed 43 \
  --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  --pipeline.gs-env-checkpoint ${light} \
  --load-dir ${src} --load-step ${load_step} \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations ${maxiter} \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/gs_${stage}_train.log 2>&1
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
    > /d/projPaperNew/tools/gs_${stage}_relight_$env.log 2>&1
  echo "  relight $env exit=$?"
done
PAIR_EVAL_SEED=0 PAIR_EVAL_DUMP=$res/novel_perframe64.json \
PAIR_EVAL_FLOAT_DIR=$res/novel_float64 \
$PY nerfstudio/scripts/eval.py --load-config $out/eval_config.yml --spp 16 \
  --render-output-path $res/novel_view64 --output-path $res/novel_metric64.json \
  --test-data data/instant-ngp/${object}_in_${emitter}_rotated/ \
  --load-mask True --eval-use-mask True \
  > /d/projPaperNew/tools/gs_${stage}_novel.log 2>&1
echo "  novel exit=$?"
echo "  total wall=$(( $(date +%s)-t0 ))s"
echo GS_${stage^^}_DONE
