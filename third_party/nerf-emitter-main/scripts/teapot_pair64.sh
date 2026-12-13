#!/bin/bash
# §3.9: continue the seed-43 paired runs from update 24 to update 64.
#   arm=gs   -> brightcal_s16est_s43 (1/16 sampled + 2k light, step-2023)
#   arm=nerf -> mappair_shared_nerf_s43 (NeRF emitter control, step-2023)
# Both resume the same step-2023 checkpoint and run 40 more updates
# (trainer steps 2024..2063, max_num_iterations 2064), keeping the original
# 320-update schedule.  Evaluation: three-environment relight (effective
# 512 spp) then the 20 held-out novel frames at effective 64 spp.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew;D:/projPaperNew/experiments;D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"
export TMP=D:/_tmp/tmp_drjit TEMP=D:/_tmp/tmp_drjit
unset GS_TRAIN_LIGHT GS_FIT_LIGHT GS_LIGHT_LR GS_LIGHT_OUT MI_FREEZE_OBJECT
PY=/d/anaconda/envs/nerfemitter/python.exe
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
arm=$1

if [ "$arm" = "gs" ]; then
  base=${object}_${emitter}_brightcal_s16est_s43
  export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=2 GS_CANDIDATE_K=64
  export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
  extra="--pipeline.gs-env-checkpoint /d/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
elif [ "$arm" = "nerf" ]; then
  base=${object}_${emitter}_mappair_shared_nerf_s43
  extra=""
else
  echo "unknown arm $arm"; exit 2
fi

exp=${base}_cont64
src=outputs/synthetic/${base}/sdf-nerfacto/v1/nerfstudio_models
out=outputs/synthetic/${exp}/sdf-nerfacto/v1
res=results/synthetic/${exp}/sdf-nerfacto/v1
t0=$(date +%s)
echo "=== continue $arm: ${base} step-2023 -> 2064 $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --machine.seed 43 \
  --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  ${extra} \
  --load-dir ${src} --load-step 2023 \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations 2064 \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/pair64_${arm}_train.log 2>&1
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
    > /d/projPaperNew/tools/pair64_${arm}_relight_$env.log 2>&1
  echo "  relight $env exit=$?"
done
PAIR_EVAL_SEED=0 PAIR_EVAL_DUMP=$res/novel_perframe64.json \
PAIR_EVAL_FLOAT_DIR=$res/novel_float64 \
$PY nerfstudio/scripts/eval.py --load-config $out/eval_config.yml --spp 16 \
  --render-output-path $res/novel_view64 --output-path $res/novel_metric64.json \
  --test-data data/instant-ngp/${object}_in_${emitter}_rotated/ \
  --load-mask True --eval-use-mask True \
  > /d/projPaperNew/tools/pair64_${arm}_novel.log 2>&1
echo "  novel exit=$?"
echo "  total wall=$(( $(date +%s)-t0 ))s"
echo PAIR64_${arm^^}_DONE
