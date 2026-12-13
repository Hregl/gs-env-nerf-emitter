#!/bin/bash
# Paired 24-update object training from the same step-1999 checkpoint, varying
# only the frozen global brightness of the identical initial near shell.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew;D:/projPaperNew/experiments;D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"
export TMP=D:/_tmp/tmp_drjit TEMP=D:/_tmp/tmp_drjit
export GS_QUERY_CHUNK=8192 GS_MAX_DEPTH=2 GS_CANDIDATE_K=64
export GS_OP_FORWARD_CHUNK=65536 GS_OP_BACKWARD_CHUNK=8192
unset GS_TRAIN_LIGHT GS_FIT_LIGHT GS_LIGHT_LR GS_LIGHT_OUT MI_FREEZE_OBJECT
PY=/d/anaconda/envs/nerfemitter/python.exe
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
init_models=outputs/synthetic/${object}_${emitter}_mappair_init/sdf-nerfacto/v1/nerfstudio_models
arm=$1
if [ "$arm" = "g1" ]; then ck=/d/projPaperNew/results/teapot_env_gs_near4k_g1.pt
elif [ "$arm" = "g1555" ]; then ck=/d/projPaperNew/results/teapot_env_gs_near4k_g1555.pt
elif [ "$arm" = "fitscale" ]; then ck=/d/projPaperNew/results/teapot_gs_light_fit_fast_scaled.pt
elif [ "$arm" = "initscale" ]; then ck=/d/projPaperNew/results/teapot_env_gs_near4k_fitscale.pt
elif [ "$arm" = "g3" ]; then ck=/d/projPaperNew/results/teapot_env_gs_near4k_g3.pt
elif [ "$arm" = "fitraw" ]; then ck=/d/projPaperNew/results/teapot_gs_light_fit_fast.pt
elif [ "$arm" = "depthBm" ]; then ck=/d/projPaperNew/results/teapot_gs_near4k_depthB_matched.pt
elif [ "$arm" = "imgest" ]; then ck=/d/projPaperNew/results/teapot_gs_near4k_depthB_imgest.pt
elif [ "$arm" = "geomest" ]; then ck=/d/projPaperNew/results/teapot_geom_from_images_est.pt
elif [ "$arm" = "geomgt" ]; then ck=/d/projPaperNew/results/teapot_geom_from_images_gt.pt
elif [ "$arm" = "s16est" ]; then ck=/d/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt
else echo "unknown arm $arm"; exit 2; fi
exp=${object}_${emitter}_brightcal_${arm}${EXP_SUFFIX:-}
out=outputs/synthetic/${exp}/sdf-nerfacto/v1
res=results/synthetic/${exp}/sdf-nerfacto/v1
t0=$(date +%s)
echo "=== train $arm $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} --output-dir outputs/synthetic --timestamp v1 \
  --machine.num-devices 1 --machine.seed ${SEED:-42} --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  --pipeline.gs-env-checkpoint ${ck} \
  --load-dir ${init_models} --load-step 1999 \
  --pipeline.no-update-nerf True --save-only-latest-checkpoint False \
  --max-num-iterations 2024 \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/brightcal_${arm}_train.log 2>&1
te=$?
echo "  train exit=$te wall=$(( $(date +%s)-t0 ))s"
$PY /d/projPaperNew/tools/clean_eval_config.py $out/config.yml $out/eval_config.yml
for env in lythwood ballroom cathedral_prerotate; do
  mkdir -p $res/$env
  $PY nerfstudio/scripts/eval.py --load-config $out/eval_config.yml \
    --render-output-path $res/$env --output-path $res/$env/metric.json \
    --emitter-xml-path scenes/emitters/$env/scene.xml \
    --test-data data/instant-ngp/relight_evaluate/${object}_in_${env}/ \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > /d/projPaperNew/tools/brightcal_${arm}_relight_${env}.log 2>&1
  echo "  relight $env exit=$?"
done
PAIR_EVAL_SEED=0 PAIR_EVAL_DUMP=$res/novel_perframe64.json \
PAIR_EVAL_FLOAT_DIR=$res/novel_float64 \
$PY nerfstudio/scripts/eval.py --load-config $out/eval_config.yml --spp 16 \
  --render-output-path $res/novel_view64 --output-path $res/novel_metric64.json \
  --test-data data/instant-ngp/${object}_in_${emitter}_rotated/ \
  --load-mask True --eval-use-mask True \
  > /d/projPaperNew/tools/brightcal_${arm}_novel.log 2>&1
echo "  novel exit=$?"
echo "  total wall=$(( $(date +%s)-t0 ))s"
echo BRIGHTCAL_${arm^^}_DONE
