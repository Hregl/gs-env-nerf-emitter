# Round 5.14 run commands (baseline commit 74c6a6c)

All commands run from `D:/projPaperNew` with the project Python:

```bash
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11;D:/projPaperNew/Head_5_12;D:/projPaperNew/Head_5_13;D:/projPaperNew/Head_5_14"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset GS_ENV_CHECKPOINT
PY=D:/anaconda/envs/nerfemitter/python.exe
OUT=results/head_generalization_514
```

## 1. CPU package tests and historical audit

```bash
$PY Head_5_14/test514.py > $OUT/logs/test514.log 2>&1
$PY Head_5_14/audit514.py --repo . --reference Head_5_14/reference513.json --out $OUT/audit513.json > $OUT/logs/audit514_cpu.log 2>&1
```

## 2. Plan/lock before first test-image access; source/config audit and internal replay

```bash
$PY experiments/head_plan514.py
$PY experiments/head_audit514.py > $OUT/logs/audit514_full.log 2>&1
```

Outputs: `plan514.json`, `lock514.json`, `plan514_amendments.json`, `lock514_sources.json`,
`audit514_full.json`, `replay513/{N,Nold,SF,SU}.json`.

## 3. Formal novel-view evaluation (six independent fresh processes)

Protocol: 512×512, effective 256 spp (4×64), box, power_of_two=False,
primal_spp_mult=1, raw linear average then one plain OptiX denoise (no G-buffer),
eval_use_mask=True, seeds 0 and 1000 with sequences [0,1,2,3] and [1000,1001,1002,1003],
fixed 20 held-out views. Whitelist guard installed per process; training cache disabled.

```bash
for arm in A J SF SU; do
  $PY experiments/head_eval514.py --arm $arm > $OUT/logs/novel_${arm}.log 2>&1
done
for arm in Nold N; do
  $PY experiments/head_eval514.py --arm $arm > $OUT/logs/novel_${arm}.log 2>&1
done
```

Technical smoke checks (archived in `smoke_archive/` and `logs_smoke_*.log`):
Nold and SF frame 0009 seed 0; N frame 0009 seed 0; SF lythwood official relight.

## 4. Independent EXR replays, novel scoring/archive

```bash
$PY experiments/head_verify514.py --all
$PY Head_5_14/score514.py --input $OUT/export --novel-only --out $OUT/novel514.json
```

## 5. Formal three-environment relight (after novel archive)

Official `nerfstudio/scripts/eval.py` `ComputePSNR.main` path, XML environment,
base 128 × primal_spp_mult 4 = 512 spp, spp_per_batch 256, power_of_two=False,
denoise=False, seed 0, mock_zero_rotation=True, pre_mult_mask=False, eval_mode=all,
load_mask=True, eval_use_mask=True, six arms × three official envs; fresh process
per (arm, env); capture-light GS env and NeRF op cleared and checked zero.

```bash
$PY experiments/head_relight514.py --all
$PY Head_5_14/score514.py --input $OUT/export --out $OUT/scores514.json
```

## 6. Summary, figures, provenance, manifest

```bash
$PY experiments/head_summary514.py
$PY experiments/head_configdiff514.py
$PY experiments/head_manifest514.py
```
