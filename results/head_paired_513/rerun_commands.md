# §5.13 Head paired re-training: reproducible commands

Baseline: `Hregl/gs-env-nerf-emitter@214b3ce2a4f1e7dd6c355130e86895efaf3091a3`.

Run from `D:/projPaperNew` with the project environment. Every command below
clears experimental overrides and keeps the 20 sealed views closed.

```bash
export PY="D:/anaconda/envs/nerfemitter/python.exe"
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11;D:/projPaperNew/Head_5_12;D:/projPaperNew/Head_5_13"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 PYTHONIOENCODING=utf-8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset GS_ENV_CHECKPOINT
```

## 1. Package, lock and historical audit

```bash
$PY Head_5_13/test513.py
$PY Head_5_13/check513.py --repo .
$PY Head_5_13/score513.py --historical512 \
  --eval-dir results/head_shared_512/eval \
  --out results/head_paired_513/history513.json
```

Historical recompute expected: SF−Nold `-2.6464709639549255` dB,
SU−Nold `-3.221062481403351` dB, Nold mean `35.739395916461945` dB.

## 2. Plan, u0 and VJP validation

```bash
$PY experiments/head_plan513.py --write-amendments
$PY experiments/head_u0513.py
$PY experiments/head_vjp513.py          # all 7 fixed-hit/real-ray/FD/injection groups
$PY experiments/head_first_step513.py
```

Pre-registered plan: `results/head_paired_513/plan513.json`.
Post-plan source amendments: `results/head_paired_513/plan513_amendments.json`.
Direction VJP validation: `results/head_paired_513/validation_vjp513.json`.
First-step deployed vs NumPy validation: `results/head_paired_513/first_step_validation_summary.json`.

Shared u0 pretrain (already done once; resume-safe):

```bash
$PY experiments/head_train513.py --mode pretrain \
  --output-root D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_paired_513 \
  --results-root D:/projPaperNew/results/head_paired_513
```

## 3. Recoverable serial five-arm training (N → SF → SU → J → A)

```bash
$PY experiments/head_queue513.py --arms N SF SU J A \
  > results/head_paired_513/logs/queue_513.log 2>&1
```

Each arm is an independent process; failures retry from the latest saved
checkpoint + sidecar. Progress is written every 20 updates and per step in
`results/head_paired_513/logs/`. Check progress read-only:

```bash
$PY experiments/head_progress513.py
$PY experiments/head_configdiff513.py
```

## 4. Independent-process native reload evaluation (16 internal views × 2 seeds)

```bash
$PY experiments/head_eval513.py --mode all_eval
```

This spawns one new process per arm for `eval` and one fresh reload process
for the frame `0004` seed `1` replay. Per-arm logs are appended to
`results/head_paired_513/logs/run_eval_<arm>.log`. (During the interrupted
N eval, GS arms were run as `--arm <arm> --mode eval/replay` and N/Nold as a
serial pair; the outputs are identical to `--mode all_eval`.)

The consolidated provenance audit is:

```bash
$PY experiments/head_evalaudit513.py
```

Optional diagnostic for the weak shared-u0 checkpoint on two internal
frames (not an official arm):

```bash
$PY experiments/head_diag513_u0.py
```

## 5. Clean uncaptured hot timing (16 frames seed 1)

```bash
$PY experiments/head_eval513.py --mode all_timing
# optional interleaved second repeat (separate process per arm, reverse order)
$PY experiments/head_eval513.py --mode all_timing_repeat --repeat 1
```

## 6. Scoring, summary and plots

```bash
$PY Head_5_13/score513.py \
  --eval-dir results/head_paired_513/eval \
  --out results/head_paired_513/scores513.json
$PY experiments/head_summary513.py
$PY experiments/head_manifest513.py
```

Final outputs:
`results/head_paired_513/eval/{N,A,J,SF,SU,Nold}256.json`,
`results/head_paired_513/timing/{arm}_timing.json`,
`results/head_paired_513/scores513.json`,
`results/head_paired_513/summary513.json`, `summary513.md`, `plots/`.

The 20 sealed views (`0009,0019,...,0189,0198`) are never trained, rendered,
scored, tuned or exported in this round; final sealed/relighting validation is
deferred to a separate stage after the main plan is locked.
