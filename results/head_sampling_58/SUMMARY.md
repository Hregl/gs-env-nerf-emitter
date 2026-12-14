# Round §5.8 summary — sampling variance, residual light error, real cost

Baseline `f37a720`. Six modes, two frozen hosts, 16 internal frames, two seeds,
512² box, 256/1024/4096 spp in 64-spp batches, one plain OptiX denoise, official
metrics. 384 scored images. No training, no parameter search, no sealed views.

## Decisions (pre-registered)

- **Decision 1 (sampling shrinks the A/O gap): NOT met on either host.**
  D = G256−G1024 = +0.0416 dB (GS) / +0.0858 dB (NeRF), both below +0.20;
  D/G256 = 2.08 % / 2.49 %, far below 50 %. V does scale like 1/spp
  (V1024/V256 ≈ 0.24), but pooled ΣV/ΣM is only 0.246 %/0.021 % (A/O, GS) and
  0.332 %/0.024 % (NeRF). The gap is systematic.
- **Residual gap stable.** G1024 = +1.9563 dB (GS) / +3.3621 dB (NeRF), CI lower
  > 0, both seeds positive, 4/4 groups positive. Retain light-field-expression
  research.
- **Decision 2 (pure GS faster and better): NOT met on either host.**
  Speedup 2.76×/2.77×, peak VRAM lower, but A4096−N256 = +0.0830 dB (GS, CI
  [−1.05,+1.32], groups +0.44/−0.76/+2.90/−2.25) and −6.4125 dB (NeRF). Raw
  un-denoised images agree (N is better on both hosts).
- The official PSNR saturates at 256 spp: raw linear A PSNR rises 2.3–2.7 dB
  from 256 to 4096 spp while the official PSNR falls ~0.13 dB, because one plain
  OptiX pass hides the converged systematic error at low spp.

## Headline tables

Quality / time means over 16 frames × 2 seeds:

| host | mode | PSNR | wall s | peak MiB |
|---|---|---:|---:|---:|
| GS | A256 | 30.8115 | 1.75 | 4781 |
| GS | O256 | 32.8094 | 15.05 | 8635 |
| GS | A1024 | 30.7415 | 6.52 | 4877 |
| GS | O1024 | 32.6977 | 59.78 | 8735 |
| GS | A4096 | 30.6811 | 25.68 | 5261 |
| GS | N256 | 30.5981 | 70.83 | 6833 |
| NeRF | A256 | 29.4595 | 1.73 | 4781 |
| NeRF | O256 | 32.9075 | 14.97 | 7421 |
| NeRF | A1024 | 29.3910 | 6.51 | 4877 |
| NeRF | O1024 | 32.7532 | 59.69 | 7517 |
| NeRF | A4096 | 29.3269 | 25.62 | 5261 |
| NeRF | N256 | 35.7394 | 70.89 | 5669 |

Deltas (dB, official PSNR): G256 +1.9979/+3.4480; G1024 +1.9563/+3.3621;
D +0.0416/+0.0858; A4096−N256 +0.0830/−6.4125; A256−N256 +0.2134/−6.2799.

## Diagnostics that decide the interpretation

- **Same-ray replay** (0004/0066/0104/0166, seed 1, first 64 spp): A and O
  lights rebuilt from captured p/wi reproduce the native raw images at
  rel L1 ≤ 1.5e−7 (full and foreground); same-seed re-render 1e−12.
- **Transport-weighted N/A** on inside-ellipse object rows is 0.27–0.37
  (count-based 0.37–1.13); zero-A rows carry zero transport. N is dimmer but
  better distributed; A's top-1 % paths carry 35–52 % of |T⊙A| vs 18–34 % for N.
- **Sensor weight is not 1**: ray_weight ∈ [0,1.255]; transport uses T⊙ray_weight.
- **Same line**: A invariant (~1e−6), N changes 3–99 % at t±2 % — line invariance
  cannot be assumed for N. Rotation-only (same canonical line and camera index)
  changes N by ≤4.4e−5; camera-index-only changes N by 17–92 % (the op's rotater),
  but the formal render couples index and rotation.
- **maxt unit**: GL→canonical ratio 1.500150 = 1/(2·gs_scale); near=0,
  outside_only=False; no finite maxt in the render path.
- **Old visibility was broken**: `scene.ray_test` reports 1.000 visible on all
  probes (no SDF merge). SDF-merged visibility drops to 0.750/0.485 on
  0104/0166 and changes the dΩ-weighted N/A from 0.597/0.221 to 0.962/0.413
  (GS). This is the source of the §5.7 group-gain instability.
- **0041/0054**: 0041 = camera-direct background through the near-lamp support
  (90–96 % transport camera-direct, 33–40 % inside ellipse); 0054 = bright
  out-of-ellipse background (ellipse share ~0), N/A 13–30.
- **Sampling prefixes**: A256/A1024 raws reproduced by averages of the first
  4/16 independent batches at 3.0e−8/5.0e−8; A256 and N256 have identical p/wi/T
  fingerprints on all four batches (light switch leaves sampling unchanged).
- **Historical replay**: 32 A256/O256 records match §5.7 with ΔPSNR 0.0 and raw
  rel L1 ≤9.8e−12.

## Next step (one recommendation)

After localising the error with visible outward real-transport samples, add a
pure-GS near-lamp position×direction joint emission term supervised directly by
the training images, with a fixed-total-energy DC control. No NeRF labels or
lookup tables to the GS model; keep the original proposal, exact PDFs and MIS.

## Files

- `manifest58.json` — frozen inputs, protocol, formulas, thresholds, timing scope.
- `eval/{host}_{tag}.json` + `_lin.npz` — per-frame official metrics and float32
  raw/denoised images for A256/O256/A1024/O1024/A4096/N256.
- `scores58.json` — paired bootstrap deltas (seed 58), groups, seeds, L20.
- `summary58.json` — per-frame M/C/V by spp, tables, decisions, timings, peaks.
- `variance58.json` — local re-verification of §1 from raw images; 0041/0054 rank
  and sensitivity.
- `evidence58.json` — table provenance/errata, marginals, group gain errors.
- `replay58_{host}.json`, `waves58_*` — same-ray ledger, buckets, line/camera/
  rotation probes, maxt, chunk summaries.
- `pixels58_{host}.json` — 0041/0054 per-pixel path attribution.
- `probes58_{host}.json` — paired lamp-face probes (old vs SDF visibility).
- `prefix58.json`, `fp58/` — prefix consistency and sampling fingerprints.
- `replay58.json` — A256/O256 replay vs §5.7.
- `fig_gap58.png`, `fig_time58.png` — gap vs spp and time–quality.
- `RESULTS_58_draft.md` — identical text appended to `docs/RESULTS.md`.

## Reproduce

All commands run from `D:/projPaperNew/third_party/nerf-emitter-main` with the
launcher environment (`PYTHONPATH`, `GS_FAST_QUERY=1`, `GS_FAST_MODE=cuda_shell`,
`GS_FAST_BACKWARD=cuda`; see `experiments/launch58/`).

```
python Head_5_8/Head_5_8/test58.py
python Head_5_8/Head_5_8/audit58.py --repo D:/projPaperNew --check audit58.json --out local58.json
call experiments/launch58/vs58campaign_all.bat
python Head_5_8/Head_5_8/score58.py --eval-dir .../eval --out .../scores58.json
python experiments/head_analysis58.py
python experiments/head_figures_58.py
```

The A light is `results/head_capacity_55/lights/A.pt`, SHA256
`83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163`.
