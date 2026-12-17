# §5.11 Summary — Head native path partition, pure-GS JClear, far-field shell question

Baseline commit `1fe115f232d3c9d8420ac484a17fcdcc5c9a5a2b`; completed 2026-12-18.
Formal protocol: 16 internal frames × 2 seeds (1, 1001) × 256 spp, box, one plain
OptiX denoise, `eval_use_mask=True`, official `get_image_metrics_and_images`.
Both frozen step-2319 hosts (`gs`, `nerf`).  Reused old records A/S/N/J/JE/JC/JEC
were byte-verified against fresh replay (`reuse511.json`); new formal records:
JB/JR/JBC/JRC (256 images) + JClear (64 images) = 320 new images.  Locked plan:
`plan511.json` (written `2026-12-17T11:17:42Z` / `2026-12-17T19:17:42+08:00`).

## Answers to the eight questions

1. **Object-side B/R shares of real transport difference.**  Raw row Δ =
   T_pre ⊙ (N − J), Σ|Y(Δ)|: equal-frame B/E = **12.27% GS / 10.64% NeRF**,
   R/E = **87.73% / 89.36%**; pooled over frames B/E = **22.70% / 18.89%**,
   R/E = **77.30% / 81.11%**.  Deposited pixel path images (Σ|Y|):
   equal-frame B/E = **20.35% / 18.29%**, R/E = **79.65% / 81.71%**;
   pooled B/E = **38.77% / 34.38%**, R/E = **61.23% / 65.62%**.
   Raw path rows: GS B 30,692,470 / R_shell 210,159,487 / R_other 7;
   NeRF B 30,194,211 / R_shell 209,535,461 / R_other 7.
2. **How B and R split the 3.145 dB host difference.**  H(E) = **+3.1452 dB**
   = H(B) **+0.4287 dB** + H(R) **+2.7165 dB**; B explains **13.63%** and R
   **86.37%** of the object host difference.  B fails dominance (mean < 0.50,
   CI [−0.056,+1.022], not all seeds/groups); R passes dominance
   (CI [2.099,3.335], seeds +2.721/+2.711, 4/4 groups positive; H(R−B) CI low
   +1.306).  Camera C host contrast is separately +0.7321 dB [−0.190,+1.662].
   Conditional checks: no sign reversals, |H(IntBR_C)| 0.165/0.155 < 0.50,
   camera-setting changes < 0.50.
3. **Does 0116 still dominate statistics?**  No for object-side transport.
   0116 contributes **5.16% GS / 5.53% NeRF** of object raw |Y| E
   (B 4.66%/5.52%, R 5.30%/5.53%); leave-one-out changes equal-frame B/E only
   12.27→11.72 (GS) and 10.64→10.09 (NeRF), pooled B/E essentially unchanged.
   It does remain a large **camera-path** contributor: 32.44% GS / 32.39% NeRF
   of C raw |Y|.  The historical §5.10 57.47% pooled camera+object and its
   ~81% 0116 share are therefore retracted / corrected as independent errata.
4. **What path causes the severe 0128 degradation?**  The **R path**
   (object-side pure-shell/R_shell), not blocked near B and not camera C.
   At GS: J 36.322 dB; JR 27.912, JE 27.913, JRC 27.922, JEC 27.924
   (≈ −8.41 dB); JB 36.326 and JC 36.459 unchanged/improved.  At 0128 path raw
   |Y| is B 153.6 GS/143.0 NeRF, R 146,085/75,510, C 5.23M/5.23M.  On NeRF the R
   swap is only −0.407 dB (J 37.370 vs JR 36.963; N itself 39.537).
5. **Does blocked near light cause unintended occlusion?**  Yes for a small
   co-visible-shell subclass: GS **465,774 / 30,692,470 = 1.52%** of B rows
   (NeRF **557,121 / 30,194,211 = 1.85%**) are near→shell (`B_with_shell`), where
   the blocked near hit still occupies top-2 and attenuates beta; 98.48%/98.15%
   of B are two-near rows; B_shell_to_near and single_near are zero.  JClear's
   actual changed-light split (4 probe frames, 64 spp, seed 1): object
   Σ|Y| **10.29 GS / 10.33 NeRF** (21.0% of total changed 48.93/48.97) vs camera
   **38.64 / 38.64** (79.0%); object Σ Δrgb² 0.063/0.058 vs camera 10.94;
   object max|Δ| 0.059/0.046 vs camera 0.173; object+camera closure ~0.
6. **JClear effects on official metrics / bands / speed.**  JClear−J PSNR:
   GS **−0.01775 dB** CI [−0.0440,−0.0022], NeRF **−0.00441 dB**
   CI [−0.0064,−0.0024]; both fail rule 2 (threshold +0.20; MAE up
   +1.40e-5/+2.19e-5; LPIPS up +1.79e-5/+5.0e-6).  JClear−A: PSNR
   **+1.5745 dB** [+0.8859,+2.2899] GS / **+1.8740 dB** [+1.2087,+2.5893] NeRF;
   MAE −0.004258 / −0.007919; LPIPS −0.000204 GS / **+0.000065** NeRF.
   L20 core/ring15 MSE: GS 350,140/2,584 (A 583,222/11,234; ratios
   **0.600/0.230**), NeRF 350,840/2,584 (ratios **0.602/0.230**), ring5
   11,244 (0.212×A).  Clean hot: A 1.862/1.859 s, JClear 2.246/2.172 s
   (ratio **1.206/1.169 ≤ 1.25**), N/JClear hot **31.85/32.95 ≥ 1.5**;
   peak full MiB JClear 7,468/6,246 vs A 7,482/6,244.  Rule 4 passes all GS
   gates but NeRF LPIPS mean is +6.53e-5 (>0), so candidate fails both hosts.
7. **Enough evidence to enter far-field shell optimization?**  R_other is not
   exactly zero (7 rows/host), so the pre-registered rule 1 isolation was done
   natively: protocol PSNR impact of R_other-only native renders is
   **1.9e-6 dB GS / 4.35e-6 dB NeRF** (max image 6.5e-5/1.13e-4 dB), host
   contrast shift bound 6.3e-6 dB, dominance unchanged.  Therefore shell
   attribution is allowed and R/shell is established as the dominant host
   difference source.  However the pre-registered next-route priority (rule 3)
   selects shared GS representation because camera JC−J is robust on both hosts
   and object B/R has no common gain.
8. **Most worthwhile pure-GS direction now.**  **Shared GS representation for
   training background and object illumination simultaneously** (rule 3;
   JC−J official PSNR +0.722 GS / +1.282 NeRF, MAE and LPIPS down both hosts;
   object B/R no common positive gain; B −0.502/−0.073, R −1.032/+1.685).
   JClear is not adopted (rule 2 fails; rule 4 fails NeRF LPIPS); fix near-lamp
   shell/R_other only after that shared-representation route, using training-image
   supervision only, never N as shared target.

## Key verification gates

* `jclear_validation.json` pass=true: 40k rays; keep-true 16,024 bitwise exact
  (maxabs 0); keep-false 23,976 ids/valid/output vs independent shell-only
  brute reference rel L1 4.16e-16; 3,008 no-valid-near bitwise; fallback 914
  keep-false; roundtrip/repeat/module-restore true; nested/bad-key rejected.
* `jclear_calib.json` all_ok=true: 32 calibration frames, 256 origins,
  seed 5901 main max rel err 1.82e-16 ≤1e-5; seed 5902 independent 2.99e-3 ≤1%.
* `jclear_categories.json` pass=true: 120 each shell_near, empty, two_near,
  near_shell, shell_only, near_only; 240 fallback keep-false; 200 keep-true;
  ids/valid equal brute ref; output rel L1 3.58e-16; keep-true bitwise true.
* `validation511.json` all_ok=true: uncached 4 frames seed1 both hosts vs formal
  cached rows: raw full/fg rel L1 2.36e-11–4.56e-11, den 0, PSNR/LPIPS diff 0,
  source/partition/fingerprints equal, uncached native rows = selected N rows,
  zero cache hits.
* `closure511_{gs,nerf}.json` all frames pass: raw identities rel L1 ≤2.52e-8,
  same-path residuals ≤4.30e-9, film reconstruction ≤1.27e-7, route maxabs 0,
  labels/T equal, strategy mismatch 0.  Old-vs-new outside near counts match
  for GS (1,960,393) and all NeRF frames except frame 0104 (**1 row** =
  159,335 old vs 159,334 new; old `p_agree inside_agree=False` with
  maxabs P 1.99e-8 boundary re-migration, actual native outside excludes the
  flipped row).
* `reject511.json` all_raised=true: shuffled_idx, wrong_direction_key,
  B_R_overlap, lost_rows, tampered_keep, wrong_camera all raise; setup and
  uncached recompute do not; corrected rerun documented (original run_case
  overwrote reject with set_tag default; fixed wrapper `head_reject511.py`).
* `reuse511.json` all_ok=true: old A/S/N/J/JE/JC/JEC protocol/hash verified and
  J/JE/JC/JEC fresh replay raw/den rel L1 ≤8.2e-11, PSNR diff ≤1.14e-5 dB,
  LPIPS diff ≤1.65e-6; records copied byte-identically.
* `manifest511.json` final_all_ok=true (re-run after fixes); plan inputs
  unchanged; 24 formal eval records (12 tags ×2 hosts) all valid; no sealed
  views read.

## Local-only large data

Raw `.npz`, compiled `jclear_build`, logs, masks, `repro_baseline`,
`validation_uncached`, `jclear_split`, `rother_iso` raw arrays remain local
under `results/head_partition_511/` (gitignored).  Curated JSON/scripts/report/
figure/manifest are committed.
