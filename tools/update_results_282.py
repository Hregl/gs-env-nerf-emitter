p = r'D:/projPaperNew/docs/RESULTS.md'
s = open(p, encoding='utf-8').read()

# ---- 1) §2.81: denominators, dB chain, no-apportionment, corrected firefly stats
old = '''Top-1%-bright rays: relL1 0.276 (14.5% of the absolute error).  GS/map mean
ratio 0.876 (0.95 opacity and the SH decode); peak 96.1 vs 97.0.  On the same
rays the teacher light vs the map is relL1 **2.28** (corr 0.066; surface 0.850
with corr 0.115, background 2.604 with corr 0.396), and teacher vs GS is 0.769
(corr 0.081).  The teacher light is ~3x brighter than the native map in the
mean and largely uncorrelated with it on surface rays.'''
new = '''**Denominators.**  Every `relL1` in this section is
`mean|a - b| / mean|a|` over the rays of the row, where `a` is the reference
column named in the comparison (`map` for map-vs-GS and teacher-vs-map,
`teacher` for teacher-vs-GS), and the mean is over colour channels.  The
surface-row pair is therefore 0.247 / 0.850 = 3.4x when both are normalised by
the map - it is not a 76% vs 25% of two different denominators.

Top-1%-bright rays: relL1 0.276 (14.5% of the absolute error).  GS/map mean
ratio 0.876 (0.95 opacity and the SH decode); peak 96.1 vs 97.0.  On the same
rays the teacher light vs the map is relL1 **2.28** (corr 0.066; surface 0.850
with corr 0.115, background 2.604 with corr 0.396), and teacher vs GS is 0.769
(corr 0.081).  The teacher light is ~3x brighter than the native map in the
mean and largely uncorrelated with it on surface rays.'''
assert old in s
s = s.replace(old, new, 1)

old = '''map-vs-GS image MAE 0.310, corr 0.704.  Pixelwise, the shell is **dimmer** in
98% of foreground pixels (gs/map p10/p50/p90 = 0.82 / 0.86 / 0.91, matching the
per-path 0.88), and the image mean is set by ~2% of pixels where the shell
returns fireflies (~79 against a map value of ~1 and an observation of 0.25;
the top ten |GS-map| pixels are 74-79).  Those pixels carry 93-97% of the
image difference.  They are not present on the teacher-sampled paths (relL1
0.34 there), so they come from directions outside that set - BSDF-sampled or
grazing directions from surface points inside the bbox - and are a property of
the shell query, not of the per-path light.  Both map conventions land within
0.2 dB of each other; both are 5.5 dB below the teacher.  The image-level
numbers are reported for completeness; the representation-error estimate is
the same-ray table.'''
new = '''map-vs-GS image MAE 0.310, corr 0.704.  Pixelwise, the shell is **dimmer** in
98% of foreground pixels (gs/map p10/p50/p90 = 0.82 / 0.86 / 0.91, matching the
per-path 0.88).  The image mean is lifted by a 511-pixel halo (**1.86%** of the
foreground) where the shell is brighter than the map: group mean GS 17.49 vs
map 2.94, max 79.9, carrying **87.4%** of the image error and contributing
0.326 to the 0.680 foreground mean.  The group mean is far below its maximum -
if all 511 pixels sat at 79 the contribution would be 1.58, larger than the
reported mean, which they do not.  The ten largest-error pixels (GS 77.9 vs
map 1.26 on average, 9.0% of the error share) are **background paths**, and
the ten brightest (GS 79.1, map 47.6) sit inside the window; the per-sample
attribution is §2.83.

**The dB chain.**  Teacher 21.28 dB -> native map 15.57 dB is **5.71 dB**;
native map -> same-map GS 12.09 dB is **3.48 dB**.  Both replacements degrade
the foreground image, so this zero-training forward **does not apportion the
frozen arm's 13.94 dB**: it separates the light-source term (teacher vs map,
0.85 relL1 on surface rays) from the representation term (map vs GS, 0.25) but
the image is additionally moved by the material, which was fitted under the
teacher light.  Both map conventions land within 0.2 dB of each other; both
are 5.5 dB below the teacher.'''
assert old in s
s = s.replace(old, new, 1)

# ---- 2) new sections after §2.81's closing paragraph
anchor = '''representation, as the dominant term.  The shell query's oblique-direction
fireflies are a second, separate defect.
'''
add = anchor + '''
### 2.82 Light-source audit of the 13.94 dB frozen arm

**The run.**  `outputs/synthetic/teapot-unirough-0.2_bedroom_v2_gs_frozen/
sdf-nerfacto/v1/config.yml`: `gs_env_checkpoint =
results/teapot_env_gs3.pt`, `max_num_iterations 2320`, `no_update_nerf true`,
`save_only_latest_checkpoint false`; the training log prints
`GS environment: 24000 Gaussians from ...teapot_env_gs3.pt`.

**What gs3 is.**  sha256 `cb70b198...9953c`, 24,000 Gaussians, radius 10,
scale 0.12586, meta source `emitter.eval (learned NeRF field, scene frame)`;
the build log (`tools/build_gs3.log`) reports field mean [0.702, 0.626, 0.276]
and max [0.8, 0.7, 0.3] - the field is nearly flat because it was sampled at
one position.  This is the **NeRF centre-sampled shell**.

**What it is not.**  The GT-map shell `teapot_env_gs.pt` (sha256
`27629b5a...ed4d5`, 18,432 Gaussians, source `..._rotated/env.exr`, scale
0.14362) has **never been used in a training run**; it appears only in the
forward comparisons of §2.81 and in the firefly replay.  The earlier mentions
of a "GT map shell" refer to `teapot_env_gs2.pt` (built from `eval_spectrum`,
sha256 `8281ba3d...4b2e`), which was also never trained on.

**Pose handling.**  The GS branch of the emitter applies the per-view
`world_transform` (`VonMisesFisherEmitter.eval`: `p = w2c(si.p)`,
`d = w2c(-si.wi)`), i.e. exactly the transform the NeRF light received in the
same run (the rotater's 270-degree pose for view 19).  Both shells were built
in the canonical scene frame, so the pose treatment is identical across the
two light sources.

**Consequence.**  The 13.94 dB result is the **NeRF-sampled shell** arm.  A
frozen run with `teapot_env_gs.pt` is a *new* arm (map-sampled shell) and is
named separately (`..._mappair_map` / `..._mappair_gsmap` for the 24-update
pair); repeating the 2320-step frozen protocol with gs3 would be a duplicate.

### 2.83 The view-19 firefly halo, sample by sample

**Method.**  The per-sample dump was extended to record, for every sample
entering a pixel: the film position, the sampling strategy (1 emitter, 3 BSDF,
4 background/miss), the path weight `w` before the light multiply, and the light
value `Le`.  Both arms rendered view 19 at spp 32, seed 0, with the per-view
rotation, with the dump restricted to 40 target pixels (the ten largest
`|GS-map|` pixels, the ten brightest, and 20 random members of the halo).
Paths and path weights are sampler-driven, so the two arms see the same
samples.

**Representative pixels (32 samples each).**

| pixel | strategies | w (both arms) | map Le | GS Le | sum w*Le/32 (map / GS) | image (map / GS) |
|---|---|---|---|---|---|---|
| (150,265) | all 4 | 1.0 | 1.07-1.08 | 79.5-80.7 (per channel ~96/96/48) | 1.06 / 80.68 | 1.06 / 79.94 |
| (149,263) | all 4 | 1.0 | 1.13-1.17 | 76.8-77.7 | 1.12 / 77.73 | 1.19 / 77.59 |
| (151,254) window | all 4 | 1.0 | 96.04 | 94.5 (1.6% dim) | 80.03 / 79.18 | 80.03 / 78.94 |

**Where the difference appears.**  Not in the weights (identical in every
sample), not in the accumulation (`sum w*Le/32` reconstructs the image within
~1%; the small residuals are the film filter mixing neighbouring pixels), and
not in the sampling strategy (all 32 samples are background paths through the
same directions).  The difference is the **GS query itself**: at the halo
directions the map is ~1.1-1.4 while the shell returns ~80 - the full window
radiance.  The shell's angular footprint (Gaussian scale / radius ~ 0.013 rad
~ 0.7 deg, with the sigma3 support) smears the window across the map's sharp
edge; the halo pixels lie within roughly one footprint of the window border.
The window-centre pixels are reproduced to 1-2%.

**Statistics of the halo (same non-negative linear luminance).**  511 pixels
(1.86% of the foreground), group mean GS 17.49 vs map 2.94, max 79.9; the
group carries 87.4% of the total `|GS-map|` image error and 0.326 of the 0.680
foreground mean.  The ten largest-error pixels (map 1.26, GS 77.9) carry 9.0%;
the ten brightest (map 47.6, GS 79.1) 3.8%.  The earlier "~2% of pixels at
~79" would have contributed 1.58 to the mean; the actual group mean is 17.5,
so the group and the extreme pixels must be reported separately.

**Consequence for the frozen arm.**  The halo is a resolution/representation
defect of the shell query (kernel width vs a sharp map edge), separate from the
per-path light error of §2.81.  It inflates the same-map GS image by ~0.23 in
the foreground mean and is the main pixel-level difference in this forward
comparison; it does not appear on teacher-sampled paths away from the window
edge (relL1 0.34 there).  A finer shell (smaller scale / more Gaussians) or a
sharper angular support is the direct fix; it is independent of the 24-update
material question.

**Delivery condition.**  Every per-path dump now writes `<prefix>_meta.json`
with the light's `to_world` matrix, `camera_idx` and `m_scale` (and the
Gaussian count when a GS light is active), so offline queries can reproduce
the render pose (§2.80).
'''
assert anchor in s
s = s.replace(anchor, add, 1)
open(p, 'w', encoding='utf-8').write(s)
print('RESULTS.md updated')
