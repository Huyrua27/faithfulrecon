# Does allowing two stops of brightening improve sparse-view geometry?

**The two-stop model reduced foreground depth error relative to raw photos on all six new objects. The comparison with one-stop direct gain was favorable on four objects, and the comparison with the existing curve was favorable on two.** The broader prespecified geometry criterion failed. The two-stop arm merits further comparison with the existing curve. This experiment does not support replacing that curve across scenes.

## Controlled comparison

The split used six previously unused DTU objects: 105, 106, 110, 114, 118 and 122. All four arms used the same physical 12 training cameras and 3 held-out cameras, poses, shared canonical-training-photo-assisted initialization, 320×240 resolution, 6,000 reconstruction steps, and paired seeds 0, 1 and 2. The **72 vanilla 3DGS reconstructions** used the same RTX 4060 Laptop GPU and trainer. Each correction head saw the mixed-light training views and the observed anchor. Hidden same-camera canonical photos supplied image scores. Held-out depth scores used independent structured-light scans.

The previously selected signed correction uses a highlight-preserving tone curve. Both new heads multiply the frozen base's linear RGB by a single per-pixel gain capped at the available RGB headroom. They share the same 5×5 field, low-light bypass, soft correspondence support and identity anchor as the existing model. Direct one allows 0.5×–2×. Direct two allows 0.5×–4×. We refitted the two direct heads under the original four-object training recipe and selected each only on scan 24. Their learned fields can differ at gains below one stop as well. We replayed all three exports under a single hashed support map for each object and verified identical decoded pixels to their saved outputs. [Protocol](protocol.md) · [Checkpoint selection](model/model_report.md) · [Grid and support verification](fixed_support_audit.json)

## Geometry on the six objects

Lower values are better except for held-out PSNR. MAE is measured in millimetres. Premature opacity is the mean estimated opacity accumulated in front of the measured surface using a 20 mm tolerance. Each object contributes equally. The shadows column uses the secondary surface subset described below.

| Inputs to 3DGS | Full-scan MAE | Foreground MAE | Shadow-surface MAE | Foreground premature opacity | Held-out PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| Raw mixed light | 50.49 | 35.20 | 29.05 | 0.2222 | 18.86 |
| Current curve, −1/+1 stop | 47.08 | 32.83 | 26.23 | 0.1987 | 19.05 |
| Direct gain, −1/+1 stop | 48.50 | 33.28 | 24.80 | 0.1974 | 19.13 |
| Direct gain, −1/+2 stops | **41.74** | **27.32** | **21.03** | 0.2095 | **19.35** |

**Switching to direct gain at one stop.** Relative to the current curve, mean foreground MAE rose by 0.45 mm. Only 1/6 objects improved. Full-scan MAE rose by 1.42 mm. Changing the shape of the one-stop transform alone provided little geometric benefit on these scenes.

**Adding the second brightening stop.** Relative to direct one, mean foreground MAE fell by 5.96 mm and full-scan MAE fell by 6.76 mm. Each support improved on 4/6 objects (one-sided exact scene sign p = 0.344), with 2/6 objects passing all safeguards on each support. On foreground surfaces, premature opacity rose by 0.0121 on average. Relative to the current curve, mean foreground depth improved by 5.51 mm but the median object worsened by 0.57 mm. Scan 105 gained 46.68 mm, while scan 110 worsened by 11.28 mm. This explains why the favorable average coexists with four of six objects favoring the current curve.

**Comparing the complete two-stop model with raw.** Foreground MAE fell by 7.88 mm across six objects (6/6 lower, individual one-sided exact p = 0.015625). Four objects also met the 2 mm magnitude, seed consistency, coverage and opacity requirements. Scans 114 and 122 had positive mean gains but only one improving seed each. Full-scan MAE fell by 8.74 mm (5/6 lower, p = 0.1094). Across all three references and both supports, zero of six objects passed every criterion, versus four required. One of the six primary sign tests fell below 0.05. The foreground comparison with raw is an endpoint-specific result within this conjunction. [Primary geometry verdict](geometry_report.md) · [Per-object and per-seed results](comparisons.csv) · [Overall metrics](overall.csv)

![Paired geometry differences on the six transfer objects](depth_effects.png)

## Shadow recovery and clipping

At previously unseen camera positions we evaluated measured foreground surfaces observed with at least one stop of darkening and positive correction support in at least two training cameras. The secondary evaluation checked visibility against depth projected from the independent scan. It fixed 18 masks before that diagnostic accessed the model outputs. There were 206,942 qualifying rays out of 450,748 foreground rays, with valid predicted depth on every qualifying ray for every method. Two-stop correction improved shadow-surface MAE against raw on 6/6 objects, averaging 8.03 mm. Against one-stop direct gain it averaged a 3.77 mm depth improvement, alongside a 0.0126 rise in premature opacity. This subset identifies observed lighting differences and can include effects beyond cast shadows. [Surface masks and analysis](shadow_surface_results.md)

Across the eleven non-anchor input photographs per object, two-stop gain reduced sRGB RMSE from 0.105281 for both one-stop methods to 0.104825. Scan 114 accounted for most of that aggregate gain. On the registered input-photo coordinates with at least one stop of darkening and positive support, the error fell from 0.16832 for the current curve to 0.16753 for direct one and 0.16481 for direct two. The two-stop head delivered more than one stop on 3.08% of all non-anchor pixels and 7.40% of supported nonblack pixels. Capping that same trained head at one stop raised whole-image RMSE to 0.105026. This last comparison holds the learned field constant and was evaluated on the input photos only.

The benefits came with more clipping. The fraction of input pixels with a saturated channel was 0.089% for the current curve, 0.483% for direct one and 0.540% for direct two. Input VGG LPIPS was 0.19242, 0.19180 and 0.19253, respectively. While the wider direct arm had the lowest average depth MAE and highest held-out RGB PSNR, its foreground opacity was worse than either one-stop correction. [Input and gain diagnostics](model/model_report.md) · [Target-defined shadow regions](shadow_region_summary.csv)

![Fixed example showing the four input arms and the hidden same-pose target](fixed_view.png)

## Interpretation and reproducibility

The next discriminating geometry comparison would use the **same trained two-stop head** for two exports, allowing its full range in one and capping its realized gain at +1 stop in the other. This isolates the pixels receiving extra brightening from changes in the learned weights elsewhere. The comparison here evaluated the two separately fitted direct heads downstream. Additional paired seeds would help judge the large scene-specific effects.

These six objects come from one acquisition rig, one lighting schedule and one camera subset. Scan 110 is strongly reflective, and scan 114 is glossy. Both were kept under the frozen selection rule. Independent measured depth covered all six. Secondary triangulation supplied no qualifying triplet on scan 106. Restricting each pair to jointly valid rays changed the scene-level gain by at most 0.914 mm across 48 comparisons. The split and model-selection procedures did not inspect transfer geometry. [Split and material scope](../fresh_scene_staging/SPLIT.md) · [Reference calibration](../fresh_scene_staging/REFERENCE_CALIBRATION.md)

One raw scan-105 seed-0 training attempt stopped on a CUDA illegal-instruction error around iteration 3,010. We retained the failed log, reduced concurrency, and restarted that same seed with the same settings. Its complete checkpoint and held-out results passed the same audit as the other 71. Independent deterministic preprocessing replays reproduced the selected weight files, validation rows and image scores. The geometry audit verified the camera, initialization, training-input, physical-reference, checkpoint and output-map identities across the 72 finished runs and 216 held-out renders. [Retry log](retries/scan105_raw_seed0_attempt1.log) · [Reproduction commands](reproduce.md) · [Evidence archive](shadow_evidence.zip)
