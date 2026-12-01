# Decision on the trainable correction network

**DTU development experiment, 25–26 November 2026. Decision: defer the proposed 5×5 correction-field predictor.**

Consistent physical lighting improved reconstruction on both objects. The strongest classical field left a 3.21 mm and 3.49 mm depth gap to photographs captured under canonical light. We tested whether predicting a better bounded field could close that gap. Even direct access to the correct photograph at each training camera did not yield a repeatable joint improvement over the strongest usable baseline. Only the complete canonical photographs passed the frozen rule on both scenes. No new correction network was implemented or trained.

## Primary evidence

Both scenes used 12 training views, three held-out cameras, three paired training seeds and a 6,000-iteration endpoint. Depth is mean absolute camera-Z error against the structured-light scan, in mm. Premature opacity is the mean foreground alpha contribution at the 20 mm tolerance. Lower values are better in both columns.

| Training images | Scan 1 depth | Scan 1 opacity | Scan 6 depth | Scan 6 opacity |
|---|---:|---:|---:|---:|
| Raw mixed light | 24.14 | 0.1991 | 18.50 | 0.1958 |
| Original dense global + local fit | 27.16 | 0.2287 | 18.38 | 0.1626 |
| Dense global + local, weaker regularization | **17.40** | **0.1857** | **16.11** | **0.1596** |
| Pretrained CHROMA, common anchor | 33.58 | 0.2258 | 23.65 | 0.2174 |
| Same 5×5 field fit to paired targets, original penalties | 16.98 | 0.1714 | 18.77 | 0.1855 |
| Same 5×5 field fit to paired targets, weaker penalties | 47.10 | 0.2753 | 18.28 | 0.1915 |
| Captured canonical light | **14.19** | **0.1164** | **12.62** | **0.1020** |

The weaker classical fit used one quarter of the original identity and smoothness penalties. It had the lowest mean depth error among usable methods meeting the opacity and coverage limits on both scenes. Its scan 1 gain over raw was concentrated in one seed. The other two seeds slightly favored raw, so this classical method itself failed the scan 1 two-of-three consistency requirement against raw. On scan 6 it met that requirement. Canonical input beat this comparator in depth at two seeds on scan 1 and all three on scan 6. The affine, independent enhancement and sparse-field alternatives also ran at the same endpoint. [All scene means](by_scene.csv) · [Per-seed results](by_seed.csv) · [Paired tests](paired_comparisons.csv)

On scan 1 the fresh trajectories at 1,500 / 3,000 / 6,000 iterations gave raw mean depth errors of 19.24 / 23.20 / 24.14 mm. The original dense local fit gave 17.10 / 19.21 / 27.16 mm. The canonical trajectory improved from 17.89 to 14.19 mm. Extending the optimizer with densification ending at 1,150 therefore reversed the original local field’s mean depth advantage over raw. This result is specific to these schedules. The 1,500-step rows come from the new trajectories. The previous short runs are a separate sample. [Per-camera measures](heldout_views.csv)

## Which correction failure could a network learn?

The original dense local output retained broad luminance errors exceeding half a stop across 30.2% and 32.4% of non-anchor image area on the two scans. Of those pixels, 94.7% and 91.4% lay within four pixels of a retained training match. A shortage of observations alone does not explain the residual. The location of a match does not establish a reliable canonical color there. [Match-support diagnostic](training_match_support.json)

Fitting a 5×5 field directly to the canonical training photographs reduced the pooled image RMSE from 0.1465 to 0.1248 on scan 1 and from 0.1935 to 0.1614 on scan 6 relative to the original dense local fit. Compared with the best usable classical fit, however, that paired field improved depth by only 0.42 mm on scan 1 and worsened it by 2.66 mm on scan 6. The penalty-matched field and the targeted smooth luminance correction also failed the joint criterion. A supervised coefficient fit is one optimistic diagnostic of what the field can represent. These fits do not bound every geometry-aware use of that representation. [Photometric controls](photometric_controls.csv) · [Decision values](decision.json)

We then split the full raw-to-canonical change into two complementary interventions. One applied only where the source and target were well exposed and all required channel gains lay between ¼ and 4, with a tapered boundary. The other applied the remainder. The first yielded 19.52 / 20.98 mm and the second 20.36 / 16.47 mm on scans 1 / 6. Neither cleared the criterion on both objects. The full canonical capture still did. These results leave open spatial interactions, the importance of regions outside the conservative support mask and sensitivity of 3DGS to the joint set of training images. The excluded pixels do not all represent lost signal.

The known-exposure control exposed a different failure. On non-anchor views the scalar fit tracked the added attenuation to within 0.016 and 0.020 stops after subtracting its clean-view fit. Its absolute errors were 0.65 and 0.82 stops. Calibrating with clean gains from the other object reduced those errors to 0.17 and 0.19 stops. This shows that a rig-specific clean-view bias can dominate the estimated correction. Cross-object bias subtraction requires corresponding camera poses and was evaluated as a photometric diagnostic only. [Exposure control](exposure_bias_control.json)

## Evaluator and reproducibility

Across the 90 comparison reconstructions, the audit verified 114 checkpoints and 342 held-out maps. It checked input, calibration and initialization hashes, fixed scan masks and the agreement between map-level opacity means and the reported metrics. Two further canonical technical repeats shared all 6,000 camera selections and the same sampled CUDA random states. Their positions first diverged after one optimizer update. Their 6,000-step depth errors were 11.39 and 10.91 mm. The independent reference covers about 41–56% of each full held-out frame. Per-view predicted-depth availability exceeded 99.5% of the supported scan rays throughout the comparison. [Audit](audit.json) · [Reproduction evidence](reproduction_evidence.zip)

On 144 controlled GPU injection trials, 73 met the pre-existing visibility rule. The evaluator flagged all 34 visible injections at 30–120 mm, all 28 at 5–15 mm went undetected, and none of 11 visible on-surface controls were flagged. Overall precision was 1.00 and recall was 0.55 for all visible injections. The maximum difference between the binned free-space pass and independent primitive-color contribution was 5.96 × 10⁻⁸. Near-surface artifacts and unobserved areas remain outside a reliable floater-count claim. The nine existing pipeline tests passed, and the new affine solver recovered a known transformation with mean image error falling from 11.43 to 0.11 on the 0–255 scale. [Injection trials](free_space_sweep.json) · [Implementation checks](implementation_checks.json)

## Decision and conditions for reopening

The study supports a lighting effect on geometry, validates the evaluator on its measured support, and identifies clean-view bias and a spatial luminance residual. Dense guidance reached more cameras than SIFT, but its geometry advantage depended on regularization, scene and seed. Joint-versus-sequential fitting, texture preservation across materials, broader view sparsity and precision on natural floaters remain open. The present evidence does not justify training the proposed predictor using RGB agreement or canonical image loss alone.

Reopen architecture work when a **specific, input-estimable photometric correction** demonstrates the frozen downstream geometry gain over the strongest classical method on both development settings, or when a different, independently motivated research hypothesis is proposed and tested under a new protocol. Additional random seeds or a wider predictor on their own would not resolve the current failure. The evidence supports a negative result for this proposed transition. It does not establish that all learned harmonization is ineffective.

Four prospective training objects and one validation object are staged separately from scans 1 and 6. Their 183 images, camera files, validation scan and observation mask were checked. Final test scan 15 was reserved and its data were left untouched. No scores from those objects influenced this decision. [Future scene split](future_scene_split.json) · [Protocol and amendments](protocol.md) · [Methods and limitations](interpretation.md) · [Reproduction instructions](reproduce.md)
