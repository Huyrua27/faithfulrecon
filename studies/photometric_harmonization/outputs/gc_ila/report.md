# GC-ILA on real DTU lighting changes

**Verdict. GC-ILA improved scan 83 when its fit included the background, but neither tested support rule met the geometry criterion on both scenes.** The teammate's original nonwhite-pixel rule passed both measurements on scan 83 and neither on scan 63. The foreground-restricted adaptation passed only the scan 63 object measurement. These results support keeping GC-ILA as a reconstruction-stage comparator. They do not justify choosing its support after seeing the object or advancing the correction network on the basis of these runs. [Frozen protocol](protocol.md) · [All paired comparisons](paired_comparisons.csv)

## Primary comparison

Using foreground masks for the alignment fit was our prespecified adaptation for the local, uncomposited images. The comparator is vanilla 3DGS trained on the identical mixed physical-light photographs. A positive depth gain is a reduction in camera-Z mean absolute error against independently measured scan geometry. A positive opacity change means more Gaussian contribution appeared in front of the measured surface at a 20 mm tolerance.

| Scene and measured rays | Raw MAE, mm | GC-ILA MAE, mm | Depth gain, mm | Positive seeds | Opacity change | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Scan 63, full scan | 76.98 | 73.73 | +3.25 | 2/3 | +0.0262 | Failed opacity |
| Scan 63, object | 21.76 | 18.86 | +2.90 | 2/3 | −0.0429 | Passed |
| Scan 83, full scan | 113.89 | 118.24 | −4.35 | 2/3 | +0.0471 | Failed depth and opacity |
| Scan 83, object | 42.88 | 49.19 | −6.31 | 2/3 | +0.0736 | Failed depth and opacity |

The rule requires at least 2 mm mean improvement, at least two positive paired seeds, at most 0.005 mean opacity increase and at most 0.5 percentage points of valid-depth coverage loss. Coverage deltas were zero in all four comparisons. Each reconstruction was reduced over cameras 12, 19 and 28 before pairing seeds. The object masks are a subset of full scan support, so the four cells are related. On scan 83, positive seed counts mask a severe loss at seed 0, where object MAE rose from 25.50 to 89.11 mm. [Paired geometry figure](paired_geometry.png) · [Per-seed results](by_seed.csv) · [Per-camera results](by_camera.csv)

## What changed when the fit included background pixels?

The teammate's original rule treats a pixel as eligible for transformation if any target channel is below 0.99. The teammate applied it to white-composited images. Applied literally to our original photos, it includes much of the table and background. On scans 63 and 83, approximately 47.6% and 84.6% of channel samples entered the fit after the dark and saturation filters. The foreground-restricted arm used 28.3% and 20.0%. The two arms share the same saturation-masked loss.

| Literal GC-ILA vs. raw | Full-scan depth gain, mm | Full-scan opacity change | Object depth gain, mm | Object opacity change |
|---|---:|---:|---:|---:|
| Scan 63 | −5.27 | +0.0278 | −0.72 | −0.0174 |
| Scan 83 | +30.05 | −0.0472 | +21.07 | −0.0385 |

On scan 83 the broad fit lowered object MAE from 42.88 to 21.81 mm. It also beat the saturation-mask-only control by 16.90 mm over the full scan and 11.96 mm on the object, passing both geometry criteria against that control. On scan 63 the same rule failed both criteria against raw and the mask-only control. The difference across scenes makes background participation a candidate mechanism for testing. With two objects it cannot establish a reliable per-scene selection rule. [Scene means for every arm](by_scene.csv) · [Registration overlays](mask_registration.png)

Saturated object pixels excluded from the mixed-light loss accounted for 0.35% of training pixels on scan 63 and zero on scan 83. On scan 83 the mask-only control used a mathematically equivalent objective to vanilla, yet its mean full-scan depth differed by 13.15 mm. The experiments use different floating-point reduction orders, and the earlier pipeline documented CUDA optimization variability. The available runs cannot assign the discrepancy to one cause. It is especially important that the literal GC-ILA result on this object also exceeded the mask-only control.

## Comparison to the frozen network and clean inputs

The foreground-restricted GC-ILA arm beat the frozen predictor on full-scan geometry on scan 63, gaining 6.56 mm with lower premature opacity in the scene mean. On the foreground object the network had lower mean error, 17.22 versus 18.86 mm. On scan 83, foreground-restricted GC-ILA had 17.20 mm worse full-scan MAE than the network. Its 2.07 mm mean object gain came from only one positive seed. The literal GC-ILA arm achieved 21.81 mm object MAE on scan 83, compared with 51.26 mm for the network and 27.97 mm for frozen CHROMA. On scan 63 the same three methods achieved 22.47, 17.22 and 23.78 mm respectively. [Complete comparisons](paired_comparisons.csv)

On already-consistent canonical images, foreground-restricted GC-ILA increased scan 63 depth MAE by 16.42 mm over the full scan and 3.51 mm on the object. On scan 83 it reduced mean full-scan depth error by 5.70 mm, with a 0.0152 opacity increase. Direct held-out PSNR fell from 20.24 to 20.01 dB on scan 63 and from 22.64 to 21.10 dB on scan 83. Clean geometry and appearance can change when alignment is enabled. The registered arm's scan 63 full-scan mixed-minus-clean depth difference narrowed from 23.62 to 3.95 mm, partly because clean performance worsened. [Paired mixed-minus-clean results](mixed_minus_clean.csv) · [Unaligned held-out RGB results](reconstructions.csv)

Replaying final coefficients on the training-camera renders confirmed that the nuisance transform reduced mean absolute RGB error on eligible object pixels. For foreground-restricted fitting the errors fell from 0.0383 to 0.0250 on scan 63 and from 0.0300 to 0.0221 on scan 83. A tighter training-image fit therefore occurred even on the scan where measured object depth worsened. This diagnostic uses no new coefficient fitting. [Training-view replay](training_alignment.csv)

## Reproducibility and decision

Twenty-four new 6,000-step reconstructions cover two scenes, three seeds and four conditions. The audit also rechecked 30 saved comparator checkpoints. All 162 held-out geometry map files were verified against the fixed scan reference and measured metrics. Registered training camera centers agreed to within 0.00003 mm and the two-depth mask projection check differed by less than 0.00005 source pixels. The literal alignment function matched the teammate's reference coefficients, gradients and outputs exactly on a 24-visit numerical test. The masked SSIM check agreed within 0.000001, and all nine existing pipeline tests passed. [Implementation checks](implementation_checks.json) · [Audit](audit.json) · [Reproduction guide](reproduce.md)

The next experiment I would prioritize is a fresh paired-seed replication of the literal and foreground-restricted rules against the mask-only control on both existing scenes. Freeze both rules in advance and keep the object and full-scan criteria separate. The scan 83 gain over the control is large enough to warrant replication, and the zero-exclusion control provides a direct measure of optimizer variability. Use a new development object only after fixing the rule to transfer. Scan 15 remained sealed throughout.
