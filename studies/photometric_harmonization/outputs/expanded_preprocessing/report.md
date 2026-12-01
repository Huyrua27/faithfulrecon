# Can better input photographs improve sparse-view 3DGS geometry?

**Yes for actual canonical-light photographs on all six new DTU scenes. The learned signed 5×5 correction improved input-image RMSE on every scene against raw inputs, but its foreground depth error averaged 34.64 mm versus 34.60 mm for raw.** The joint geometry criterion passed on zero of six scenes against both raw and the earlier selective CNN. This result supports pursuing input harmonization as a research direction and keeping the current signed correction experimental.

## What changed

The earlier frozen network predicts how much of a classical exposure, color and local gain correction to keep. It can suppress a proposed change. We added a small head that can brighten or darken the supported image region in either direction. It predicts 25 scalars per view from appearance, classical correction and evidence from matching neighboring views, and interpolates them over the input photograph. The correction preserves the observed reference view. It adds 11,089 parameters. The network exported ordinary RGB files for reconstruction. The 3DGS loss, optimization, densification schedule, renderer and camera settings were identical across arms. [Model and validation report](../tone_residual/report.md)

Scans 2, 4, 13 and 38 supplied preprocessing training examples. Only scan 24 selected the weights. The six transfer scenes were 37, 40, 55, 65, 69 and 97. Each reconstruction used 12 physical training cameras, mixed DTU illumination or its designated input alternative, 320×240 resolution, three paired reconstruction seeds and 6,000 steps. Three other cameras supplied measured-depth tests. The controlled initialization used canonical training photographs for every arm. Scan 15 remained reserved. The original specification's gate for starting a learned method had failed in the earlier study, and this learned branch proceeded as an authorized exploratory prototype. [Frozen protocol](protocol.md) · [Source and registration audit](../scene_expansion/DATA.md)

## Quantitative comparison

Values below average camera measurements within each seed and give each scene equal weight. Input RMSE uses the eleven non-anchor training views against hidden same-camera photos. Depth is camera-axis MAE against structured-light scans in millimetres. Premature opacity measures opacity accumulated before the reference surface with a 20 mm tolerance. The canonical row uses privileged same-camera target photographs as input.

| Training photographs | Input RMSE ↓ | Full depth ↓ | Object depth ↓ | Full premature opacity ↓ | Object premature opacity ↓ | Held-out PSNR (dB) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Raw mixed illumination | 0.16567 | 55.21 | 34.60 | 0.3928 | 0.2403 | 15.00 |
| Frozen selective 5×5 | 0.15737 | 62.43 | 42.02 | 0.4107 | 0.2687 | 15.11 |
| Signed correction 5×5 | 0.14964 | 54.53 | 34.64 | 0.3947 | 0.2548 | 15.19 |
| True canonical photographs | 0 | 31.72 | 16.29 | 0.2754 | 0.1542 | 22.03 |

The signed model reduced input RMSE by 9.68% against raw and 4.92% against the previous network. Input SSIM improved from 0.76862 to 0.77227 against the previous network, while VGG LPIPS worsened from 0.17751 to 0.18176. The original dense global-plus-local classical correction averaged 0.16871 RMSE, diagonal RGB gain 0.17135, exposure-only 0.17096, reference histogram matching 0.17769 and CLAHE 0.16255. On this cohort, those classical comparisons are image measurements. [Classical and learned input metrics](classical_and_learned_photometry.csv) · [Additional classical controls](../tone_residual/classical_six_scenes.csv) · [Overall results](overall_metrics.csv)

## Geometry hypothesis

The prespecified per-scene engineering criterion requires ≥2 mm depth improvement, improvement on at least two of three seeds, premature-opacity increase ≤0.005 and depth-coverage loss ≤0.5 percentage points. The primary claim required passes on both supports against both references in at least four scenes, plus four positive-direction exact scene-level sign tests at p < 0.05. Of the 60 main-study and ablation reconstructions, 54 are the primary three-arm comparison and six repeat the selected ablation on two objects.

| Signed correction compared with | Scan support | Mean depth gain (mm) | Scenes with lower depth error | Scenes passing all safeguards | One-sided exact p |
|---|---|---:|---:|---:|---:|
| Raw | Full scan | +0.68 | 4/6 | 2/6 | 0.344 |
| Raw | Foreground | −0.04 | 3/6 | 1/6 | 0.656 |
| Frozen selective | Full scan | +7.90 | 5/6 | 4/6 | 0.109 |
| Frozen selective | Foreground | +7.38 | 4/6 | 3/6 | 0.344 |

Scan 40 passed on both supports against raw, with a 9.45 mm foreground improvement, but its gain over the earlier network on foreground was only 0.33 mm. On scan 65 the new model reduced foreground depth error by 9.44 mm against raw while increasing premature opacity by 0.0452, above the allowed increase. On scan 97 foreground depth worsened by 16.25 mm against raw despite a better input RMSE. Comparing only those rays for which both reconstructions returned depth changed no effect's direction or 2 mm decision. [All scene and reference comparisons](comparisons.csv) · [Shared-ray sensitivity](COMMON_DEPTH.md) · [Primary verdict](verdict.json)

![Depth gains by object, reference and measurement region](depth_effects.png)

## What perfect restoration tells us

We ran 18 additional matched reconstructions with true canonical-light training photographs. All six scenes passed the geometry criterion on **both** measurement regions against raw. Mean full-scan depth error fell by 23.49 mm and object depth error by 18.31 mm. Foreground premature opacity fell by 0.0861. In this acquisition a large, reproducible geometry difference is available from changing input photographs alone. This secondary control was added after the main study started. It provides a target-assisted reference for this rig and camera split. [Secondary protocol](canonical_control_protocol.md) · [Comparisons](canonical_comparisons.csv)

![Fixed training-camera example from DTU scan 40](fixed_view.png)

## What the additional heads learned

The color-feature ablation removed explicit matched-neighbor colors only from the additional head. Every nonzero checkpoint failed the clean-image guardrail on the validation object. The selected zero head reproduced the frozen selective network's input PNGs byte for byte. Its six repeated reconstructions on scans 37 and 40 give a direct estimate of backend variability under identical input, seed and settings. Their absolute same-seed foreground MAE differences averaged 6.45 mm. A single-seed improvement of a few millimetres offers limited evidence on these objects. [Repeatability results](identical_input_repeatability.csv)

The secondary model predicted two gains per grid location, interpolating between them using each pixel's brightness. Aligned brightness achieved 0.149622 RMSE, a within-view shuffled brightness guide achieved 0.149638, and the single-plane model achieved 0.149636. The aligned and shuffled predictions differed by only 0.117 of one 8-bit channel value on average. This experiment supplies little reason to add a second brightness plane. The primary signed head lowered error on a proxy for lighting boundaries while slightly increasing error on a proxy for texture boundaries. Its diagnostic correspondence error also rose. Classical gains used a broader match set, so this latter check is partially in-sample. [Photometric ablations](../tone_residual/report.md) · [Primary-source research memo](literature.md)

## Where the correction runs out of range

After the primary test, we used hidden canonical images to calculate the best scalar brightness multiplier independently at each of 5,068,800 non-anchor pixel positions. The optimization minimized linear-RGB squared error and kept the three channel ratios of the frozen base. In the current support mask and bounded tone curve, perfect per-pixel prediction attained **0.1373** mean scene sRGB RMSE. Allowing the same curve everywhere attained **0.1164**. A direct one-stop scalar gain everywhere attained **0.1068**. A scalar with unrestricted magnitude up to the displayable RGB range attained **0.0210**. These are target-assisted photo diagnostics. They quantify representational capacity and supply no downstream geometry measurement.

With full support, widening the direct scalar from one to two stops reduced ideal attained RMSE from 0.1068 to 0.0792. The best scalar needed more than one stop of brightening at 32.39% of pixel locations and more than one stop of darkening at 3.07%. This asymmetry makes shadow brightening a specific next hypothesis. Keep the spatial grid, matcher, anchor, support and 3DGS setup fixed. Compare direct gain with the existing highlight-preserving curve at the same range, then allow two stops of brightening with the same direct transform. Score shadow recovery, highlight clipping, clean drift and the original geometry criteria. Test extending support separately, so any benefit can be attributed to the transform or to the extra supported pixels. A fresh transfer cohort or camera split would provide independent evidence after this six-scene diagnosis. [Capacity calculation and error decomposition](scalar_capacity.md)

## Scope and reproducibility

All runs use one rig, one sparse camera split and a single physical mixed-light schedule. Three objects contain reflective or glossy surfaces, extending the original diffuse-material scope. The measured scan and independently registered silhouette define the primary geometry evidence. Independent three-view triangulation covered only 0.75–1.90% of eligible foreground pixels on the five measurable scenes and yielded zero accepted tracks on scan 65. Its measured foreground MAE against the scan averaged 1.99 mm on those five scenes. Primary geometry remained available on all six. [Evaluator calibration](../scene_expansion/REFERENCE_CALIBRATION.md)

The weights were selected on one validation object with one training seed. Deterministic CPU refits reproduced the weight-file hashes and validation tables for both one-plane and both two-plane heads. A separate Linux Colab CPU reproduced every one of 2,764,800 decoded RGB channel values on scan 37. The paired 3DGS reconstructions used the same local RTX 4060 Laptop GPU. The archive holds source, weights, manifests, tables and per-run metadata. The full checkpoints and rendered geometry arrays are retained in the project work directory. [Colab replay](compute.md) · [Reproduction commands](reproduce.md) · [Evidence archive](six_scene_evidence.zip)
