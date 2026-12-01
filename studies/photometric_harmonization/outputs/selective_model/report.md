# Selective photometric correction on DTU

The full model passed the predeclared geometry criterion against raw on **1 of four scene/support comparisons** and against the same CNN with neighbor color removed on **1 of four**. The experiment does not establish a consistent geometry benefit from learned selective correction or explicit neighbor color.

## Independent geometry

The values below are mean absolute depth error in millimetres. Lower is better. Each seed first averages three held-out cameras. The table then averages three seeds within each object. Full scan includes all scan-supported surfaces, including the background. Object includes only registered foreground rays.

| Method | 63 full | 63 object | 83 full | 83 object |
|---|---:|---:|---:|---:|
| Raw | 76.98 | 21.76 | 113.89 | 42.88 |
| Classical global + local | 109.22 | 20.94 | 122.52 | 66.86 |
| Earlier additive CNN | 80.29 | 17.22 | 101.03 | 51.26 |
| Frozen CHROMA | 93.34 | 23.78 | 77.15 | 27.97 |
| GC-ILA, original mask | 82.25 | 22.47 | 83.84 | 21.81 |
| GC-ILA, foreground fit | 73.73 | 18.86 | 118.24 | 49.19 |
| Two learned constants | 77.43 | 19.43 | 94.27 | 27.63 |
| CNN without neighbor color | 83.93 | 25.13 | 91.41 | 33.75 |
| Full selective CNN | 76.77 | 19.03 | 117.31 | 37.13 |

The full network reduced mean foreground depth error by 2.72 mm on scan 63 and 5.75 mm on scan 83. Scan 83 improved on one seed and exceeded the premature-opacity limit. As a diagnostic, depth MAE outside the foreground changed from 105.03 to 106.30 mm on scan 63 and from 142.64 to 150.32 mm on scan 83. This accounts for why full-scan and object measurements can favor different methods.

Positive depth gain means that the full network reduced depth error relative to the named reference. The frozen rule requires at least 2 mm mean gain, two positive seeds, at most 0.005 extra premature opacity at 20 mm, and at most 0.5 percentage points of coverage loss.

| Scene | Rays | Reference | Depth gain (mm) | Positive seeds | Opacity change | Coverage change (pp) | Pass |
|---:|---|---|---:|---:|---:|---:|---|
| 63 | full scan | Raw | +0.21 | 1/3 | +0.0113 | +0.000 | no |
| 63 | full scan | Two learned constants | +0.66 | 2/3 | +0.0367 | +0.000 | no |
| 63 | full scan | CNN without neighbor color | +7.16 | 1/3 | -0.0328 | +0.000 | no |
| 83 | full scan | Raw | -3.42 | 1/3 | +0.0129 | +0.000 | no |
| 83 | full scan | Two learned constants | -23.04 | 2/3 | +0.0086 | +0.000 | no |
| 83 | full scan | CNN without neighbor color | -25.90 | 0/3 | +0.0698 | +0.000 | no |
| 63 | object | Raw | +2.72 | 2/3 | -0.0380 | +0.000 | yes |
| 63 | object | Two learned constants | +0.39 | 1/3 | +0.0026 | +0.000 | no |
| 63 | object | CNN without neighbor color | +6.10 | 2/3 | -0.0074 | +0.000 | yes |
| 83 | object | Raw | +5.75 | 1/3 | +0.0054 | +0.000 | no |
| 83 | object | Two learned constants | -9.50 | 1/3 | -0.0164 | +0.000 | no |
| 83 | object | CNN without neighbor color | -3.39 | 1/3 | -0.0166 | +0.000 | no |

Adding neighbor color passed the rule against the matched ablation on scan 63 foreground rays. On scan 83 it increased full-scan depth error by 25.90 mm and foreground error by 3.39 mm relative to that ablation. The full network passed zero of four comparisons against the two-scalar control. These reversals matter when deciding whether to increase network capacity.

All new reconstructions used the same 12 input cameras, 320×240 photos, neutral-colored sparse cloud from canonical training photographs, vanilla Graphdeco trainer, 6,000 updates and seeds 0, 1 and 2. Cameras 12, 19 and 28 supplied independent scan-depth and registered object evaluations. Hash checks covered sparse inputs, reference scans, checkpoints and per-view maps. Existing baseline scores were checked against their released archive. The GC-ILA variants use foreground masks for their saturation-masked training losses. The preprocessing networks receive RGB and calibrated correspondences. [Per-seed metrics](geometry_seeds.csv) · [All paired comparisons](geometry_pairs.csv) · [Geometry audit](geometry_audit.json)

## Image correction

Values are non-anchor, same-pose sRGB RMSE on a 0–1 scale. Clean and exposure columns give equal weight to the two scenes. The earlier additive CNN provides the lowest mixed-light and exposure errors of the listed predictors. The new model alters clean inputs less. The explicit neighbor channel contributes a small mixed-light improvement beyond appearance, support and classical proposals.

| Method | 63 mixed | 83 mixed | Clean mean | Exposure mean |
|---|---:|---:|---:|---:|
| Raw | 0.16761 | 0.19583 | 0.00000 | 0.05032 |
| Global only | 0.17183 | 0.20163 | 0.12516 | 0.12991 |
| Classical global + local | 0.16986 | 0.18525 | 0.14616 | 0.14785 |
| Classical with matched support | 0.16585 | 0.19488 | 0.13290 | 0.14185 |
| Earlier additive CNN | 0.14144 | 0.16279 | 0.03046 | 0.02406 |
| Two learned constants | 0.16750 | 0.19575 | 0.00051 | 0.05047 |
| CNN without neighbor color | 0.16168 | 0.18987 | 0.00453 | 0.04974 |
| Full selective CNN | 0.16054 | 0.18913 | 0.00552 | 0.04954 |

On mixed inputs the selected model used mean local multipliers of 0.296 and 0.284 on scans 63 and 83, with global multipliers of 0.019 and 0.015. On the clean inputs the means fell to 0.047 and 0.045 for the local multiplier. At mixed-light scan 63, 39.56% of raw pixels had a saturated channel and 41.56% did after correction. Pre-clamp overflow was 27.82%, which includes already saturated input. A weak global brightening can push already white pixels across the float threshold. Scan 83 saturation rose from 0.007% to 0.177%. The image example shows remaining cast shadows and correction discontinuities near cells that lose correspondence support. [Examples](examples.png) · [Photometric metrics](photometry_comparison.csv) · [Multiplier diagnostics](gates.csv)

For mixed images on the eleven non-anchor cameras, mean PSNR rose from 15.86 to 16.23 dB and SSIM from 0.8114 to 0.8130. LPIPS worsened from 0.2035 to 0.2052. The following held-out render metrics use the two scenes, three seeds and three evaluation cameras with equal weight. LPIPS uses the original pilot's valid crop and frozen VGG metric. [Same-pose RGB metrics](rgb_paired.csv) · [Held-out RGB metrics](rgb_heldout.csv)

| Method | Held-out PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---:|
| Raw | 12.91 | 0.6524 | 0.4655 |
| Two learned constants | 13.32 | 0.6598 | 0.4620 |
| CNN without neighbor color | 13.56 | 0.6648 | 0.4614 |
| Full selective CNN | 13.66 | 0.6731 | 0.4508 |

## Training decisions and reproducibility

The per-view, target-assisted capacity check preceded network fitting. On mixed scans 2, 4, 13 and 38 the achieved bounded fit reduced RMSE below raw and the classical field in every case. It still had higher error than the earlier additive CNN on all four. This diagnostic used target images and finite optimization. It measures demonstrated capacity under this fitting procedure. [Capacity results](capacity.csv)

Sixteen balanced object/condition cases trained the predictor. Scan 24 selected update 400 for the full network, 200 for the neighbor-color ablation and 40 for the scalar control. Full-model mean validation RMSE was 0.09226, clean RMSE 0.00570 and clean saturation change +0.018 percentage points. The scalar control selected global 0 and local 0.0213. Its evaluation applies to this training and selection recipe. The local color correction uses 25 spatial coefficients per view. Near-zero channel values, near-saturated channels and unsupported cells bypass its local term. [Frozen choices](protocol.md) · [Validation history](validation.csv)

The selected full fit took 19.4 seconds across 400 CUDA updates on the RTX 4060 Laptop GPU, including checkpoint scoring, after loading the dataset. CPU inference and RGB rendering from an in-memory prepared scan took a median of 100.6 ms for 12 views using two PyTorch threads. This timing excludes matching, classical fitting and file I/O. All 33 match pairs were regenerated from an empty cache for the raw-photo smoke test, which reproduced every input array and all 12 corrected PNGs exactly. Reversing neighbor order changed full-model multipliers by at most 1.5×10⁻⁷ on transfer. The anchor, disconnected-view identity and unsupported local correction checks passed. [Verification](verification.json)

An independent fit from the prepared-data archive selected the same checkpoints. The largest validation score difference was 3.6e-06, and the full-model weights differed by up to 0.001694. The release pins the original weights and gives their hashes. These repeats use the same model seed and do not estimate variation over model initializations. [Training replay](training_replay.json)

## Research scope and decision

The researcher authorized this exploratory prototype after the classical downstream geometry results fell short of the original entry criterion. The bounded selector tests attenuation of an existing global and local proposal. A shared multiplier cannot reverse a wrong-sign proposal or express a new shadow boundary. The no-neighbor-color control still uses the correspondence-derived proposals and support masks. The two scenes were held out of fitting and selection but were known development cases. The experiment covers one view layout, one network seed and two transfer objects. White-balance combinations, the sparsity sweep and new primitive-level floater labels lie outside this experiment. Scan 15 remains sealed.

Keep the checkpoint as an exploratory baseline. Before increasing model capacity or opening the blind scene, run the same downstream test with target-fitted bounded multipliers on the development objects. That would distinguish the geometric potential of selecting these proposals from how well the predictor estimates the multipliers.

[Run the checkpoint and reproduce the comparisons](README.md)
