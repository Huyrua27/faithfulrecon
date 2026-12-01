# Four-scene verdict and exploratory network results

**Keep the 5×5 predictor as an experimental photometric baseline. The results do not support expanding it as a geometry-improvement method under this training objective.** Captured canonical lighting met the predeclared geometry criterion on all four surveyed DTU scenes. A 5×5 field fitted directly to the canonical target met it on one of four. The input-only learned predictor met it on one of the two new scenes versus the locked classical baseline and on neither versus raw input. [Frozen protocol](protocol.md) · [Per-seed comparisons](paired_comparisons.csv)

## Did the classical results justify building a network?

We selected scans 63 and 83 for their coverage in the teammate's archive. For each we ran five input conditions and three paired 6,000-step vanilla 3DGS seeds. The classical comparator was the quarter-strength regularized 5×5 dense-match field selected on scans 1 and 6. The gate requires a mean scan-depth MAE reduction of at least 2 mm, a positive gain in at least two seeds, mean premature-opacity increase at 20 mm of at most 0.005, and at most 0.5 percentage points of valid-depth coverage loss. Cameras are averaged within a seed, then paired seeds are averaged within a scene.

| Scene | Canonical depth gain, mm | Paired-target field gain, mm | Paired-target change in opacity | Paired-target verdict |
|---|---:|---:|---:|---|
| 1 | 3.21 | 0.42 | −0.0143 | Failed depth gain |
| 6 | 3.49 | −2.66 | +0.0259 | Failed depth and opacity |
| 63 | 55.85 | 32.55 | −0.0623 | Passed, 3 of 3 seeds improved |
| 83 | 53.13 | 4.74 | +0.0215 | Failed opacity |

The one passing field result depended on the baseline. On scan 63 that field achieved 76.67 mm against 76.98 mm for raw, a gain of only 0.31 mm. The frozen classical fit transferred poorly to both new scenes. We reported this four-scene verdict before implementing the exploratory predictor, which the researcher had authorized regardless of the result. The bounded paired-target fit is a diagnostic of photometrically supervised capacity. It does not establish the best possible geometry achievable by any 5×5 field. [All scene means](by_scene.csv) · [Baseline photometry](baseline_photometry.csv)

## What did the prototype do?

The 9,411-parameter shared CNN learned a bounded residual on the classical field. Training used four other objects, scans 2, 4, 13 and 38. Scan 24 selected update 320 of 400 using paired canonical image error. Scans 63 and 83 supplied no training targets or checkpoint-selection scores. Three fresh downstream reconstructions per object used exactly the selected weights. The two objects are development transfer tests because their baseline geometry had already been inspected. Scan 15 remains sealed.

| 6,000-step input condition | Scan 63 depth MAE, mm | Scan 63 opacity | Scan 83 depth MAE, mm | Scan 83 opacity |
|---|---:|---:|---:|---:|
| Raw mixed lights | 76.98 | 0.5680 | 113.89 | 0.6087 |
| Locked classical 5×5 | 109.22 | 0.6636 | 122.52 | 0.5897 |
| Frozen CHROMA | 93.34 | 0.6438 | 77.15 | 0.5415 |
| Paired-target 5×5 diagnostic | 76.67 | 0.6012 | 117.78 | 0.6111 |
| **Learned input-only 5×5** | **80.29** | **0.6008** | **101.03** | **0.5968** |
| Captured canonical light | 53.37 | 0.4625 | 69.39 | 0.4855 |

On **scan 63** the learned field gained 28.93 mm versus the classical fit, with all three seeds improving and premature opacity falling by 0.0628. Relative to raw, depth error increased by 3.31 mm and opacity rose by 0.0328. On **scan 83** the network gained 21.49 mm over classical with two positive seeds, but opacity rose by 0.0071. Its mean gain over raw was 12.86 mm, with only one of three paired seeds improving. CHROMA had 23.88 mm lower mean error than the network on this object. All learned runs had valid depth on every measured scan ray. [Geometry figure](geometry_comparison.png) · [Per-camera results](heldout_views.csv) · [All seeds](by_seed.csv)

The network reduced mixed-light non-anchor canonical image RMSE on both objects, from 0.1699 to 0.1414 and from 0.1853 to 0.1628 versus the classical fit. On clean inputs the anchor was bit-exact, while other views drifted by 0.0218 and 0.0391 RMSE. On scan 63, the network's mixed-light photometry had 48.8% of non-anchor pixels saturated in at least one channel, versus 39.6% in the inputs and 49.5% on the clean reference. Scan 83 had 3.82% versus 0.007% raw and 0.040% clean. Better average RGB agreement did not ensure a consistent reduction in foreground opacity. [Transfer photos and fields](prototype/transfer_examples.png) · [Photometry and clipping measurements](prototype/transfer_photometry.csv)

## Where did the geometry gain occur?

The measured scan covers 48.1–67.0% of each full camera image across the two scenes. It includes regions outside the foreground object mask. As a secondary analysis we intersected it with the teammate's registered masks and retained the complementary scan-supported pixels as a separate region. On scan 63, restricting evaluation to the object changed the raw-to-network result from a 3.31 mm loss over all measured rays to a 4.53 mm improvement on the object (21.76 to 17.22 mm). On scan 83 the direction reversed the other way. The network improved mean depth across all measured rays but worsened object depth from 42.88 to 51.26 mm. On the same object CHROMA reached 27.97 mm and captured canonical input reached 16.77 mm. This support dependence rules out a general claim that the learned correction improves object reconstruction. [Object and complementary regions](support_regions.csv) · [Registration](camera_registration.json)

## What can we use from the teammate?

The v3 archive supplies an external reconstruction-stage comparator. Across 15 scenes, GC-ILA reduced the strong-minus-clean Chamfer change relative to vanilla on every object, with a median clean PSNR penalty of 0.69 dB. The final v5 table has broad vanilla coverage and limited coverage for its intervention methods. Eight recovered v5 vanilla checkpoints passed physical registration and re-scoring on mutually held-out object rays. Synthetic local perturbations raised depth error from 7.86 to 11.28 mm on scan 63 and from 7.51 to 9.72 mm on scan 83. Renderer, perturbation, training cameras and budgets differ across projects. The re-scored checkpoints demonstrate a comparable effect magnitude within the teammate's protocol. [Archive review and original table links](archive_review.md) · [Re-scored checkpoints and local models](common_object_rays.csv)

## Decision, limitations and next experiment

The classical comparison and independent depth/free-space evaluation were validated before building the network. The user authorized an exploratory exception to the original transition rule. The resulting geometry effect is conditional on scene, comparator and evaluation region. Three seeds, two new transfer objects, a single network initialization and a shared rig limit generalization. The primary reference measures visible camera-Z depth and foreground opacity on scan-supported rays. The earlier injection tests had lower sensitivity within 20 mm of the surface. This extension did not establish a natural-floater detection rate, mesh-quality improvement or superiority across different rigs. [Earlier evaluator validation](../network_decision/decision_report.md) · [Reference support](reference_support.json)

The next controlled comparison is to run the teammate's GC-ILA reconstruction-stage alignment on the same physical-light images and local split, using raw input and this frozen checkpoint as references. Predeclare object and full-scan depth and opacity before examining further scenes. Scan 83 supplies a concrete failure to explain, and scan 63 supplies a control where object depth improved. Keep scan 15 blind for a later locked method. A larger correction network would add capacity before this comparison distinguishes input correction from reconstruction-stage handling of lighting.

The audit verified 36 new 3DGS checkpoints and 108 local held-out map files, in addition to the eight teammate checkpoints. Nine existing pipeline tests passed. Repeating CPU network training reproduced the selected tensors and validation history exactly, and independent input-only inference reproduced all twelve scan 63 PNGs. At zero residual, the classical coefficients were exact. Float32 rendering introduced a one-code rounding difference in fewer than 0.0006% of exported channel values. The independent model repeat is a reproducibility check with a matched seed. [Model, sample input and commands](prototype/README.md) · [Geometry audit](geometry_audit.json) · [Reproduction guide](reproduce.md) · [Evidence and source bundle](reproduction.zip)
