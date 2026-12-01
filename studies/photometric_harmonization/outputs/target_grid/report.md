# Can finer target-fitted correction grids improve 3DGS geometry?

**Neither 7×7 nor 10×10 met the predeclared requirement for enlarging the learned grid.**

The target-fitted 5×5 correction passed against raw on 1/4 scene/support comparisons (83 full scan) and against the frozen network on 1/4 (83 full scan).

## Held-out reconstruction geometry

Mean absolute depth errors are in millimetres. Each scene–support value weights the three fixed evaluation cameras equally within each seed and averages paired seeds 0, 1 and 2. Full scan includes measured surroundings and foreground. Foreground uses the independently registered object mask.

| Method | 63 foreground | 63 full | 83 foreground | 83 full |
|---|---|---|---|---|
| Raw mixed light | 21.76 | 76.98 | 42.88 | 113.89 |
| Captured canonical light | 10.86 | 53.37 | 16.77 | 69.39 |
| Frozen learned 5×5 | 19.03 | 76.77 | 37.13 | 117.31 |
| Frozen two-scalar control | 19.43 | 77.43 | 27.63 | 94.27 |
| Target-fitted 5×5 | 21.68 | 75.59 | 68.12 | 106.59 |
| Target-fitted 7×7 | 16.86 | 73.16 | 64.73 | 127.05 |
| Target-fitted 10×10 | 17.15 | 75.64 | 19.71 | 67.67 |

For the primary 5×5 question, target supervision yielded a 7.30 mm full-scan depth gain over raw on scan 83. On its foreground, two seeds improved, but the third reversal was large enough to make mean depth error 25.24 mm worse. Scan 63's mean foreground gain over raw was 0.08 mm. The lower image objective therefore did not consistently translate into lower foreground depth error.

The joint rule requires at least 2 mm lower mean depth error, improvement on at least two seeds, at most 0.005 extra premature opacity at 20 mm, and at most 0.5 percentage points of lost depth coverage. Positive depth gain favors the candidate. Positive opacity change means more opacity in front of the measured surface.

| Fit | Reference | Comparisons passing | Where it passed |
|---|---|---|---|
| Target-fitted 5×5 | Raw mixed light | 1/4 | 83 full scan |
| Target-fitted 5×5 | Frozen learned 5×5 | 1/4 | 83 full scan |
| Target-fitted 7×7 | Raw mixed light | 2/4 | 63 full scan, 63 object |
| Target-fitted 7×7 | Target-fitted 5×5 | 1/4 | 63 object |
| Target-fitted 10×10 | Raw mixed light | 3/4 | 63 object, 83 full scan, 83 object |
| Target-fitted 10×10 | Target-fitted 5×5 | 3/4 | 63 object, 83 full scan, 83 object |

The full paired table records depth gain, seed agreement, premature opacity and coverage in every comparison. The foreground and full scan overlap, and the same scenes and seeds appear in multiple comparisons. Gate counts describe consistency within this experiment. [Paired comparisons](comparisons.csv) · [Individual seed differences](paired_seed_differences.csv) · [Depth gain plot](geometry.png)

**10×10 is the candidate worth replicating.** Foreground depth improved over raw in all three paired seeds on both objects. On scan 83 the foreground gains were 7.60, 57.49 and 4.42 mm, so the mean depends heavily on seed 1. On scan 63 full-scan rays the mean gain was only 1.34 mm, one seed improved and premature opacity rose by 0.0192. Against the target-fitted 5×5 grid, 10×10 passed the same three comparisons. A targeted replication would freeze these exact image exports and compare raw, 5×5 and 10×10 with additional paired reconstruction seeds on both development scenes before changing the learned output head.

## Photometric fit

The target-fit optimizer had same-pose canonical targets for the input cameras. It minimized sRGB error on a 60×80 sample of each 320×240 image. Results below use the eleven non-anchor views. The off-lattice column excludes the optimized pixel locations and still uses the same cameras.

| Method | 63 RMSE | 83 RMSE | 63 off-lattice | 83 off-lattice |
|---|---|---|---|---|
| Raw mixed light | 0.167609 | 0.195829 | — | — |
| Frozen learned 5×5 | 0.160543 | 0.189131 | — | — |
| Target-fitted 5×5 | 0.153801 | 0.183704 | 0.153873 | 0.183697 |
| Target-fitted 7×7 | 0.154153 | 0.184359 | 0.154225 | 0.184353 |
| Target-fitted 10×10 | 0.154159 | 0.184332 | 0.154232 | 0.184326 |

The target-fitted 5×5 grid reduced image error relative to the learned grid on both scenes. Increasing the primary grid to 7×7 or 10×10 produced a small increase in image error on both scenes. [Fit results, saturation and overflow](photometry.csv) · [Local multipliers for camera 7](multipliers.png)

## Why the interpolation convention matters

The primary rendering rule reproduces the original model. The classical RGB proposal and bounded scalar multiplier are multiplied at control points, followed by bilinear interpolation. The finer arms preserve the classical field's knot locations and add the new multiplier knots. New intersection values are computed from the two grids and introduce no free parameters. The maximum unit-gate error was within the frozen numerical tolerance. With spatially varying gates, changing where multiplication happens can change the output even when the original multipliers are simply resampled. This means the primary grids are not strictly nested function classes.

A post hoc image-only check multiplied the two separately interpolated fields at each pixel. This common rule allowed an aligned 9×9 grid to reproduce a 5×5 solution to within 1.2×10⁻⁷ in sRGB. With this convention, image error decreased slightly with finer grids. These variants did not enter geometry evaluation.

| Pixel-product grid | 63 RMSE | 83 RMSE |
|---|---|---|
| 5×5 | 0.154703 | 0.185112 |
| 7×7 | 0.154446 | 0.184836 |
| 9×9 | 0.154335 | 0.184657 |
| 10×10 | 0.154292 | 0.184584 |

[Supplementary protocol](interpolation_followup.md) · [Resampled-gate diagnostics](grid_transfer.csv)

## Held-out RGB

Each method averages the two scenes, three seeds and three held-out cameras. The same VGG LPIPS calibration and crop were used across methods. The geometry decision used scan depth, opacity and coverage.

| Target-fitted grid | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| Target-fitted 5×5 | 13.70 | 0.6671 | 0.4503 |
| Target-fitted 7×7 | 13.32 | 0.6667 | 0.4481 |
| Target-fitted 10×10 | 13.55 | 0.6692 | 0.4484 |

## Scope and reproducibility

Six target-assisted fits used identical global and local proposal fields, support and saturation masks, bounded projected Adam, initialization 0.5, learning rate 0.04 and 220 updates. The global multiplier was fitted jointly with the local knots for each view. The independently repeated CPU fits reproduced all 72 exported images, multiplier arrays and objective histories exactly. The geometry audit checks all 18 checkpoints, 54 held-out depth/opacity maps, calibration, reference and initialization hashes. [Frozen protocol](protocol.md) · [Fit replay](fit_replay.json) · [Geometry audit](geometry_audit.json)

These are two previously inspected development objects with one view layout. The target-assisted fits are achieved photometric fits with a finite budget. They cannot be used directly without canonical targets and provide no upper bound on downstream geometry. Classical-proposal resolution, support and corruption stayed fixed. Scan 15 remains reserved. The interpolation check was added after observing the primary image errors. [Reproduction guide](reproduce.md)
