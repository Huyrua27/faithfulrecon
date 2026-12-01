# Fresh-seed replication of the 10×10 grid

Keep the learned head at 5×5. The 10×10 fit fell short of the geometry requirement on the fresh seeds.

On reconstruction seeds 3–5, 10×10 passed on **3/4** scene/support comparisons against raw and **0/4** against the target-fitted 5×5 baseline. Against raw, all three discovery passes repeated (scan 63 foreground, scan 83 foreground, scan 83 full scan). Against target-fitted 5×5, none of the three discovery passes repeated.

## Primary result on fresh seeds

Positive depth gain means the 10×10 reconstruction reduced mean absolute depth error in millimetres. Positive opacity change means more premature opacity at 20 mm before the measured surface. The rule requires at least 2 mm mean gain, improvement on at least two seeds, mean opacity increase no greater than 0.005, and mean coverage loss no greater than 0.5 percentage points.

| Scan | Rays | Reference | Depth gain (mm) | Positive seeds | Opacity change | Coverage change (pp) | Joint rule |
|---|---|---|---|---|---|---|---|
| 63 | foreground | Raw | +5.52 | 3/3 | -0.0767 | +0.000 | pass |
| 63 | foreground | Target-fitted 5×5 | -0.48 | 1/3 | +0.0346 | +0.000 | fail |
| 63 | full scan | Raw | -1.43 | 1/3 | -0.0201 | +0.000 | fail |
| 63 | full scan | Target-fitted 5×5 | -2.78 | 1/3 | +0.0207 | +0.000 | fail |
| 83 | foreground | Raw | +4.00 | 2/3 | -0.0724 | +0.000 | pass |
| 83 | foreground | Target-fitted 5×5 | -28.47 | 1/3 | +0.0394 | +0.000 | fail |
| 83 | full scan | Raw | +12.81 | 2/3 | -0.0673 | +0.000 | pass |
| 83 | full scan | Target-fitted 5×5 | -24.51 | 1/3 | +0.0093 | +0.000 | fail |

On scan 63 full-scan rays, 10×10 had higher depth error than raw on 2 of the three fresh seeds (previously 2/3). The per-seed opacity increase exceeded 0.005 on 1/3 fresh seeds (previously 2/3). Those frequencies describe individual runs. The joint rule uses the triplet means for opacity and depth.

Absolute depth MAE on fresh seeds, in millimetres, averaged across held-out cameras and then seeds.

| Scan | Rays | Raw | 5×5 | 10×10 |
|---|---|---|---|---|
| 63 | foreground | 22.32 | 16.32 | 16.80 |
| 63 | full scan | 82.34 | 81.00 | 83.78 |
| 83 | foreground | 62.12 | 29.64 | 58.11 |
| 83 | full scan | 124.81 | 87.49 | 112.00 |

## Discovery and replication

The pooled mean and median give equal weight to all six paired seed differences. Seeds 0–2 informed the decision to run the replication. Pooled results are descriptive and do not override the fresh triplet.

| Scan | Rays | Reference | Discovery mean (mm) | Fresh mean (mm) | Six-seed mean (mm) | Six-seed median (mm) | Positive seeds |
|---|---|---|---|---|---|---|---|
| 63 | foreground | Raw | +4.61 | +5.52 | +5.07 | +4.42 | 6/6 |
| 63 | foreground | Target-fitted 5×5 | +4.53 | -0.48 | +2.02 | +1.22 | 4/6 |
| 63 | full scan | Raw | +1.34 | -1.43 | -0.05 | -0.40 | 2/6 |
| 63 | full scan | Target-fitted 5×5 | -0.05 | -2.78 | -1.41 | -7.61 | 2/6 |
| 83 | foreground | Raw | +23.17 | +4.00 | +13.59 | +16.59 | 5/6 |
| 83 | foreground | Target-fitted 5×5 | +48.42 | -28.47 | +9.97 | +3.14 | 3/6 |
| 83 | full scan | Raw | +46.22 | +12.81 | +29.51 | +33.89 | 5/6 |
| 83 | full scan | Target-fitted 5×5 | +38.91 | -24.51 | +7.20 | +1.83 | 3/6 |

[Individual paired differences](paired_differences.csv) · [Distribution by seed](paired_seeds.png) · [All contrasts, including 5×5 versus raw and the measured surroundings](contrasts.csv)

## Held-out rendering

These fresh RGB metrics average three held-out cameras, three seeds and two scenes. The frozen image exports give identical input-camera photometric scores to those in the grid experiment.

| Method | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| Raw | 13.14 | 0.6541 | 0.4702 |
| Target-fitted 5×5 | 13.85 | 0.6737 | 0.4451 |
| Target-fitted 10×10 | 13.63 | 0.6665 | 0.4439 |

## Controls and scope

All 18 vanilla 3DGS reconstructions used 6,000 updates. The 72 exported input images and all camera and initialization files matched the earlier experiments. Each scene reused its canonical-training-photo-assisted initialization and fixed independent structured-light references for cameras 12, 19 and 28. Scoring verified seed markers, checkpoint hashes, 54 held-out geometry maps, registered masks and agreement with the renderer's recorded full-scan metrics. All camera contributions are equally weighted within each seed.

Only the reconstruction seeds changed. The 5×5 and 10×10 multipliers came from the same previously fitted canonical-target-assisted exports. This experiment measures reconstruction-seed sensitivity on two known development scenes. Blind-scene transfer and the ability of a learned predictor to produce these corrections remain open. Scan 15 remains reserved.

[Frozen protocol](protocol.md) · [Audit](audit.json) · [Reproduction guide](reproduce.md)
