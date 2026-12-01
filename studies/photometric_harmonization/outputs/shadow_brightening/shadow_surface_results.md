# Geometry on surfaces observed dark in at least two cameras

Each selected ray hits measured foreground geometry. Its surface projects into at least two non-anchor training photographs where the independent scan confirms visibility and the locked recoverably-dark, positive-support test holds. The 18 masks were frozen before the first reconstruction map was read by this diagnostic. The masks use paired canonical photographs for evaluation only.

| Scan | Object rays | Visible in ≥2 | Qualifying rays | % of object | % of visible | Counts in cameras 12, 19, 28 |
|---:|---:|---:|---:|---:|---:|:--|
| 105 | 76,580 | 74,954 | 60,774 | 79.4% | 81.1% | 21,373, 17,913, 21,488 |
| 106 | 83,077 | 78,183 | 25,191 | 30.3% | 32.2% | 6,396, 12,486, 6,309 |
| 110 | 59,313 | 58,115 | 15,682 | 26.4% | 27.0% | 5,441, 5,106, 5,135 |
| 114 | 96,936 | 95,910 | 82,472 | 85.1% | 86.0% | 27,853, 25,332, 29,287 |
| 118 | 72,793 | 68,465 | 15,675 | 21.5% | 22.9% | 5,567, 4,210, 5,898 |
| 122 | 62,049 | 57,704 | 7,148 | 11.5% | 12.4% | 2,385, 2,275, 2,488 |

All 18 cameras exceed the prespecified 100-ray reporting threshold.

Positive depth gain means smaller MAE. A negative opacity change means less opacity more than 20 mm in front of the measured surface. Each table entry below reports depth gain in mm and absolute opacity change relative to raw. Camera and seed effects have equal weights.

| Scan | Current gain / Δ opacity | Direct one gain / Δ opacity | Direct two gain / Δ opacity |
|---:|--:|--:|--:|
| 105 | -39.92 / +0.0219 | +7.49 / -0.0577 | +5.90 / -0.0287 |
| 106 | +5.05 / +0.0187 | -9.38 / +0.0373 | +5.32 / +0.0059 |
| 110 | +25.00 / -0.1022 | +24.11 / -0.1050 | +13.16 / -0.0447 |
| 114 | +3.51 / +0.0134 | -9.07 / +0.0393 | +3.21 / +0.0005 |
| 118 | +4.62 / -0.0364 | -0.95 / -0.0433 | +3.66 / -0.0418 |
| 122 | +18.65 / -0.0585 | +13.33 / -0.0329 | +16.90 / +0.0217 |

| Arm | Scorable objects | Mean depth MAE (mm) | Mean premature opacity at 20 mm |
|:--|--:|--:|--:|
| raw | 6/6 | 29.05 | 0.1963 |
| current | 6/6 | 26.23 | 0.1725 |
| direct_one | 6/6 | 24.80 | 0.1692 |
| direct_two | 6/6 | 21.03 | 0.1818 |

| Candidate vs reference | Scorable objects | Mean depth gain (mm) | Mean opacity change | Mean depth coverage change (pp) |
|:--|--:|--:|--:|--:|
| current vs raw | 6/6 | +2.82 | -0.0238 | +0.000 |
| direct_one vs raw | 6/6 | +4.26 | -0.0271 | +0.000 |
| direct_two vs raw | 6/6 | +8.03 | -0.0145 | +0.000 |
| direct_one vs current | 6/6 | +1.44 | -0.0032 | +0.000 |
| direct_two vs current | 6/6 | +5.21 | +0.0094 | +0.000 |
| direct_two vs direct_one | 6/6 | +3.77 | +0.0126 | +0.000 |

These descriptive comparisons apply to repeatedly observed, supported and recoverably dark surfaces. Occluded, unrecoverable, unsupported, or singly observed surfaces fall outside the subset. The operational dark criterion also captures lighting discrepancy beyond cast shadows. Repeated observations of an object do not create independent scene replicates. The primary gate uses the full measured and foreground supports.

The companion CSVs contain each arm’s absolute scores, depth coverage, paired per-object gains and per-camera counts. To reproduce the masks and scores, run the two actions of `scripts/shadow_surface.py` in order, first `freeze` and then `score`, with the experiment root as the first argument.
