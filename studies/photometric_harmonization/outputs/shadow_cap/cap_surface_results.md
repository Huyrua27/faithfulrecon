# Geometry where the deployed cap changed a visible training pixel

The frozen treatment labels use the decoded images read by the trainer. The projected physical surface had to agree with an independent observed scan depth within 3 mm. The first table partitions points observed by at least one non-anchor camera. The percent in the last column uses only points seen by at least two non-anchor cameras.

| Scan | Foreground | Visible ≥1 | Changed ≥1 | Visible unchanged | Visible ≥2 | Changed ≥2 | Changed ≥2 / visible ≥2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105 | 76,580 | 75,842 | 28,415 | 47,427 | 75,003 | 15,742 | 21.0% |
| 106 | 83,077 | 80,986 | 5,735 | 75,251 | 78,057 | 4,114 | 5.3% |
| 110 | 59,313 | 58,675 | 10,310 | 48,365 | 58,149 | 1,565 | 2.7% |
| 114 | 96,936 | 96,678 | 57,023 | 39,655 | 95,525 | 49,346 | 51.7% |
| 118 | 72,793 | 70,485 | 2,787 | 67,698 | 68,322 | 326 | 0.5% |
| 122 | 62,049 | 60,047 | 929 | 59,118 | 57,575 | 0 | 0.0% |
| All | 450,748 | 442,713 | 105,199 | 337,514 | 432,631 | 71,093 | 16.4% |

The earlier broad dark mask is a scoring-only comparison using canonical photographs. Membership in the new treated regions comes entirely from full/capped uint8 differences and measured visibility.

| Region | Total rays | Overlap with broad dark | Overlap / region | Overlap / broad dark | Jaccard |
|:--|--:|--:|--:|--:|--:|
| changed_once | 105,199 | 92,206 | 87.6% | 44.6% | 41.9% |
| changed_twice | 71,093 | 66,636 | 93.7% | 32.2% | 31.5% |
| visible_unchanged | 337,514 | 114,719 | 34.0% | 55.4% | 26.7% |

Using the original model exports before 3DGS recentering yields 101,977 changed-≥1 rays. Its mask agrees with the deployed mask at 93.8% Jaccard overlap.

Using the original model exports before 3DGS recentering yields 68,302 changed-≥2 rays. Its mask agrees with the deployed mask at 93.0% Jaccard overlap.

## Fresh-seed geometry

Depth gain is capped MAE minus full MAE (mm). Opacity change is full minus capped, so negative favors full. Each cell shows depth gain / opacity change. Cameras and seeds are equally weighted within object. The aggregate uses only objects with all three cameras scorable on the given region. An individual camera below 100 rays is retained and flagged below.

| Scan | Changed ≥1 | Visible unchanged | Changed ≥2 | Changed ≥1 minus visible unchanged |
|---:|--:|--:|--:|--:|
| 105 | -15.75 / +0.0536 | -29.89 / +0.0568 | -5.98 / +0.0487 | +14.13 / -0.0032 |
| 106 | -1.56 / -0.0227 | -0.03 / -0.0185 | +0.56 / -0.0256 | -1.53 / -0.0043 |
| 110 | -3.26 / +0.0568 | -2.27 / +0.0270 | -3.11 / +0.0610 | -0.99 / +0.0298 |
| 114 | +2.67 / -0.0005 | -0.04 / +0.0089 | +2.82 / -0.0046 | +2.71 / -0.0094 |
| 118 | +1.66 / +0.0247 | +10.29 / -0.0150 | +1.50 / +0.0128 | -8.63 / +0.0397 |
| 122 | -5.87 / +0.0755 | +0.59 / +0.0496 | n/a / n/a | -6.46 / +0.0260 |
| Equal-object mean | -3.69 / +0.0312 (6/6) | -3.56 / +0.0181 (6/6) | -0.84 / +0.0185 (5/6) | -0.13 / +0.0131 (6/6) |

**changed_once** has 2/18 cameras below 100 rays. 122/12 (45), 122/28 (29).

**changed_twice** has 5/18 cameras below 100 rays. 118/12 (92), 118/28 (88), 122/12 (0), 122/19 (0), 122/28 (0).

**visible_unchanged** has 0/18 cameras below 100 rays.

The visible complement is a negative control for the direct pixel exposure definition. A Gaussian can affect other rays, and adjusting its color, opacity, position or densification can propagate outside the projected region. Differences between surface classes can also reflect different surfaces and camera coverage. Treat the contrasts as descriptive. The scene-level task verdict is evaluated separately.
