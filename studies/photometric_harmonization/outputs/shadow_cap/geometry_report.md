# Same-weight gain-cap geometry

The full range did not meet the prespecified criterion on reconstruction seeds 3–5. 1 of the six previously studied objects met both full-scan and object guards. The criterion requires at least four joint passes and both one-sided scene sign tests below 0.05.

Positive depth gains are reductions in MAE for full range compared with capping the same weights' realized gain at 2×. Positive opacity changes mean more opacity ≥20 mm in front of the measured surface. Cameras and seeds have equal weights within each object. The six objects have equal weights in the summary.

| Seed group | Support | Depth gain (mm) | Shared-ray gain (mm) | Opacity change | Coverage change (pp) | Improving / non-tied objects | Sign p |
|---|---|---:|---:|---:|---:|---:|---:|
| fresh | full scan | +0.78 | +0.82 | +0.0031 | +0.104 | 5/6 | 0.1094 |
| fresh | object | -2.50 | -2.51 | +0.0173 | -0.021 | 4/6 | 0.3438 |
| fresh | shadow surface | -3.59 | -3.59 | +0.0176 | +0.000 | 2/6 | 0.8906 |
| original | full scan | +5.07 | +5.22 | -0.0019 | +0.131 | 4/6 | 0.3438 |
| original | object | +3.41 | +3.43 | +0.0003 | +0.017 | 4/6 | 0.3438 |
| original | shadow surface | +3.15 | +3.15 | -0.0057 | +0.000 | 5/6 | 0.1094 |
| combined | full scan | +2.92 | +3.02 | +0.0006 | +0.118 | 4/6 | 0.3438 |
| combined | object | +0.45 | +0.46 | +0.0088 | -0.002 | 4/6 | 0.3438 |
| combined | shadow surface | -0.22 | -0.22 | +0.0059 | +0.000 | 3/6 | 0.6562 |

The original and combined seed groups and all frozen shadow-surface comparisons are descriptive. The original full-range arm reuses 18 verified reconstructions. All other primary-comparison models were rebuilt. The fixed shadow masks identify measured foreground observed as recoverably dark in at least two non-anchor input views. They were defined during the previous study. [Paired object effects and guards](scene_comparisons.csv) · [Per-camera support](geometry_by_camera.csv) · [Reused archive and file hashes](geometry_verdict.json)
