# Curved baseline replication and reconstruction repeatability

Positive depth gain means the two-stop model reconstructed surfaces with lower mean absolute depth error than the existing curved model. Opacity change is full range minus the curved model. A positive opacity change means more opacity 20 mm or further in front of a measured surface.

| Scan | Full scan gain, original → fresh (mm) | Foreground gain, original → fresh (mm) | Fresh foreground seeds favoring full | Fresh foreground opacity change |
|---:|---:|---:|---:|---:|
| 105 | +31.16 → -12.85 | +46.68 → -20.20 | 2/3 | +0.0598 |
| 106 | +0.30 → +1.86 | +1.37 → -0.61 | 1/3 | +0.0078 |
| 110 | -2.55 → +13.00 | -11.28 → +11.64 | 3/3 | -0.0366 |
| 114 | -5.63 → +5.45 | -0.94 → +3.82 | 1/3 | -0.0149 |
| 118 | -2.04 → +19.17 | -2.58 → +22.82 | 3/3 | -0.0742 |
| 122 | +10.81 → +17.57 | -0.21 → +16.42 | 3/3 | +0.0398 |

## Identical-input repeats

Each cell compares two independent 3DGS training launches with the same numbered seed, trainer-consumed RGB bytes, poses, initialization, software and flags. Differences are in per-seed, camera-averaged depth MAE. The last column measures the actual cap intervention on the same object, region and numbered seeds against the first full-range launch.

| Scan | Support | Second − first, seeds 3 / 4 / 5 (mm) | Mean absolute repeat difference (mm) | Mean absolute cap difference (mm) |
|---:|---|---:|---:|---:|
| 105 | full scan | -1.98 / -70.76 / -3.86 | 25.53 | 34.57 |
| 105 | object | +2.16 / -101.99 / -1.10 | 35.08 | 42.74 |
| 122 | full scan | -3.35 / +14.90 / +11.34 | 9.87 | 7.76 |
| 122 | object | -1.39 / +1.70 / +16.01 | 6.37 | 3.54 |

These two objects were selected before the new runs because they influenced earlier findings. Three repeat pairs per object give a scale for variation under this GPU backend. They cannot estimate repeatability across the full population of DTU objects.
