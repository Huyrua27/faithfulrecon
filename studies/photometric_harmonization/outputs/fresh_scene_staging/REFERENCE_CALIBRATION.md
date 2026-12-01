# Calibration of held-out triangulated depth against the DTU scan

The calibration uses the three frozen held-out real photographs per object and the independent structured-light scan. It uses no reconstructed model or correction output. Each measured ray is a nearest-pixel scan-depth lookup at the observed feature coordinate. Depth errors measure camera-axis Z in millimetres. Lower absolute error indicates closer agreement.

## Per-scene agreement

Each MAE gives equal weight to the three cameras. P90, the fraction within 2 mm and the median sensitivity pool the paired observations within a scene. Coverage divides the number of distinct sampled pixels by eligible scan pixels on the same support. The same physical track may occur in all three cameras. The JSON retains per-camera counts and distributions.

| Scan | Support | Accepted triplets | Paired rays | Eligible pixels | Coverage | MAE (mm) | P90 abs. (mm) | Within 2 mm | Median sensitivity (mm) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 105 | full scan | 363 | 1,035 | 129,464 | 0.80% | 1.79 | 3.22 | 68.0% | 0.55 |
| 105 | object | 363 | 1,035 | 76,580 | 1.35% | 1.79 | 3.22 | 68.0% | 0.55 |
| 106 | full scan | 0 | 0 | 117,620 | 0.00% | n/a | n/a | n/a | n/a |
| 106 | object | 0 | 0 | 83,077 | 0.00% | n/a | n/a | n/a | n/a |
| 110 | full scan | 24 | 64 | 96,580 | 0.07% | 4.40 | 10.64 | 40.6% | 0.61 |
| 110 | object | 24 | 46 | 59,313 | 0.08% | 5.55 | 10.98 | 23.9% | 0.61 |
| 114 | full scan | 1010 | 2,976 | 120,211 | 2.48% | 2.05 | 3.99 | 64.6% | 0.57 |
| 114 | object | 1010 | 2,721 | 96,936 | 2.81% | 2.15 | 4.08 | 61.6% | 0.57 |
| 118 | full scan | 49 | 143 | 106,454 | 0.13% | 1.30 | 2.70 | 81.1% | 0.52 |
| 118 | object | 49 | 143 | 72,793 | 0.20% | 1.30 | 2.70 | 81.1% | 0.52 |
| 122 | full scan | 171 | 507 | 97,655 | 0.52% | 1.60 | 3.14 | 70.4% | 0.48 |
| 122 | object | 171 | 506 | 62,049 | 0.82% | 1.60 | 3.11 | 70.6% | 0.48 |

## Interpretation

Insufficient accepted SIFT triplets triggered the frozen three-view dense-match fallback on scans 105, 106, 110, 114, 118, 122. Triangulation requires positive camera depth in every view, at least 2 degrees of maximum inter-ray parallax and at most 1.5 pixels of reprojection error in each image.

Scan 106 produced 0 candidate dense triplets and zero accepted triplets. The verified pair counts were 12-19 (0), 12-28 (2,489), 19-28 (0). It still provides 83,077 measured object pixels across the three views.

On full scan support, 5 of 6 scenes have paired measurements. Their equal-scene mean MAE is 2.23 mm. The scene MAEs range from 1.30 to 4.40 mm, and distinct triangulated observations cover 0.07% to 2.48% of eligible pixels.

On object support, 5 of 6 scenes have paired measurements. Their equal-scene mean MAE is 2.48 mm. The scene MAEs range from 1.30 to 5.55 mm, and distinct triangulated observations cover 0.08% to 2.81% of eligible pixels.

The sensitivity estimate propagates independent 0.5-pixel coordinate noise in the six observed coordinates of a three-view track through triangulation. It assumes fixed camera calibration. Views retain depths with estimated sensitivity at most 20 mm. Pixel quantization, surface depth variation, incorrect correspondence, correlated matching errors and scan calibration can also affect the empirical residuals.

The 2 mm reconstruction rule is a predeclared minimum improvement in mean error between two models scored on identical scan-supported rays. This table measures individual triangulated-ray error and its limited spatial coverage. It supports interpreting the pseudo-reference as a secondary check and cannot establish the measurement noise or statistical uncertainty of a paired model difference. The primary comparison uses measured scan depths. Object-level paired results and seed variation determine the downstream verdict.
