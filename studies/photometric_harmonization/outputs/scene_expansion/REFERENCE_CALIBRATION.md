# Calibration of held-out triangulated depth against the DTU scan

The calibration uses the three frozen held-out real photographs per object and the independent structured-light scan. It uses no reconstructed model or correction output. Each measured ray is a nearest-pixel scan-depth lookup at the observed feature coordinate. Depth errors measure camera-axis Z in millimetres. Lower absolute error indicates closer agreement.

## Per-scene agreement

Each MAE gives equal weight to the three cameras. P90, the fraction within 2 mm and the median sensitivity pool the paired observations within a scene. Coverage divides the number of distinct sampled pixels by eligible scan pixels on the same support. The same physical track may occur in all three cameras. The JSON retains per-camera counts and distributions.

| Scan | Support | Accepted triplets | Paired rays | Eligible pixels | Coverage | MAE (mm) | P90 abs. (mm) | Within 2 mm | Median sensitivity (mm) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 37 | full scan | 535 | 1,515 | 121,517 | 1.25% | 1.22 | 2.07 | 89.4% | 0.64 |
| 37 | object | 535 | 1,515 | 79,859 | 1.90% | 1.22 | 2.07 | 89.4% | 0.64 |
| 40 | full scan | 686 | 2,005 | 159,346 | 1.26% | 2.14 | 3.59 | 53.5% | 0.47 |
| 40 | object | 686 | 2,005 | 121,009 | 1.66% | 2.14 | 3.59 | 53.5% | 0.47 |
| 55 | full scan | 270 | 753 | 125,633 | 0.60% | 1.91 | 2.26 | 85.3% | 0.55 |
| 55 | object | 270 | 625 | 83,282 | 0.75% | 2.04 | 2.25 | 85.1% | 0.55 |
| 65 | full scan | 0 | 0 | 127,102 | 0.00% | n/a | n/a | n/a | n/a |
| 65 | object | 0 | 0 | 68,030 | 0.00% | n/a | n/a | n/a | n/a |
| 69 | full scan | 431 | 1,255 | 120,660 | 1.04% | 1.60 | 3.29 | 78.2% | 0.58 |
| 69 | object | 431 | 787 | 83,090 | 0.95% | 2.00 | 4.03 | 68.1% | 0.56 |
| 97 | full scan | 408 | 1,146 | 135,096 | 0.85% | 2.55 | 4.65 | 46.1% | 0.59 |
| 97 | object | 408 | 1,119 | 66,732 | 1.68% | 2.58 | 4.68 | 45.0% | 0.59 |

## Interpretation

Insufficient accepted SIFT triplets triggered the frozen three-view dense-match fallback on scans 37, 40, 55, 65, 69, 97. Triangulation requires positive camera depth in every view, at least 2 degrees of maximum inter-ray parallax and at most 1.5 pixels of reprojection error in each image.

Scan 65 produced 0 candidate dense triplets and zero accepted triplets. The verified pair counts were 12-19 (46), 12-28 (2,769), 19-28 (0). It still provides 68,030 measured object pixels across the three views.

On full scan support, 5 of 6 scenes have paired measurements. Their equal-scene mean MAE is 1.88 mm. The scene MAEs range from 1.22 to 2.55 mm, and distinct triangulated observations cover 0.60% to 1.26% of eligible pixels.

On object support, 5 of 6 scenes have paired measurements. Their equal-scene mean MAE is 1.99 mm. The scene MAEs range from 1.22 to 2.58 mm, and distinct triangulated observations cover 0.75% to 1.90% of eligible pixels.

The sensitivity estimate propagates independent 0.5-pixel coordinate noise in the six observed coordinates of a three-view track through triangulation. It assumes fixed camera calibration. Views retain depths with estimated sensitivity at most 20 mm. Pixel quantization, surface depth variation, incorrect correspondence, correlated matching errors and scan calibration can also affect the empirical residuals.

The 2 mm reconstruction rule is a predeclared minimum improvement in mean error between two models scored on identical scan-supported rays. This table measures individual triangulated-ray error and its limited spatial coverage. It supports interpreting the pseudo-reference as a secondary check and cannot establish the measurement noise or statistical uncertainty of a paired model difference. The primary comparison uses measured scan depths. Object-level paired results and seed variation determine the downstream verdict.
