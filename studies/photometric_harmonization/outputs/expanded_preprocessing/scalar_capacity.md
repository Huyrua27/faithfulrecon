# How much input error can a scalar correction remove?

Post-hoc, target-assisted capacity diagnostic on the six transfer objects. Each observation uses the same three channels of the same input pixel and hidden canonical pixel at the same camera pose. The 66 non-anchor cameras contribute 5,068,800 full-frame pixel coordinates. All candidate gains are fitted independently per pixel in continuous linear RGB. The reported sRGB error is attained after display encoding and rounding. A different gain can minimize a display-space objective. These idealized fits use canonical targets unavailable at deployment and were never reconstructed.

| Method | Mean scene linear RMSE | Mean scene uint8 sRGB RMSE |
|---|---:|---:|
| Frozen selective | 0.156700 | 0.157375 |
| Learned signed field | 0.151064 | 0.149636 |
| Independent pixel, existing support and tone limits | 0.139959 | 0.137315 |
| Independent pixel, full support, same tone limits | 0.121962 | 0.116387 |
| Full support, direct gain between 0.5× and 2× up to gamut | 0.102086 | 0.106769 |
| Full support, any nonnegative common gain up to gamut | 0.031699 | 0.020987 |

Each scene first pools its eleven equal-size non-anchor images. The table then averages the six scene RMSEs equally. Original PNG readback reproduces the baseline sRGB scores. The oracle uses the exact frozen floating-point RGB before 8-bit display encoding.

For a frozen linear RGB pixel x and canonical pixel y, the unrestricted scalar least-squares solution is (x·y)/(x·x). A black base pixel remains black. Clamp the solution to each allowed multiplier interval. For peak channel m and supported log gain s, the deployed curve permits multiplier exp(s)/(1+m(exp(s)−1)), with s between ±log(2) times the frozen pixel support. Its bounds meet at 1 for peak m=1. The direct-gain row removes this headroom curvature while preserving the one-stop cap and output gamut. The free-ray row relaxes the cap, using the closed interval from zero to 1/m.

## Where the signed model’s error remains

The following disjoint terms exactly partition the signed model’s equal-object mean linear MSE. Improvements correspond to relaxing constraints in the displayed order. Another relaxation order can attribute their interactions differently. The free-ray residual splits into the squared component perpendicular to a nonzero RGB ray, additional error when the required point on that ray falls outside gamut, and error on an entirely black frozen pixel.

| Source of signed model error | Linear MSE | Fraction |
|---|---:|---:|
| Prediction and spatial tying under the existing envelope | 0.0031658 | 12.39% |
| Absent support, dark or disconnected bypass, and soft taper | 0.0052769 | 20.64% |
| Headroom curve with fixed endpoints | 0.0051913 | 20.31% |
| Remaining one-stop gain limit | 0.0105845 | 41.41% |
| Non-dark source, target color off the frozen ray | 0.0008620 | 3.37% |
| Dark nonzero source, target color off the frozen ray | 0.0000131 | 0.05% |
| Target projection beyond the RGB gamut | 0.0004672 | 1.83% |
| Black frozen RGB, positive target energy | 0.0000000 | 0.00% |

## Same-pose sRGB RMSE by object

| DTU | Frozen | Signed | Perfect prediction within envelope | Full support | Direct one-stop | Free scalar |
|---|---:|---:|---:|---:|---:|---:|
| 37 | 0.149092 | 0.132045 | 0.120322 | 0.115605 | 0.104763 | 0.024474 |
| 40 | 0.192884 | 0.181466 | 0.172576 | 0.151874 | 0.140993 | 0.026729 |
| 55 | 0.141381 | 0.138841 | 0.126980 | 0.098615 | 0.093825 | 0.013523 |
| 65 | 0.173507 | 0.167780 | 0.155785 | 0.132550 | 0.122946 | 0.032824 |
| 69 | 0.107533 | 0.107814 | 0.090413 | 0.073376 | 0.071147 | 0.014516 |
| 97 | 0.179850 | 0.169870 | 0.157811 | 0.126301 | 0.106940 | 0.013854 |

## Support and dark pixels

The dark bypass uses raw maximum linear channel ≤0.005. All-black frozen pixels are counted first, then other dark pixels, then disconnected and unsupported bright pixels. Other bright pixels are split at full support. Columns are contributions to whole-image per-channel linear MSE, so they add across rows.

| Pixel subset | Pixel fraction | Signed MSE contribution | Existing envelope oracle | Free scalar oracle |
|---|---:|---:|---:|---:|
| black_base | 0.04% | 0.0000000 | 0.0000000 | 0.0000000 |
| dark_source_nonblack | 17.08% | 0.0006456 | 0.0006456 | 0.0000150 |
| disconnected_bright | 12.52% | 0.0051639 | 0.0051639 | 0.0003030 |
| unmatched_bright | 23.36% | 0.0078208 | 0.0078208 | 0.0003303 |
| partial_support_bright | 11.06% | 0.0027354 | 0.0020592 | 0.0001642 |
| full_support_bright | 35.95% | 0.0091951 | 0.0067056 | 0.0005299 |

## How much scalar range is useful?

These target-assisted fits use full support and direct gamut-limited gain. The last columns count all scored pixel coordinates whose free optimum on a nonzero RGB ray requires more darkening or brightening than the indicated interval. Every row still grants perfect knowledge of the target.

| Gain bound in stops | Mean scene linear RMSE | Mean scene uint8 sRGB RMSE | Require more darkening | Require more brightening |
|---|---:|---:|---:|---:|
| ±1 | 0.102086 | 0.106769 | 3.07% | 32.39% |
| ±2 | 0.078079 | 0.079177 | 0.19% | 14.84% |
| ±3 | 0.063951 | 0.060290 | 0.01% | 7.19% |
| ±4 | 0.054033 | 0.045566 | 0.01% | 3.76% |

The next input-only test should compare the existing predictor with a confidence-aware scalar field that can darken bright endpoints and use a larger gain range when neighboring views support the direction and magnitude. Keep the reference fixed and the zero-evidence fallback explicit. Compare the change of gain range and the change of evidence coverage separately. The free-scalar result gives limited incentive to add RGB output channels first on these six objects. The difference between the learned and independently fitted fields combines prediction and spatial representation, so it cannot identify grid resolution as the cause. Geometry and clean-image stability would require fresh tests of an implementable model.

The per-camera, per-scene, regional and error-budget tables sit beside this report. The audit records source and artifact fingerprints, pixelwise nesting and numerical budget closure. Run `python scripts/expanded_scalar_capacity.py <research-root>` to regenerate the diagnostic.
