# Direct scalar gain under unchanged support

The published safeguard attenuates a scalar change as the brightest frozen channel approaches one. Direct gain scales all three frozen linear channels equally and caps the multiplier once any channel would reach one. The symmetric and asymmetric direct heads share the complete zero-initialized parameterization and the original support. The asymmetric head doubles only positive interpolated logits before support multiplication.

## Checkpoint selection on scan 24

| Input | Selected update | Four-condition mean RMSE | Clean RMSE | Added saturated fraction on clean | Eligible updates |
|---|---:|---:|---:|---:|---|
| Published signed curve | 320 | 0.085374 | 0.009003 | 0.000179 | 0, 280, 320, 360 |
| Direct −1/+1 | 320 | 0.085357 | 0.008130 | -0.001554 | 0, 160, 200, 240, 280, 320, 360, 400 |
| Direct −1/+2 | 400 | 0.086284 | 0.007909 | -0.001468 | 0, 160, 240, 320, 360, 400 |

The three-arm refit reproduced the published curve's 11 validation checkpoints and its selected state tensor-for-tensor. Inference for that arm uses a byte-for-byte copy of the original checkpoint. Selection required clean RMSE ≤0.01 and clean saturated-pixel increase ≤0.005. Every transfer run uses the resulting fixed checkpoint.

## Same-pose input photos

| Method | Mean object RMSE | Mean object pooled PSNR (dB) | Mean SSIM | VGG LPIPS | Saturated fraction | Newly saturated vs raw |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 0.113823 | 19.1727 | 0.772077 | 0.182064 | 0.000247 | 0.000000 |
| Frozen selective | 0.109845 | 19.4367 | 0.775259 | — | 0.000881 | 0.000634 |
| Published signed curve | 0.105281 | 19.7501 | 0.774261 | 0.192422 | 0.000894 | 0.000647 |
| Direct −1/+1 | 0.105281 | 19.7497 | 0.773339 | 0.191802 | 0.004829 | 0.004671 |
| Direct −1/+2 | 0.104825 | 19.7819 | 0.773120 | 0.192528 | 0.005405 | 0.005225 |

The wider direct gain lowered image RMSE against the published curve on 3/6 objects. Scan 114 had the largest improvement (-0.003565). Across the other five, the mean paired difference was +0.000166. The symmetric comparison controls the effect of changing the gain rule before widening its positive range.

Eleven non-anchor camera images contribute equally within each object. RMSE and PSNR pool full-frame sRGB pixels, while SSIM, VGG LPIPS and saturation aggregate by camera. The six objects have equal weight. The secondary perceptual comparison uses raw and the three trained arms. Any channel equal to 255 marks a saturated pixel. Raw input was independently checked against each selected original DTU mixed-light image and targets against the original light-3 image at each same pose.

## Use of the brightening range

| Model | Requested >1 stop | Realized >1 stop | Largest realized stops | Mean realized gain (×) |
|---|---:|---:|---:|---:|
| Published signed curve | 0.0000% | 0.0000% | 0.99035 | 1.10658 |
| Direct −1/+1 | 0.0000% | 0.0000% | 0.99942 | 1.10322 |
| Direct −1/+2 | 3.2097% | 3.0755% | 1.85911 | 1.11709 |

Fractions include all 5,068,800 non-anchor pixel coordinates across the six objects. Gains are measured from the clamped frozen linear image before 8-bit encoding; a black pixel is assigned effective gain 1. Clipping can make realized gain smaller than requested. Gain tables additionally report graph-supported and dark-input denominators for each object; inspection of hidden targets was restricted to scoring.
