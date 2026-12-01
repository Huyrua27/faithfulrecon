# What GC-ILA compares

GC-ILA fits a per-camera, per-channel affine transformation from the logarithm of rendered RGB to the logarithm of the observed training photograph. At each training visit, the coefficient update is closed-form and detached from autograd. The rendered RGB passes through the resulting transform on eligible pixels for the reconstruction loss. The held-out renderer applies no alignment. The capped model transforms the input images once and feeds them to the vanilla trainer. The benchmark compares these full methods, including their different information and training objectives.

The frozen local primary form, `gc_mixed`, restricts its transformation to registered object pixels with at least one observed channel below 0.99. The sensitivity form, `gc_literal`, applies the teammate’s literal nonwhite rule over the entire captured photograph. In both, target intensities must be strictly between 0.02 and 0.98 to fit a channel, and all three channels need more than 64 samples. The fit uses ridge 0.001 toward unit slope, slope clipping to [0.5, 2] before gauge projection, coefficient EMA 0.2, and a geometric-mean-one slope and mean-zero bias over seen cameras, per channel. Both masked RGB L1 and SSIM exclude object pixels with any observed channel at least 0.98. Both variants use registered training silhouettes for that exclusion. The teammate originally used white-composited photographs. On our original photographs the literal rule can transform the table and background. The original notebook, frozen local protocol and implementation checks are bound by SHA-256 in the source inventory. Original v3 result table (team archive)

## Historical evidence on these objects

The original v3 result table contains 36 GC-ILA rows on the six benchmark objects, covering clean and strong conditions at each of seeds 0–2, with 36 matched vanilla rows. The underlying appearance mode is `gc_log` with tag `_std_gc_sat`. Across all 15 objects the table contains 90 such GC-ILA rows. In the v5 table GC alone and GC plus CAGS were restricted to scans 63 and 83 at seed 0. The six benchmark objects have 60 v5 vanilla rows from two seeds and five levels, with zero v5 GC-ILA rows. Original v5 table (team archive)

For the table below, pair synthetic strong with clean inside each scene, seed and method, average the three seed differences, then take the median across these same six scenes. The companion CSV contains all twelve matched scene and method estimates. The source experiment uses eight views, white compositing, gsplat, and synthetic exposure/white-balance/gamma changes. Its Chamfer metric uses that experiment’s native scale. The weight outside the 0.01 surface tolerance and scan-ray premature opacity at 20 mm are different quantities. Only the present six-seed local reconstructions supply matched physical-light benchmark scores.

| Within-method median strong minus clean | Vanilla | GC-ILA |
|---|---:|---:|
| Off-surface weight, Wfloat_01 | +0.02997 | −0.00030 |
| Chamfer, source units | +0.00506 | +0.00034 |
| F-score at 0.01 | −0.1594 | −0.0109 |
| PSNR (dB) | −4.39 | −0.30 |

Our earlier local physical-light experiment used the same 12-view/6,000-step Graphdeco family on scans 63 and 83 with seeds 0–2. The foreground-adapted form passed the joint depth, premature-opacity and coverage guard only on the foreground of scan 63 across four scene/support comparisons against raw. The literal form passed both supports on 83 and neither on 63. Those two objects supplied the prior evidence for choosing and freezing the local GC-ILA variants.

The classical local controls used in earlier work (joint global gains, dense or sparse local gain fields and affine fits) correct photographs before reconstruction. Their archived per-image scores measure photometric change. The new geometry comparison requires completed GC-ILA reconstructions and matching scan-ray evaluations.

