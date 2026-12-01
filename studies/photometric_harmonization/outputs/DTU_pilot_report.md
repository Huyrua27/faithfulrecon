# Geometry-first photometric harmonization

**Development pilot · 25 November 2026**

The pilot ran 32 reconstructions using unchanged upstream 3DGS, with classical photometric preprocessing. Mixed physical lighting more than doubled scan-depth MAE on both DTU scenes with six training views. Adding a local correction improved geometry on both, while the global-only fit increased depth error on both. The local correction still left a gap to the captured canonical-light reconstructions, and raw mixed-light inputs gave better held-out RGB PSNR than the local correction. The project remains at the classical-baseline stage.

## Six-view controlled reconstructions

Each cell gives the scene mean of three held-out cameras. Depth MAE is computed against the independently measured DTU structured-light point cloud on the fixed supported pixels. Premature opacity uses a 20 mm tolerance and a conservative 10 mm center-depth bin. The same poses, initialization, training settings, renderer and held-out references are used within each scene.

| Input condition and correction | Scan 1 depth MAE, mm | Scan 6 depth MAE, mm | Scan 1 premature opacity | Scan 6 premature opacity |
|---|---:|---:|---:|---:|
| Captured canonical light | 14.69 | 11.68 | 0.114 | 0.126 |
| E1 exposure, raw | 25.39 | 19.44 | 0.167 | 0.162 |
| E1 exposure, scalar fit | 15.84 | 10.52 | 0.121 | 0.117 |
| E2 white balance, raw | 22.17 | 11.39 | 0.122 | 0.125 |
| E2 white balance, RGB gains | 17.08 | 12.03 | 0.097 | 0.126 |
| E3 physical lighting, raw | 33.24 | 33.16 | 0.168 | 0.233 |
| E3 physical lighting, histogram | 29.22 | 37.52 | 0.221 | 0.287 |
| E3 physical lighting, global | 38.23 | 35.82 | 0.191 | 0.235 |
| E3 physical lighting, global + local | **22.51** | **28.41** | **0.152** | **0.193** |
| E4 combined, raw | 31.69 | 69.05 | 0.161 | 0.281 |
| E4 combined, global | 32.21 | 31.86 | 0.168 | 0.243 |
| E4 combined, global + local | **20.01** | **24.98** | **0.123** | **0.198** |

The E3 local fit reduced depth MAE by **10.73 mm on scan 1** and **4.75 mm on scan 6** compared with raw E3. It also reduced the fixed-match linear RGB residual from 0.0959 to 0.0824 and from 0.1228 to 0.0899. Its same-pose canonical PSNR rose by 0.96 dB and 0.08 dB, respectively. The luma-gradient discrepancy increased slightly relative to raw on both scenes, and held-out PSNR fell by 0.08 dB and 1.43 dB. Held-out LPIPS improved from 0.453 to 0.420 on scan 1 and worsened from 0.418 to 0.445 on scan 6. Clean input had zero perturbation and was pixel-identical at the adapter’s output resolution. Running correction on those clean inputs still changed every non-anchor image, even though it lowered within-graph residuals.

## Recoverable exposure control

The symmetric E1 runs clipped up to 40.76% of pixels in one scan 1 frame and up to 39.96% in one scan 6 frame. The companion run applies only 0–0.45 stops of attenuation. It added zero clipped pixels in either scene.

| Recoverable E1 input | Scan 1 depth MAE, mm | Scan 6 depth MAE, mm | Scan 1 premature opacity | Scan 6 premature opacity |
|---|---:|---:|---:|---:|
| Raw attenuation | 18.58 | 10.92 | 0.112 | 0.112 |
| Scalar exposure fit | 29.19 | 12.89 | 0.110 | 0.125 |

The scalar fit lowered the fixed match residual on both scenes and increased depth MAE on both. On scan 6, the fit applied −0.96 stops at view 27 after an injected attenuation of about −0.04 stops. That failure shows the overlap objective can favor matching a scene’s apparent cross-view brightness at the expense of recovering the known camera perturbation. The cause of the underlying canonical-view brightness differences was not isolated.

## Nested 12-view comparison

Scan 1 retained the six original training cameras, shared initialization and fixed held-out reference. The additional inputs changed the reconstruction training views and the set of image pairs available to the corrector.

| Input and correction | 6 views depth MAE, mm | 12 views depth MAE, mm | 6 views premature opacity | 12 views premature opacity |
|---|---:|---:|---:|---:|
| Captured canonical light | 14.69 | 41.05 | 0.114 | 0.162 |
| Physical lighting, raw | 33.24 | 24.33 | 0.168 | 0.108 |
| Physical lighting, global | 38.23 | **17.20** | 0.191 | **0.099** |
| Physical lighting, global + local | **22.51** | 21.58 | **0.152** | 0.121 |

The local fit improved depth over raw by 2.75 mm at 12 views and 10.73 mm at six views. At 12 views the global fit improved on both. The canonical 12-view anomaly was concentrated in held-out camera 12, where the depth MAE was 98.03 mm and mean signed bias was −96.36 mm with 100% depth coverage. The other two canonical held-out cameras had 13.34 and 11.79 mm MAE. The affected view also shows elevated pseudo-depth error, so the failure appears in both reference paths. The two settings use a single nested subset on a single scene and provide limited evidence for a sparsity effect.

## Matcher comparison

On 20 fixed cross-view development pairs across cases, the scan-backed accuracy–coverage comparison supported retaining RoMa v2 for the pilot. At a raw confidence threshold of 0.4 and the same forward–backward and epipolar limits, v2 retained 99.1% of mutually scan-supported samples, with 0.377 px mean endpoint error on accepted samples. RoMa v1 retained 88.4% with 0.356 px mean error on its accepted samples. On E3 alone, coverage was 98.8% versus 84.3%, and mean accepted errors were 0.397 versus 0.370 px. Same-pose coverage was 92.4% versus 75.6%. Average pair times including bidirectional inference and cache writes were 0.55 s for v2 and 0.44 s for v1. Native confidence scales and deployed resolutions differ, so the archived accuracy–coverage curves give context for these operating-point comparisons.

## Geometry validation

- The CPU synthetic tests check color-space round trips, exact identity, gain and local-field recovery, resize and camera coordinates, forward–backward matching, reprojection, compositing and missing-depth coverage. On CUDA a Gaussian placed at 2 m returned 2 m with zero measured depth error and zero premature opacity. The auxiliary passes left its RGB render bit-identical.
- The CPU injection fixture returned zero premature opacity in the clean control and 0.0158 mean opacity after injecting five primitives. Among the three injected primitives that met the two-view support criterion, two were detected. Precision was 1.00, recall 0.67, F1 0.80 and average precision 0.83. The missed primitive was 5 mm in front of the surface, inside the 18 mm tolerance. A very low-support injection and an out-of-frame injection were excluded by the fixed visibility rule. CUDA color-coded contributions matched the independent auxiliary free-space pass within the GPU fixture’s numerical tolerance.
- The held-out SIFT graph supplied a sparse reprojection diagnostic but too few complete triplets on either scene. Fixed three-way RoMa v2 tracks supplied 919 and 569 pseudo-reference points on scans 1 and 6. Where these sparse tracks overlapped measured geometry, pseudo-depth MAE was 1.64–1.90 mm over the six scene-view pairs. Approximately 41–56% of each held-out image had supported scan depth. These masks include the captured substrate where the scan supported it.
- On the 2,427 and 1,656 held-out rays supported by both depth sources, scan- and pseudo-reference mean premature opacities ranked the 12 reconstructions per scene similarly. Spearman rank correlations were 0.986 and 0.993, with average per-ray absolute opacity differences of 0.0118 and 0.0112 across models. Maximum disagreement on the 0.1 opacity flag was 3.2% and 4.2%. This comparison covers only the rays retained by both methods, and RoMa v2 also supplies correction correspondences on separate training photographs.
- Full-model GPU renders traced 288 selected real Gaussian primitives across the canonical, raw E3 and local E3 reconstructions. The evaluator flagged 142 of 144 foreground-screened candidates and zero of 144 surface-proximate controls. Screening already uses scan-relative center depth, so these counts confirm the attribution path and show foreground candidates even in the canonical models. They cannot establish natural-artifact precision or recall.

## Research status

| Hypothesis | Evidence from the development pilot |
|---|---|
| H1 · Photometric inconsistency affects geometry | Supported for six-view physical lighting in both scenes and for the stronger exposure stress test. Mild exposure and white-balance behavior was scene-dependent. The nested canonical anomaly and the combined case prevent a monotonic severity claim. |
| H2 · Joint correction improves on independent or sequential correction | Global + local beat histogram matching in depth and premature opacity on both E3 scans. The spatially richer method answers only this specific comparison. Sequential correction and a capacity-matched independent method remain open. |
| H3 · Dense matches add value beyond strong alternatives | Open. The matcher accuracy comparison and the photometric-global comparison alone cannot isolate the incremental benefit of dense guidance. Sparse-track correction, capacity-matched ablations and a verified CHROMA run are pending. |
| H4 · Spatial correction helps physical-light cases and preserves detail | The geometry part has positive evidence under the six-view E3 protocol. Texture preservation is unresolved because gradient discrepancies did not consistently improve and the metric mixes material texture with shading. |
| H5 · Pseudo-references support automated artifact assessment | Scan/pseudo agreement and controlled injection support the evaluator on the sampled rays. The limited selected sample of real Gaussian candidates lacks independent primitive labels. |

## Limits and next gate

This is development evidence from two scenes, one held-out split, one corruption seed and one 3DGS seed. It uses 320×240 images, short reconstruction runs and oracle-assisted initialization. Treat view-level numbers as dependent diagnostics. A confirmatory run needs scene-disjoint test scenes, more seeds and independently chosen severity ranges. The available calibration and scan masks support depth and free-space scoring. Surface mesh extraction, the official DTU point-cloud accuracy/completeness protocol, validated material masks, and full real-scene primitive labels are outstanding. The projected point-cloud first-surface proxy cannot classify unobserved space.

The pilot covers specification baselines B0, B1, B2, B5 and the captured canonical condition. The stronger affine or nonlinear classical baseline (B3), independent enhancement (B4), CHROMA (B6), and reconstruction-stage comparisons remain pending. The 24- and 48-view configurations, normal and extracted-surface metrics, and broader ablations were deferred. The real measurements came from a local GPU with readily available official scans, so these omissions reflect development scope and evidence, with no unresolved data or renderer blocker for the reported runs.

The observed classical failure is specific enough to study without a learned network. Global gains make physical-light geometry worse in both six-view scenes, and overlap residual alone rewards modifying even consistently lit inputs. Extending the study requires sharper ablations of match selection, exposure recovery and local regularization, plus comparison with existing harmonization methods on a scene-disjoint split. No trainable correction model was implemented.

See the [methods and decisions](research/METHODS.md) and [reproduction commands](research/README.md) for the full protocol, build recoveries, verified literature pointers and manifest definitions. The [evidence pack](DTU_pilot_evidence.zip) contains the exact six-view source snapshot, metrics and masks, photometric corrections, heatmaps, match diagnostics and run provenance. The [reconstruction table](reconstruction_by_scene.csv), [photometry table](photometry_by_scene.csv), and [diagnostic figure](dtu_diagnostics.png) are available separately.
