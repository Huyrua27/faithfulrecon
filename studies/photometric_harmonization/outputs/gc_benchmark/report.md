# Capped input preprocessing versus GC-ILA on DTU

**The capped model had the lowest mean depth error and the highest mean held-out PSNR and SSIM. Both GC-ILA variants produced less premature opacity.** The six-object comparison gives insufficient evidence for a consistent geometry advantage of capped preprocessing.

| Method | Full-scan MAE, mm ↓ | Foreground MAE, mm ↓ | Foreground premature opacity ↓ | Held-out PSNR, dB ↑ | Held-out SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| Capped input preprocessing | **43.25** | **27.69** | 0.1975 | **19.19** | **0.6717** |
| Foreground-fit GC-ILA | 47.26 | 30.98 | 0.1914 | 18.41 | 0.6629 |
| Broad-fit GC-ILA | 43.80 | 29.56 | **0.1820** | 17.41 | 0.6406 |

The opacity column averages accumulated opacity at least 20 mm in front of an independently measured object surface. The benchmark does not assign primitive-level floater labels. [All surface, opacity, bias and coverage means](geometry_overall.csv) · [Held-out RGB means](rgb_overall.csv)

## What was benchmarked

The candidate is the frozen 5×5 direct-gain model with its original correspondence support and a +1-stop cap on realized brightening. Its weights were trained to allow up to +2 stops. A previous fixed-weight comparison selected the cap for its foreground depth and lower premature opacity. Full range had previously achieved the lowest full-scan mean. [Previous model selection](../shadow_cap/report.md)

The capped model corrects its input photographs once, then trains vanilla 3DGS. GC-ILA uses the original mixed-light inputs and estimates a per-camera, per-channel log-affine transform of the rendered RGB during reconstruction. The primary variant fits on registered foreground. The second variant applies the teammate's original nonwhite rule to the uncomposited photographs. Both GC-ILA variants use training-view silhouettes to exclude saturated object pixels from the loss. Those masks are additional training information available to GC-ILA. The capped model uses a previously trained correction network and correspondence features. All held-out renders are evaluated directly against the same target light. [Frozen benchmark protocol](protocol.md) · [Input eligibility and mask registration](input_methods.md)

Scans 105, 106, 110, 114, 118 and 122 each used the same 12 physical-light training views, fixed cameras, initial point cloud from canonical training photographs, and 6,000 optimization steps at 320×240. Three withheld cameras (12, 19 and 28) supplied RGB and independent structured-light depth. Each object contributes equally after averaging over cameras and the six paired seeds. The study adds 72 GC-ILA reconstructions and reuses 36 verified capped-model reconstructions. These objects had already informed selection of the cap. The benchmark measures performance on them under matched settings. [Split and material notes](../fresh_scene_staging/SPLIT.md)

## Primary comparison with foreground-fit GC-ILA

The capped model lowered mean full-scan depth MAE by 4.01 mm and foreground MAE by 3.30 mm. Five of six objects favored it on the full scan (one-sided exact scene sign p = 0.1094) and four of six on foreground (p = 0.3438). The prespecified general depth advantage required both tests below 0.05. Restricting each comparison to rays with valid depth in both arms gave nearly the same gains (3.88 and 3.31 mm).

The capped model also increased mean premature opacity by 0.0119 across the full scan and 0.0062 on foreground, indicating more estimated opacity at least 20 mm ahead of measured surfaces. Valid-depth coverage changed by −0.047 and +0.036 percentage points, respectively. The original triplet (seeds 0–2) produced zero objects passing both the full-scan and foreground safeguards. The second triplet (seeds 3–5) produced three (105, 110 and 114). No object passed in both triplets.

Scan 105 supplied the largest gain over foreground-fit GC-ILA, at 17.23 mm on foreground. Scan 122 moved in the other direction, with 2.95 mm higher foreground error and 0.0904 more premature opacity. As a descriptive sensitivity check, omitting scan 105 reduces the mean foreground gain over the primary comparator from 3.30 to 0.51 mm. All six objects remain in the primary analysis. [All six leave-one-object-out comparisons](leave_one_object_out.csv)

![Paired six-seed depth gains on each measured object](paired_depth.png)

## Comparison with the teammate's broad-fit rule

With the broader fit, GC-ILA came within 0.54 mm of the capped model on the full scan. The capped model lowered foreground MAE by 1.87 mm on average, with **three objects favoring each method**. It improved held-out PSNR by 1.78 dB on average and had higher PSNR on all six objects. Broad-fit GC-ILA reduced premature opacity by 0.0202 on the full scan and 0.0156 on foreground relative to the cap. Two objects passed both engineering checks in the first triplet and none did in the second. The three methods' mean MAE on the earlier frozen subset of repeatedly darkened surfaces was 21.11 mm for the cap, 23.80 mm for foreground-fit GC-ILA and 22.43 mm for broad-fit GC-ILA. [Per-object gains](paired_scenes.csv) · [Shared-ray and cohort comparisons](geometry_report.md)

## Timing and interpretation

Recorded median time per 6,000-step reconstruction was 66.5 s for the cap, 84.1 s for foreground-fit GC-ILA and 79.1 s for broad-fit GC-ILA on the same RTX 4060 Laptop GPU. These are training-launch wall times with up to two concurrent jobs. They exclude preprocessing, correspondence extraction, training-mask preparation and held-out scoring. They cannot establish a total pipeline speedup. [Training-time distributions](runtime.csv)

The capped model remains the strongest input-preprocessing candidate on the evaluated objects. The experiment also identifies a meaningful advantage of GC-ILA for the original research objective of suppressing opacity in front of surfaces. A claim that the network improves geometry over GC-ILA would require that foreground depth improvement persists across objects and reconstruction seeds while preserving the opacity safeguard. The separate teammate results use synthetic camera perturbations, different views and a different renderer. Their measurements describe a different task. [Historical GC-ILA context](historical_context.md)

One broad-fit training attempt on scan 122, seed 2, encountered a CUDA illegal-instruction error. It completed on an identical-settings retry and underwent the same audits as every other fit. The early failure logs were retained. The matched study covers 108 reconstructions and 324 held-out views. [Reconstruction inventory](reconstructions.csv) · [Reproduction instructions and evidence dependencies](reproduce.md)

A second scorer independently read the physical arrays. It matched all 648 primary per-camera depth/coverage rows, confirmed 432 paired common-ray comparisons, and reproduced all 48 triplet engineering decisions. [Independent check](independent_check.json)
