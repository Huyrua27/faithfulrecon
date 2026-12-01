# 3DGS training-seed replication

**DTU scan 1 · 12 training views · 25 November 2026**

Eight additional 3DGS reconstructions completed. **The ranking between the global and global-plus-local corrections changed with the training seed.** Adding the local field improved depth MAE over raw mixed lighting at all three seeds and increased premature opacity at all three. The 98.03 mm canonical-light error at camera 12 was specific to the original seed in this replication.

## Scan-depth MAE

Values are in millimeters, averaged equally across held-out cameras 12, 19, and 28. The scan support is fixed. Valid depth coverage averaged 99.58–100% across each run’s three held-out views.

| Input | Seed 0 | Seed 1 | Seed 2 | Mean across seeds |
|---|---:|---:|---:|---:|
| Captured canonical light | 41.05 | 21.35 | **9.93** | 24.11 |
| Raw mixed lighting | 24.33 | 20.04 | 19.64 | 21.33 |
| Global correction | **17.20** | 17.25 | 19.73 | 18.06 |
| Global + local correction | 21.58 | **13.24** | 12.93 | **15.92** |

- The local field improved depth MAE relative to raw mixed lighting by 2.75, 6.79, and 6.71 mm at seeds 0, 1, and 2. Mean premature opacity at 20 mm increased by 0.0127, 0.0006, and 0.0067, respectively. Mean opacity across seeds was 0.0962 for raw, 0.1077 for global, and 0.1029 for global plus local.
- Global correction won among corrected inputs at seed 0. The local field won at seeds 1 and 2. The seed-0 to seed-1 ranking reversal also holds when inspecting only cameras 19 and 28, so camera 12 alone cannot explain it.
- At camera 12 under canonical light, MAE was 98.03, 30.37, and 10.20 mm. Mean signed bias was −96.36, −27.31, and −4.87 mm. The share of supported rays with predicted depth more than 50 mm too near fell from 59.8% to 20.3% and 5.0%. Depth coverage was 100% for all three runs. The error maps show a spatially concentrated near-depth error whose size changes with seed.

## Controls and reproducibility

The four arms reused byte-for-byte training images, camera files, and the same initialization PLY. They reused the original renderer revisions, 1,500-iteration training command, held-out image split, scan support, and correspondence arrays. The launcher set Python, NumPy, and PyTorch RNGs after upstream 3DGS initialized its runtime. The training seed therefore affects both camera sampling and random Gaussian splitting. This experiment tracked their combined effect.

The original seed-0 checkpoints were re-rendered and checked against the saved primary metrics before the new training runs. Input and reference hashes stayed unchanged. All eight new checkpoint hashes and training log seed markers were verified. The full PNG exports, checkpoints, and model logs remain in the pilot workspace. The evidence archive contains the launcher, file hashes, trained-model metrics, run logs, held-out renders, and depth and opacity maps.

This is a three-seed replication on one scene and one training subset. The local field’s depth improvement is repeatable in this subset. Its higher premature opacity means this result does not establish an overall geometry improvement. The benchmark and trainable-model gate remain in development.

## Artifacts

### Follow-up on the same held-out rays

We compared archived global-plus-local and raw mixed-light renders on scan 1. Each camera–seed pair uses identical rays with positive, finite scan and rendered depth for both models and finite opacity measurements at all three tolerances. We computed fractions and mean differences within each map, then weighted the three cameras and three seeds equally. The common-depth mask can yield slightly different opacity means from the original opacity-only evaluation.

At the 20 mm tolerance, 59.7% of common rays had lower absolute depth error after correction. On 18.2% of all common rays, absolute depth error fell and premature opacity rose on the same ray. On 13.3% of all common rays, depth improved by more than 1 mm and opacity increased by more than 0.01. Those last cutoffs illustrate the magnitude of the overlap and were selected after the runs.

Mean premature opacity rose at every tested tolerance for each seed. Pooled with equal camera and seed weights, the increases were 0.0105 at 10 mm, 0.0066 at 20 mm, and 0.0055 at 40 mm. Changing the tolerance within this range preserves the direction of the effect. These are descriptive comparisons from one scene and one view subset. Repeated rays across seeds share the same reference geometry.

The [comparison script](compare_same_rays.py) takes the original seed-replication run directory as its only argument. The [per-camera and per-seed results](same_ray_metrics.json) include mask counts and all three tolerance settings.

### Replication files

[Results by seed](by_seed.csv) · [Results by held-out camera](per_view.csv) · [Diagnostic figure](seed_diagnostics.png) · [Evidence archive](seed_evidence.zip) · [Original pilot report](../DTU_pilot_report.md)

To reproduce, use the same CUDA environment and pilot workspace described in the [pilot setup](../research/README.md). Run the launcher from MVRL or extract it from the evidence archive. Supply the original pilot root and a fresh run directory.

```powershell
python scripts/replicate_training_seeds.py --pilot-root "<original pilot workspace>" --run-dir "<fresh run directory>" --seeds 1 2
```
