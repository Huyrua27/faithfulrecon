# Frozen signed-tone network and luminance-guide experiment

Across six new DTU objects, the signed tone field changed mean non-anchor sRGB RMSE from 0.15737 to 0.14964 against the frozen selective model (4.92% lower, 5/6 objects improved). These are same-pose physical-light image comparisons. Geometry uses separate held-out cameras and fixed measured depth.

## What changed

The frozen selective CNN attenuates a classical global and local RGB gain proposal. The added 11,089-parameter head reads the 15×20 appearance, prior, support and matched-color maps and outputs 25 signed scalar corrections. A headroom-preserving tone curve applies the supported 5×5 field in linear RGB. The transfer objects provide the input photos and an observed canonical-light anchor. A hidden same-pose canonical photo supplies only the score for each other camera. The frozen base, zero head, saturated endpoint and disconnected views are checked explicitly. The largest potential pre-clamp value of the frozen base can exceed one; this extension operates on its clamped output.

The capacity-matched ablation removes the additional head’s explicit matched-color channels while preserving the full base network, support and classical proposal. Its only eligible validation checkpoint was update zero. Every one of its 72 exported PNGs is byte-identical to the corresponding selective PNG. Any reconstruction difference between those two inputs measures run variability. This ablation tests a checkpoint-selection outcome on a single validation object.

The secondary 11,114-parameter heads each predict two scalar gains at each spatial node. One interpolates them with the source pixel's sRGB luma. The other uses the same within-view luma distribution in a deterministically shuffled arrangement. Both are frozen for transfer. The protocol, support, tone transform, training order, loss and selection criteria match the one-plane experiment.

## Selection on scan 24

| Export | Update | Four-condition mean RMSE | Mixed | Swapped | Clean | Exposure | Added clean saturated pixels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen selective | 0 | 0.092257 | 0.164696 | 0.154843 | 0.005699 | 0.043789 | 0.000179 |
| Signed tone | 320 | 0.085374 | 0.146899 | 0.145300 | 0.009003 | 0.040292 | 0.000179 |
| Signed, added color channels removed | 0 | 0.092257 | 0.164696 | 0.154843 | 0.005699 | 0.043789 | 0.000179 |
| Two planes, aligned luma | 320 | 0.085366 | 0.147102 | 0.145353 | 0.008870 | 0.040140 | 0.000179 |
| Two planes, shuffled luma | 320 | 0.085401 | 0.146864 | 0.145257 | 0.009190 | 0.040295 | 0.000179 |

The clean guardrails were RMSE ≤0.010 and saturation increase ≤0.005 against the raw clean photos. Full one-plane checkpoints 0, 280, 320 and 360 passed. The ablated model's ten nonzero checkpoints all exceeded the RMSE limit. Its smallest nonzero clean RMSE was 0.011673. The original two heads reproduced identical checkpoint file hashes and per-checkpoint validation CSV on an independent deterministic CPU training replay. A single network initialization and one validation object limit architecture comparisons.

## Mixed-light transfer

Each object contributes one equally weighted row to the mean. Within objects, RMSE and PSNR use pooled non-anchor pixels, and SSIM, VGG LPIPS, gradient error and saturation are means across the eleven non-anchor cameras. Match error uses fixed spatially held-back correspondences in linear RGB. Saturation is the fraction of pixels with at least one channel encoded as 255. Full-frame measures include the DTU background.

| Input method | RMSE ↓ | Pooled PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Gradient MAE ↓ | Saturated pixels | Match MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0.16567 | 15.811 | 0.76137 | 0.17731 | 0.012263 | 0.11338 | 0.07819 |
| Frozen selective | 0.15737 | 16.217 | 0.76862 | 0.17751 | 0.012409 | 0.12037 | 0.07947 |
| Signed tone | 0.14964 | 16.635 | 0.77227 | 0.18176 | 0.012441 | 0.12057 | 0.08147 |
| Signed, added color channels removed | 0.15737 | 16.217 | 0.76862 | 0.17751 | 0.012409 | 0.12037 | 0.07947 |
| Two planes, aligned luma | 0.14962 | 16.636 | 0.77227 | 0.18167 | 0.012448 | 0.12059 | 0.08167 |
| Two planes, shuffled luma | 0.14964 | 16.635 | 0.77223 | 0.18187 | 0.012443 | 0.12057 | 0.08144 |

### Classical image controls

The staged E3 benchmark already exported four classical methods on the identical 12 camera inputs. Their archived per-view PSNRs were checked against saved PNGs and the same hidden canonical targets. The table uses the same equal-object reduction as above. These are matched input-photo measurements.

| Classical preprocessing | RMSE ↓ | Pooled PSNR (dB) ↑ | SSIM ↑ | Gradient MAE ↓ |
|---|---:|---:|---:|---:|
| Raw | 0.16567 | 15.811 | 0.76137 | 0.012263 |
| Reference histogram | 0.17769 | 15.342 | 0.65182 | 0.017985 |
| Exposure only | 0.17096 | 15.465 | 0.74837 | 0.012312 |
| Global diagonal RGB | 0.17135 | 15.447 | 0.74762 | 0.012309 |
| Global plus local RGB | 0.16871 | 15.555 | 0.74672 | 0.012354 |

### RMSE by object

| DTU | Raw | Selective | Signed | Aligned two-plane | Shuffled two-plane |
|---|---:|---:|---:|---:|---:|
| 37 | 0.15770 | 0.14909 | 0.13204 | 0.13205 | 0.13206 |
| 40 | 0.20950 | 0.19288 | 0.18147 | 0.18153 | 0.18146 |
| 55 | 0.14443 | 0.14138 | 0.13884 | 0.13881 | 0.13882 |
| 65 | 0.18290 | 0.17351 | 0.16778 | 0.16776 | 0.16782 |
| 69 | 0.10807 | 0.10753 | 0.10781 | 0.10776 | 0.10781 |
| 97 | 0.19141 | 0.17985 | 0.16987 | 0.16982 | 0.16986 |

Aligned minus shuffled mean RMSE was -0.000016, with lower aligned RMSE in 5/6 objects. Their output RGB channels differed by 0.117 of 255 intensity codes on average. The one-plane mean RMSE was 0.149636. These descriptive contrasts quantify the incremental value of luminance slicing on these six objects.

### Boundary diagnostic

The scoring-only illumination proxy combines high change in source-to-canonical log shading with low canonical log-luminance gradient. The texture proxy reverses those criteria. Per-object thresholds and counts are described in the secondary protocol. Canonical luminance edges can include shadows as well as texture. These masks cannot establish the physical cause of any edge.

| Method | Illumination-proxy RMSE ↓ | Texture-proxy RMSE ↓ |
|---|---:|---:|
| Raw | 0.221629 | 0.129912 |
| Frozen selective | 0.203964 | 0.124127 |
| Signed tone | 0.186190 | 0.124590 |
| Signed, added color channels removed | 0.203964 | 0.124127 |
| Two planes, aligned luma | 0.186161 | 0.124696 |
| Two planes, shuffled luma | 0.186172 | 0.124564 |

The signed correction improved over the frozen selective model in the illumination-change stratum. Texture-proxy error, mean VGG LPIPS, average reserved-pair color disagreement and clean validation drift all increased.

## Reproduction

The primary and secondary protocol files document the selected recipe and hypotheses. The archived source, checkpoint hashes, graph/target fingerprints, per-view scores, boundary pixel counts and export manifests accompany this report. Both inference commands use input archives containing raw images, training-view correspondences, the classical fit, support and camera IDs. Geometry reference data and hidden targets enter separate evaluation scripts.

With scripts on the Python path, use a fresh results directory containing the applicable protocol for fitting. The train commands protect existing checkpoints. Use the current root for export and scoring.

```powershell
python scripts/tone_residual.py train $root
python scripts/tone_guides.py train $root
foreach ($scene in 37,40,55,65,69,97) { python scripts/tone_residual.py export $root --scene $scene }
python scripts/tone_photo.py $root 37 40 55 65 69 97 --with-guides
python scripts/tone_boundaries.py $root 37 40 55 65 69 97
```

The researcher explicitly authorized this exploratory network after the specification's classical geometry criterion failed. The separately paired 3DGS experiment measures free-space opacity, depth error and held-out rendering.
