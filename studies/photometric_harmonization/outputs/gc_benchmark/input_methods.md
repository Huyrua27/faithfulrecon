# Training images and mask coverage for the GC-ILA comparison

Both GC-ILA variants receive the same 12 unmodified mixed-light captures per scene. At each sampled training camera, GC-ILA fits a per-channel log-affine transform from the current render to its capture. The optimizer sees the transformed render in its masked L1 and SSIM losses. The capped candidate corrects photographs before training and uses vanilla 3DGS. All three methods share the same camera geometry and initial point cloud and render the three held-out views directly. The design compares whole reconstruction methods. GC-ILA supplies no corrected input photograph to score.

| DTU scan | Foreground transform support | Literal transform support | Eligible cameras per mode | Saturated object pixels excluded from loss | Excluded % of frame |
|---|---:|---:|---:|---:|---:|
| 105 | 40.452% | 100.0000% | 12/12 | 0 | 0 |
| 106 | 40.795% | 100.0000% | 12/12 | 0 | 0 |
| 110 | 37.041% | 99.9999% | 12/12 | 1,486 | 0.1612% |
| 114 | 46.802% | 99.9975% | 12/12 | 490 | 0.0532% |
| 118 | 36.666% | 100.0000% | 12/12 | 0 | 0 |
| 122 | 28.681% | 100.0000% | 12/12 | 0 | 0 |

Each denominator contains 921,600 training pixels per scene across 12 centered 320×240 cameras. The foreground variant transforms 2,123,705 of 5,529,600 pixels (38.4061%). The literal proxy includes all but 24 pixels because the captures retain the room and support table. Both arms exclude 1,976 saturated object pixels (0.0357% of all training pixels). The narrowest per-camera, per-channel fits still have 8,654 eligible samples in the foreground variant and 33,642 in the literal variant. [Counts and calibration statistics](input_coverage.csv)

### Method and controls

The teammate's v3 A_std_app arm used GC log alignment and saturation masking on white-composited views. Its nonwhite proxy accepts any pixel with at least one channel below 0.99. The local foreground variant intersects that proxy with the training silhouette, and the literal variant uses the original proxy throughout each uncomposited photo. Log-channel fits require intensity strictly within (0.02, 0.98) and more than 64 valid samples in each channel. Both variants mask the center of an SSIM window or L1 term if any captured channel reaches 0.98 within the silhouette. The gauge projection, EMA and fit settings are fixed by the earlier implementation. Its checked parity with the notebook included forward values, coefficients and gradients. Original v3 notebook (team archive) · [Historical implementation checks](../gc_ila/implementation_checks.json) · [Benchmark protocol](protocol.md)

The input builder verified each physical capture at its assigned light, resized it with the original DTU loader, checked the uncentered export, centered the pixels using the original calibration, and compared every resulting RGB value with the actual GC trainer input. Light 3 is exposed to the input builder only for the shared physical anchor at camera 18. Other captures use lights 0 or 6. The builder checked the centered anchor and three sparse geometry files against the capped trainer inputs. The evaluation cameras 12, 19 and 28 are absent from the training images and registered mask archive. The existing neutral-color initializer uses geometry derived from the six designated canonical training views, shared with the capped method.

The 72 source silhouettes came from the immutable IDR-format mirror revision used for the six survey objects. Every downloaded PNG passed the SHA-256 and size recorded for its Git LFS object at that revision. The earlier two-object GC-ILA experiment sourced its masks from the teammate's archive. Each new ray used the centered 320×240 camera and the source camera's world projection. Registration selected the nearest native 1600×1200 mask pixel, with a foreground threshold above 127 and background outside the source raster. Across all training cameras, maximum camera-center difference was 0.000029 mm and maximum two-depth projection drift was 0.000047 native pixels. Reapplying the same routine with the earlier scan 63 and 83 source cameras and silhouettes recreated all 1,843,200 historical mask pixels exactly. A CPU replay called the archived GC-ILA class on both modes for every camera and verified eligibility, per-channel sample counts, transform support, saturation weights and loss denominator. [Pinned source masks and camera revision](https://huggingface.co/datasets/turandai/gaussian-surfels-dtu/tree/70ec15cd824556d17493e1c18e7e6c8b79f3ad94) · [Audit results](input_checks.json)

### Replaying the inputs

The input evidence archive contains the physical mixed-light captures, 12 calibrations, original E3 raw exports, all 144 centered raw/capped photographs, shared camera poses and point clouds, native training masks and LFS digests, mask projections, registered arrays, code and audit tables. The file inventory records SHA-256 for each member. The GC mask and image audit can run using these files directly, without fetching data or running a GPU kernel. It requires Python with NumPy, Pillow, SciPy, requests, PyTorch, and the fused-ssim module imported by the original alignment implementation. The audit calls the CPU target preparation path.

From the extracted evidence root, run the following to regenerate the support tables and check parity with the archived masks. Set the MKL threading layer before importing Torch in the Windows reference environment.

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python scripts/gc_benchmark_input_audit.py .
```

To rebuild the training masks and verify source photograph alignment, run this in a working copy of the extract. The staging manifest records the chosen absolute trainer directory so its path changes after relocation. The registered arrays, source mask identities and trainer PNGs remain byte-verifiable against the extracted inventory.

```powershell
python scripts/gc_benchmark_inputs.py . 105 106 110 114 118 122
```
