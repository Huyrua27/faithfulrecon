# Six-scene DTU input and reference provenance

The expanded survey uses scans **37, 40, 55, 65, 69 and 97**. These are new comparison objects. The model-development, model-validation and earlier comparison objects are disjoint from this set. Scan 15 remains reserved. Each scene uses the same acquisition and camera subset as the earlier scans 63 and 83.

## Data and scene scope

The official DTU rectified photographs, calibrated cameras, structured-light point clouds and visibility volumes come from the [DTU Robot Image Data collection](https://roboimagedata.compute.dtu.dk/). The per-scene `stage_ID.json` records the three direct archive URLs and SHA-256 for each extracted ZIP member. Each scene includes 39 original RGB photographs at 1600×1200, the structured-light scan, an observation mask and 15 camera calibrations. Training uses physical cameras 7, 8, 10, 13, 15, 18, 22, 23, 26, 27, 32, 34. The correction and reconstruction inputs use light 0 or 6 at eleven cameras with camera 18 fixed to light 3. Canonical targets and the three held-out photographs at physical cameras 12, 19 and 28 use light 3. The reconstruction pipeline operates at 320×240, with the frozen centering transform and shared cameras and initialization from six canonical-light training views. The canonical initialization is an oracle-assisted control.

A visual review of camera 18 under light 3, made before inspecting reconstruction outcomes, found mixed material types. Scan 40 contains concrete blocks and 55 a stone animal figure. Scan 65 contains a pale skull with a highlight and small metal parts. Scan 37 contains metal tools, 69 glossy figures and 97 metal and shiny packages. The registered support masks cover entire objects. All six were retained. The results therefore include out-of-scope reflective material as an exploratory stress condition. Material labels are visual observations from a single photograph, not pixel-level reflectance annotations.

## Independent geometry and mask registration

Object silhouettes and their original projection matrices come from the [Gaussian Surfels DTU mirror, revision 70ec15c](https://huggingface.co/datasets/turandai/gaussian-surfels-dtu/tree/70ec15cd824556d17493e1c18e7e6c8b79f3ad94). Per-scene manifests in `work/object-masks/scanID/provenance.json` record the revision and four downloaded files. On the previous comparison scenes 63 and 83, the three held-out foreground PNGs per scene were byte-identical to their teammate copies, and the corresponding original world-to-image matrices were numerically identical. The two distributions use different scene-normalization matrices. Physical foreground support is built by projecting the original DTU scan samples in millimetres through the matching source world-to-image matrices. The normalization round-trip uses the source's own scale and translation. See `mask_source_crosscheck.json` for the overlap check and `audit_ID.json` for each physical registration.

Scan depths use the official structured-light point cloud and observation volume. The physical object-support mask intersects finite scan depths with the silhouette at the same projected physical position. Frozen RoMa and triangulated held-out tracks provide additional diagnostics. They are stored separately from the reference scan. The three held-out views and the mask files are only used for evaluation. Each input audit checks the correction graph against the twelve physical training IDs, checks exact equality of the learned method’s raw images with the physical-light raw images, checks common camera/point-cloud and anchor hashes across the raw and canonical inputs, and verifies registration and the SHA-256 of the selective-feature archive.

## Reproduction

Use the previously verified project environment and the existing research and vendor trees. Set `MKL_THREADING_LAYER=SEQUENTIAL`, `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` on this Windows installation. From the MVRL workspace, with `$r` pointing at the experiment root and `$scene` set to one of the six IDs, run the following commands in order.

```powershell
python scripts/stage_scene_split.py $r "$r/outputs/scene_expansion/stage_$scene.json" --comparison $scene
python scripts/stage_survey_masks.py $r $scene
python scripts/prepare_survey_scene.py $r $scene
python scripts/audit_survey_scene.py $r $scene
```

The preparation job writes raw and canonical COLMAP inputs to `work/extension-base/scanID`, fixed scan and match references to `work/extension-input-ID/scanID/references` and training-view feature arrays to `work/selective-inputs/scanID/mixed`. Paired target photographs are in the separate field-observation target archive. Preparing these artifacts does not train a 3DGS model.

Scans 37 and 40 ran the field-observation extraction with the frozen RoMa model loaded a second time. Starting at scan 55, the extractor requested the existing cache entries with the same matcher metadata and image hashes and treated any miss as an error. The audit compares the ordered cache keys in the raw experiment with those in the learned method's feature extraction for every scene. The source directory includes the scan-37 field extractor byte-for-byte and the final implementation. This change reduces GPU memory use during feature extraction.

The independent calibration summary and the per-view JSON can be reproduced on CPU using `python scripts/survey_reference_calibration.py $r` after the six audits are complete.

## Staging audit

| Scan | Source RGBs | Structured-light points | Shared initialization points | Training-view graph edges | Anchor-connected views | Object scan rays across held-out views | Max projection difference (px) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 37 | 39 | 5,166,240 | 209 | 33 | 12/12 | 79,859 | 0.000122 |
| 40 | 39 | 4,371,809 | 346 | 33 | 9/12 | 121,009 | 0.000114 |
| 55 | 39 | 3,259,599 | 374 | 33 | 9/12 | 83,282 | 0.000114 |
| 65 | 39 | 3,412,248 | 265 | 33 | 9/12 | 68,030 | 0.000116 |
| 69 | 39 | 3,145,050 | 512 | 33 | 12/12 | 83,090 | 0.000113 |
| 97 | 39 | 4,670,475 | 527 | 33 | 12/12 | 66,732 | 0.000111 |

Camera projection difference compares the original DTU calibration with the separate silhouette projection at the physical position of every supported object scan ray. Values use the original 1600×1200 sensor coordinates. The three-camera ray counts reflect repeated observations of the same object.
