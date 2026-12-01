# Fresh object split

On 29 November 2026 the cohort was locked before opening any of its photos or measuring its results. Among the 15 objects in the pinned Gaussian Surfels IDR mirror, the only unused IDs were **105, 106, 110, 114, 118, 122**. They are processed in this numerical order. Prior DTU experiment IDs 1, 2, 4, 6, 13, 15, 24, 37, 38, 40, 55, 63, 65, 69, 83 and 97 are excluded. Scan 15 remains reserved. Physical training cameras, mixed-light assignments, clean initialization, reference lighting, RoMa settings, 320×240 raster and evaluation cameras 12, 19 and 28 follow the previous six-object protocol.

The full list of 15 folders was obtained from the [pinned mirror](https://huggingface.co/datasets/turandai/gaussian-surfels-dtu/tree/70ec15cd824556d17493e1c18e7e6c8b79f3ad94). The per-scene acquisition manifests record official DTU ZIP members and SHA-256 digests. Object masks come from the same pinned camera-and-silhouette source used in the earlier survey.

## Appearance before scoring

The contact sheet shows the canonical photograph from physical camera 18 for each object. Scan 105 is a plush toy with a fibrous outline and small shiny eyes. The gray bird sculpture on 106 looks predominantly diffuse. Scan 110 has strong metallic-looking highlights, and the pale statuette on 114 is visibly glossy. The dark sculpture on 118 and the owl figure on 122 look predominantly matte. These are qualitative observations from one photograph. The test retains all six objects. The whole-object silhouette can include shiny areas and soft edges, so performance on this cohort includes material and boundary conditions outside the proposal’s ideal diffuse, opaque regime.

## Reproduction

The fresh scene IDs are unique, so the shared data and input stores use new scan directories. Fresh acquisition logs, hashes, configurations and audits live in `outputs/fresh_scene_staging`. In the verified research environment, use the following commands from the MVRL scripts workspace. Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_THREADING_LAYER=SEQUENTIAL` on this installation.

```powershell
$out = Join-Path $r 'outputs/fresh_scene_staging'
python scripts/stage_scene_split.py $r "$out/stage_$scene.json" --comparison $scene
python scripts/stage_survey_masks.py $r $scene
python scripts/prepare_survey_scene.py $r $scene --report $out
python scripts/audit_survey_scene.py $r $scene --report $out
python scripts/survey_reference_calibration.py $r --scenes 105 106 110 114 118 122 --report $out
```

Use `$r` for the experiment root and `$scene` for one of the six locked IDs. Run the first four Python commands for each ID, then run the final cross-scene check. Training-view feature arrays reside at `work/selective-inputs/scanID/mixed/inputs.npz`. The separate `work/field-observations/scanID/mixed/targets.npz` contains paired canonical RGB for evaluation. Frozen scan depths and held-out match evidence reside in `work/extension-input-ID/scanID/references`. Raw and canonical COLMAP inputs reside in `work/extension-base/scanID`.

## Final staging audit

| Scan | Verified original photographs | Structured-light points | Training initialization points | Training edges | Anchor-connected views | Held-out triplets | Measured foreground rays | Max projection error (px) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 105 | 39 | 4,577,222 | 340 | 33 | 12/12 | 363 | 76,580 | 0.000117 |
| 106 | 39 | 3,562,723 | 397 | 33 | 9/12 | 0 | 83,077 | 0.000112 |
| 110 | 39 | 2,257,477 | 204 | 33 | 12/12 | 24 | 59,313 | 0.000112 |
| 114 | 39 | 3,090,610 | 822 | 33 | 12/12 | 1010 | 96,936 | 0.000115 |
| 118 | 39 | 3,086,735 | 405 | 33 | 9/12 | 49 | 72,793 | 0.000112 |
| 122 | 39 | 2,731,197 | 509 | 33 | 9/12 | 171 | 62,049 | 0.000113 |

The maximum projection error compares the original DTU calibration with the silhouette projection at every measured object ray in original 1600×1200 coordinates. Each scene uses 33 edges among training cameras only. The anchor was unchanged. Raw and canonical reconstruction exports shared camera and initialization hashes. Each observation archive reproduced the raw training photographs byte-for-byte. Paired target pixels and held-out cameras are separate from the correction features.

Scan 106 yielded zero accepted three-camera tracks. The independent structured-light depths still cover 83,077 object rays across its three evaluation cameras. The secondary pseudo-depth results for that scene are unavailable.
