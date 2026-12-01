# Reproducing the scene extension

The root directory contains the existing pilot under `outputs/research` and source datasets, match caches, third-party code and reconstruction checkpoints under `work`. The reproduction ZIP supplies the extension scripts, full selected weights, a prediction example, input manifests and geometry metrics. Its SHA-256 inventory lists the bundled files. The original DTU archive members, pretrained matcher, CHROMA release, Graphdeco build and private Drive checkpoints can be restored from the recorded origins. [Previous environment and renderer setup](../network_decision/reproduce.md) · [Drive source inventory](drive_sources.json)

In the following PowerShell commands, set `$pilotRoot` to the experiment root and run from the directory containing `scripts`. Use a fresh output root to repeat a run. The geometry runner also resumes partially completed seeds when its manifest and hashes match. The run directories record the original absolute input paths.

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($scan in 63,83) {
    python scripts/stage_scene_split.py $pilotRoot "$pilotRoot/outputs/teammate_extension/inputs_scan$scan.json" --comparison $scan
    python scripts/extend_scenes.py $pilotRoot $scan
}
python scripts/extension_results.py $pilotRoot
python scripts/survey_teammate.py $pilotRoot
python scripts/rescore_teammate.py $pilotRoot --include-local
```

The private Drive files belong under `work/teammate-scout` with their inventory paths. The survey reads notebook-derived tables and saved configurations. Re-scoring loads Gaussian tensors from the eight vanilla checkpoints and matches official DTU calibrations to the object masks. The teammate's notebook cells do not need to be executed. Our primary geometry comparison runs independently of these private files once DTU and the existing backends are available.

For scans 63 and 83 the images come from the official Rectified archive and measured points from the Points archive. Calibration and observation masks come from SampleSet. The inherited pilot manifest uses a generic SampleSet label for the scene. The separate per-file staging manifests contain the actual archives, member paths, CRC validation procedure and local SHA-256 digests. The eleven non-anchor images in each paired-target diagnostic enter only that comparator. All arms use the same canonical-photo-assisted sparse initialization from six training cameras, with a shared neutral color. [Scan 63 provenance](inputs_scan63.json) · [Scan 83 provenance](inputs_scan83.json)

The extended geometry audit re-reads the sparse export, training PNGs, final PLYs and per-camera NPZ arrays. It recalculates scan-depth MAE and availability and checks the 10, 20 and 40 mm free-space means. Across arms it also checks the renderer, settings, fixed reference and initialization hashes. CUDA technical repeats in the earlier pilot showed optimizer variability after a single update despite matched camera sequences and sampled random states. A fixed seed supports pairing and replay. Exact numerical equality across new GPU training runs is not guaranteed. [Earlier technical repeats](../network_decision/audit.json)

## Prototype training and reconstruction

The predictor uses the fixed training views, with capture IDs taken from the existing pilot configuration. The standalone example in the prototype directory is also included in the ZIP.

```powershell
python scripts/stage_scene_split.py $pilotRoot "$pilotRoot/outputs/network_decision/future_scene_split.json" --training 2 4 13 38
python scripts/field_observations.py $pilotRoot --scenes 2 4 13 38 24 --cases mixed swapped clean exposure
python scripts/field_predictor.py train $pilotRoot
python scripts/field_observations.py $pilotRoot --scenes 63 83 --cases mixed clean exposure
python scripts/evaluate_field.py $pilotRoot photometry
foreach ($scan in 63,83) {
    python scripts/evaluate_field.py $pilotRoot geometry $scan
}
python scripts/extension_results.py $pilotRoot --network
python scripts/rescore_teammate.py $pilotRoot --include-local
python scripts/support_regions.py "$pilotRoot/outputs/teammate_extension"
python scripts/plot_extension.py "$pilotRoot/outputs/teammate_extension"
```

The original host used the pilot vendor dependencies on Python's import path for frozen matching. Set `$env:PYTHONPATH = "$pilotRoot/work/vendor;$pilotRoot/work/chroma-vendor"` when those packages are installed in these locations. The CPU training repeat used a separate output root with a junction to the same observation bundles under `work/field-observations`. The standalone example replay and duplicate training verification are recorded in the prototype directory. Reproducing the released predictor's forward pass uses just the three files listed in its README. [Prediction and replay](prototype/README.md)
