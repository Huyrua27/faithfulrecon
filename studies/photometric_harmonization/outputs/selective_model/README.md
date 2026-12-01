# Selective global and local photometric correction

[Experiment results](report.md) · [Training protocol](protocol.md) · [Correction examples](examples.png)

Download the [model and runnable example](model.zip) for inference. The separate [prepared training data](prepared_data.zip) and [geometry evidence](geometry_evidence.zip) support experiment replay. Archive checksums are in [the release manifest](release.json).

## Run the network

Extract `model.zip` into an empty directory and run these commands there. Prepared-input inference needs Python 3.11 or later with PyTorch, NumPy and Pillow. We tested Python 3.12.7 and PyTorch 2.8.0. The included twelve-view example runs on CPU.

```powershell
python selective_model.py predict example_inputs.npz selective.pt corrected
python verify_selective.py example_inputs.npz selective.pt checked --reference example_output
```

The output contains one corrected RGB PNG per camera. `gates.npz` contains camera IDs, the per-camera global multiplier, 5×5 local multipliers, distinct-neighbor counts, signed-residual variance, pre-clamp overflow and exported saturation masks. `prediction.json` records the input and checkpoint hashes. The bundled sample contains observed views and fitted proposals. Prediction requires no canonical target, scene optimization or geometry reference.

## Run from new calibrated photographs

Use the pilot environment described in `research/README.md` with the pinned RoMa v2 implementation and weights. Fresh matching uses CUDA. Supply undistorted 320×240, 8-bit RGB photographs and a calibration manifest following `example_photos/cameras.json`. Each view has a unique integer ID, an image path relative to the manifest, a 3×3 pixel-center intrinsic matrix at the supplied resolution, a 3×3 world-to-camera rotation and a 3-vector translation in metres. The anchor identifies a real training image in the desired lighting. The model was trained and evaluated on twelve-view sets.

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python selective_prepare_views.py example_photos/cameras.json prepared.npz --research research --cache match_cache
python selective_model.py predict prepared.npz selective.pt corrected_from_photos
```

This computes the camera-proximity graph, verified forward/backward matches, classical proposals and per-neighbor features. The first run populates the match cache. If the pairs already exist, `--cache-metadata matcher.json` can use their recorded matcher identity for CPU-only preparation. The example was verified with all 33 pairs recomputed into an empty cache and also with cached pairs. Both paths reproduced the nine input arrays and all twelve research PNGs exactly on this host. [Replay checks](verification.json)

## Network and controls

The model pools the confidence-weighted mean and variance of shared neighbor embeddings on a 15×20 observation grid. Target RGB, luminance gradients, direct anchor evidence, observed support and the classical local proposal enter a two-layer spatial CNN. Two heads output one global multiplier and 25 local multipliers per camera. Each multiplier is shared across RGB and lies between zero and one. The renderer scales the frozen log-gain proposals, bilinearly interpolates the local field to 320×240, suppresses unsupported local corrections and applies the result to each pixel in linear RGB. The anchor and disconnected images retain their original bytes.

`selective.pt` contains 15,418 parameters. `no_neighbors.pt` uses the same architecture and training recipe with neighbor color residuals zeroed. It retains match coverage, the anchor-validity channel and classical proposals estimated from correspondences. `constant.pt` learns two scalars shared across all scenes, views and locations. The trained parameters are shared across scenes in all three arms.

## Reproduce the fitting and evaluation

Extract `prepared_data.zip` to a separate experiment root. It contains 26 cases with input and target archives stored separately, match manifests, the frozen protocol and the previous additive-model checkpoint. Use an empty root for a fresh run. In this example the current directory contains the extracted model bundle.

```powershell
$pilotRoot = (Resolve-Path .\experiment).Path
python selective_capacity.py $pilotRoot
python selective_model.py train $pilotRoot
python selective_model.py transfer $pilotRoot
python selective_photo_baselines.py $pilotRoot
```

The capacity diagnostic uses CUDA. To train a separate copy where model outputs already exist, use `train $pilotRoot --output PATH`. The transfer and geometry scripts look for the selected weights in `outputs/selective_model` below the experiment root. The exact training-time sources are preserved in `training_source`. The release adds input validation, a fresh-run output option and a reusable calibrated-photo entry point. [Original source hashes and selected steps](training.json) · [Independent fit replay](training_replay.json)

To reproduce the geometry, also extract `geometry_evidence.zip` at the same experiment root and install the pinned Graphdeco backend in its `work/gaussian-splatting` directory following the pilot setup. The evidence archive includes the fixed references, registered masks, needed DTU frames and camera calibration, original exported inputs and reconstructions. `original_runs` contains the evaluated artifacts. The runner writes new trajectories under `work`. For a geometry replay with the released weights, copy the three released `.pt` files to the experiment's `outputs/selective_model` directory and run `transfer` there first. A fresh GPU fit can produce slightly different weights from those used for the published geometry.

```powershell
python selective_geometry.py $pilotRoot 63
python selective_geometry.py $pilotRoot 83
python selective_results.py $pilotRoot
python selective_rgb.py $pilotRoot paired
python selective_rgb.py $pilotRoot heldout
```

The held-out metrics use physical cameras 12, 19 and 28, frozen before preprocessing. Each geometry comparison uses the same calibration, neutral-colored sparse initialization derived from canonical training photographs, image dimensions, camera sampling policy, densification schedule and 6,000 updates. Results apply to this fixed-pose controlled setting. The two transfer objects contributed earlier development results. Scan 15 stays reserved. The experiment used DTU MVS images and structured-light geometry from Jensen et al. (2014). Public dataset use is subject to the original dataset terms.

