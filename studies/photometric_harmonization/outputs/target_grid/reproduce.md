# Reproduce the target-assisted grid experiment

The grid size is the number of adjustable **spatial control points per image axis**. Every input and output image is 320×240. Each local multiplier scales all three channels of a frozen classical log-gain proposal. The 5×5, 7×7 and 10×10 runs therefore use 25, 49 and 100 local scalars per connected non-anchor camera plus one global scalar. Each scene has a separately fitted set of multipliers for its observed cameras. Inference on a new scene would require the canonical photos for this diagnostic.

## Inspect existing measurements

Extract `reproduction.zip` and `runs.zip` into the same new directory. The first archive contains the two mixed-light observation sets, corresponding canonical targets, protocols, source, input cameras, fixed held-out reference evidence, registered masks and earlier comparator tables. The second contains fitted multipliers, corrected and centered RGB exports, trajectory manifests, each 6,000-step Gaussian checkpoint, per-camera geometry maps and final renderings. Camera IDs and measured depths are in the original calibrated frame. Some archived command logs retain absolute paths on the training workstation.

Use Python 3.12 with NumPy, SciPy, pandas, PyTorch, Pillow, OpenCV and matplotlib. For exact environment details and the Graphdeco revision see `outputs/research/README.md` and the per-scene trajectory manifests. Run from the directory containing the extracted `scripts`, `outputs` and `work` folders. The scoring command can verify the archived geometry on CPU.

```powershell
$experimentRoot = (Get-Location).Path
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python scripts/target_grid_score.py $experimentRoot
python scripts/target_grid_figures.py $experimentRoot geometry
python scripts/target_grid_replay.py $experimentRoot
```

## Refit and reconstruct

Extract only `reproduction.zip` into another clean directory. Install the pinned Graphdeco trainer and CUDA extensions into `work/gaussian-splatting` as described in the pilot README. The experiment consumes previously verified frozen correspondence observations. Regenerating dense matches is unnecessary for this comparison. In the new directory run the following after setting the same environment variables.

```powershell
$experimentRoot = (Get-Location).Path
python scripts/target_grid.py $experimentRoot 63
python scripts/target_grid.py $experimentRoot 83
python scripts/target_grid_score.py $experimentRoot
python scripts/target_grid_diagnostic.py $experimentRoot
python scripts/target_grid_rgb.py $experimentRoot
python scripts/target_grid_figures.py $experimentRoot multipliers
python scripts/target_grid_figures.py $experimentRoot geometry
```

Use `--fit-only` on either scene to generate just the canonical-target-fitted PNGs and multiplier arrays. RGB perceptual scoring additionally uses the original pilot's LPIPS VGG weights. The previous geometry release supplied the baseline seed metrics, checked against its archive digest. The raw physical scans are represented here by their fixed reference depth maps. The fitted source images and held-out measurements are disjoint in camera ID. Canonical photographs used to fit the multipliers are available only in this diagnostic.

The original Graphdeco runner resumes completed steps on the original path with matching manifests. Fresh GPU reconstructions can exhibit numerical variability. For a comparison to the published values, use the archived checkpoints and per-camera geometry maps.
