# Reproduce the fresh-seed experiment

## Re-score the frozen checkpoints

Use a clean experiment directory. Extract the [prior grid experiment’s reproduction archive](../target_grid/reproduction.zip) there first. It supplies the pilot source, calibration, physical reference data, registered masks and previous result manifests. Put a copy of that same ZIP at `outputs/target_grid/reproduction.zip` inside the directory so the scorer can check the published discovery scores against its release digest. Extract `replication.zip` and then `fresh_runs.zip` into the same directory. Allow the new archive to supply the updated scorer. All three arms' exact twelve-view COLMAP inputs are included in `replication.zip`.

Use the previous pilot's Python 3.12 environment with NumPy, SciPy, PyTorch, pandas, OpenCV, Pillow and matplotlib. The geometry scorer reads saved checkpoints and maps on CPU. In PowerShell run these commands from the extracted experiment directory.

```powershell
$experimentRoot = (Get-Location).Path
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python scripts/grid_replication_score.py $experimentRoot
python scripts/grid_replication_report.py $experimentRoot
```

The geometry score is computed from the three independent held-out depth references for each scene. Opacity is measured at 20 mm before the reference depth. All arms share registered foreground masks, measured full-scan support, and the documented camera reduction. The pooled table describes seeds 0–5. The triplet 3–5 supplies the new decision. `heldout_rgb.csv` contains the fresh VGG LPIPS, PSNR and SSIM measurements used by the report.

## Reconstruct the scenes again

In another clean directory, extract the same prior reproduction archive and `replication.zip` in that order. Supply the original ZIP at `outputs/target_grid/reproduction.zip` as above. Leave `fresh_runs.zip` outside this directory so the trajectory runner starts from the frozen inputs. Install the pinned Graphdeco checkout and CUDA extensions under `work/gaussian-splatting` using `outputs/research/README.md`. On the tested Windows host the CUDA-enabled interpreter was the Anaconda Python 3.12 installation. With the thread settings above, run the following commands.

```powershell
$experimentRoot = (Get-Location).Path
python scripts/grid_replication.py $experimentRoot 63
python scripts/grid_replication.py $experimentRoot 83
python scripts/grid_replication_score.py $experimentRoot
python scripts/grid_replication_rgb.py $experimentRoot
python scripts/grid_replication_report.py $experimentRoot
```

The launch command verifies the saved inputs, renderer source and fixed references, then runs the raw, 5×5 and 10×10 arms for seeds 3, 4 and 5. It can resume a trajectory directory at the same path when the manifest agrees. The RGB command uses the original VGG LPIPS weights and CUDA. Exact image exports are reproducible. Fresh GPU optimization can introduce numerical variability, so use the archived run states for exact numerical comparisons.
