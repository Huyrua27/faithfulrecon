# Reproducing the expanded DTU experiment

Use the existing project environment and pinned Graphdeco checkout referenced by each trajectory manifest. The workstation used Python 3.12, PyTorch 2.8.0+cu129 and the RTX 4060 Laptop GPU. The original study root holds the frozen matcher, base predictor, 3DGS sources, trained CUDA extensions, DTU data and development inputs. In PowerShell, from the MVRL workspace containing the scripts, set:

```powershell
$r = 'C:/Users/phatl/Documents/Codex/2026-11-25/read-3dgs-photometric-harmonization-research-plan'
$py = 'C:/Users/phatl/anaconda3/python.exe'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$scenes = @(37,40,55,65,69,97)
```

Stage the new data using the per-scene commands and source manifests in [data provenance](../scene_expansion/DATA.md). The input and mask audit should pass before interpreting geometry. The network protocols specify the development split, seed, optimizer and selection rule. The refit commands below create separate replay directories initialized from the original protocol alone. Once complete they verify the fitted weights and validation table against the published files. Re-running on an existing complete replay verifies its outputs. Use a new destination to train another independent replay. For inference with the released weights, start at the export loop.

```powershell
& $py scripts/expanded_refit.py $r tone_residual "$r/work/tone-replay"
& $py scripts/expanded_refit.py $r tone_guides "$r/work/tone-guide-replay"
foreach ($s in $scenes) {
    & $py scripts/tone_residual.py export $r --scene $s
}
& $py scripts/tone_guides.py export $r --scenes $scenes
& $py scripts/expanded_geometry.py $r --workers 2
& $py scripts/expanded_geometry.py $r --canonical --workers 1
& $py scripts/expanded_score.py $r
& $py scripts/expanded_repeatability.py $r
& $py scripts/expanded_canonical.py $r
& $py scripts/expanded_context.py $r
& $py scripts/tone_photo.py $r @scenes
& $py scripts/tone_photo.py $r @scenes --guided
& $py scripts/tone_boundaries.py $r @scenes
& $py scripts/tone_report.py $r
& $py scripts/survey_reference_calibration.py $r
& $py scripts/expanded_common_depth.py $r
& $py scripts/expanded_scalar_capacity.py $r
& $py scripts/expanded_rgb.py $r
& $py scripts/expanded_figures.py $r
& $py scripts/expanded_summary.py $r
& $py scripts/expanded_package.py $r
```

The primary queue and the canonical diagnostic can run concurrently. Each completed reconstruction includes its upstream command, random seed, optimizer settings, training time and checkpoint digest in the trajectory directory under `work/expanded-runs/scanID/arm/seed_N/arm`. Every frozen evaluation saves measured depths, reconstructed depths, opacity maps and camera metrics. Scoring reads those arrays again and verifies the initial point cloud, cameras, anchor photo, reference depths and checkpoints by digest. Training stochasticity can yield different reconstructions from identical image exports even with the same seed and pinned configuration.
