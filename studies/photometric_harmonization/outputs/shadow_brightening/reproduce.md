# Reproducing the shadow-brightening comparison

The experiment builds on the pinned Graphdeco reconstruction backend, frozen RoMa matcher and selective correction model in the MVRL study. Use the same CUDA-compatible Python environment as the original study. The following PowerShell commands assume the working directory contains `scripts`.

```powershell
$r = 'C:/Users/phatl/Documents/Codex/2026-11-25/read-3dgs-photometric-harmonization-research-plan'
$py = 'C:/Users/phatl/anaconda3/python.exe'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$scenes = @(105,106,110,114,118,122)
$stage = "$r/outputs/fresh_scene_staging"
```

Data source URLs, calibration checks, sample hashes and the split selection rule are recorded in the staging directory. In an initialized copy of the study, prepare the six objects as follows.

```powershell
foreach ($s in $scenes) {
    & $py scripts/stage_scene_split.py $r "$stage/stage_$s.json" --comparison $s
    & $py scripts/stage_survey_masks.py $r $s
    & $py scripts/prepare_survey_scene.py $r $s --report $stage
    & $py scripts/audit_survey_scene.py $r $s --report $stage
}
& $py scripts/survey_reference_calibration.py $r --scenes @scenes --report $stage
```

The analysis below uses the archived selected weights. The fourth training input arm is raw. Each reconstruction has its own seed marker, upstream training command, model checkpoint and output maps. Rerunning the queue with existing outputs resumes missing work. Use a fresh work tree to generate independent reconstructions. Run the preprocessing replay on CPU with two Torch threads and deterministic algorithms to preserve 8-bit rounding at quantization boundaries.

```powershell
& $py scripts/shadow_model.py export $r --scenes @scenes
& $py scripts/shadow_surface.py $r freeze
& $py scripts/shadow_photo.py $r --scenes @scenes
& $py scripts/shadow_lpips.py $r
& $py scripts/shadow_photo.py $r --summarize
& $py scripts/shadow_geometry.py $r --workers 2
& $py scripts/shadow_score.py $r
& $py scripts/shadow_surface.py $r score
& $py scripts/shadow_lift.py $r
& $py scripts/shadow_figures.py $r
& $py scripts/shadow_summary.py $r
& $py scripts/shadow_package.py $r
```

To independently refit without overwriting selected weights, pass a new output directory to the model's fit routine. It needs only a copy of its locked protocol plus access to the main study's historical training and validation inputs, the frozen base and published current curve. Choose a fresh replay location.

```powershell
$replay = Join-Path "$r/work" ("shadow-refit-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $replay | Out-Null
Copy-Item -LiteralPath "$r/outputs/shadow_brightening/model/protocol.md" -Destination $replay
& $py -c "from pathlib import Path; import sys,torch; sys.path.insert(0,'scripts'); from shadow_model import fit; torch.set_num_threads(2); torch.use_deterministic_algorithms(True); fit(Path(sys.argv[1]),Path(sys.argv[2]))" $r $replay
Get-FileHash "$replay/*.pt","$replay/validation.csv" -Algorithm SHA256
```

The evidence archive includes frozen input and evaluation references, the fitted small networks, predicted photographs, numerical results, code and per-trajectory metadata. The original full 3DGS checkpoints and per-ray outputs reside under `work/shadow-runs/scanID/arm/seed_N/arm`. Each model manifest binds them to its training images, calibration, renderer, hardware and evaluator versions. The geometry verdict holds the checksums for the tables emitted by its scorer.
