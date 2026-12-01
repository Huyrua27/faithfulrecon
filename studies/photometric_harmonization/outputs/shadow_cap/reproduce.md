# Replaying the fixed-weight gain-cap study

The release preserves the two input sets, their fitted preprocessing checkpoint, the physical scan references and all 114 3DGS checkpoints and evaluation maps used across the primary and secondary comparisons. This round added 78 reconstructions. The historical comparison reuses 18 original-seed full-range runs and 18 original-seed published-curve runs. The primary analysis uses 54 new and 18 historical reconstructions. The secondary comparison adds 18 new published-curve controls, 6 new identical-input repeats and the 18 historical published-curve controls. The trajectory inventory gives each physical model one entry with its origin, arm, seed, consumed image directory, checkpoint, render and per-ray map hashes.

## Verify and inspect the release

The accompanying `release.json` specifies the ZIP SHA-256 and size. The in-archive `ARCHIVE_MANIFEST.json` records the byte length and SHA-256 of every payload file. The prior evidence archive and its published release fingerprint are included intact. The following commands use PowerShell. Set the paths for the current host, then compare the outer fingerprint before extraction.

The original research plan is preserved in `outputs/shadow_cap/3dgs_photometric_harmonization_research_plan.md`, SHA-256 `7ee9a80576f504fa3d6773fca7d8f23e237fafc24d8ed2f90d015437faa0e294`. The present round's execution and acceptance criteria are documented in its separate `protocol.md`.

```powershell
$py = 'C:/Users/phatl/anaconda3/python.exe'
$zip = 'C:/path/to/shadow_cap_evidence.zip'
$release = Get-Content -Raw -LiteralPath (Join-Path (Split-Path -Parent $zip) 'release.json') | ConvertFrom-Json
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLower() -ne $release.'shadow_cap_evidence.zip'.sha256) { throw 'Unexpected archive fingerprint' }
$r = Join-Path (Split-Path -Parent $zip) ('cap-replay-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $r | Out-Null
& $py -m zipfile -e $zip $r
Set-Location -LiteralPath $r
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
```

Each archive path is relative to that extracted root. The experiment's original Windows paths stay verbatim in the signed trajectory manifests. Replay resolves their project-relative suffixes under the supplied root. The standard-library ZIP member verifier additionally checks the internal SHA-256 inventory.

```powershell
& $py -c "import pathlib,sys; sys.path.insert(0,'scripts'); from cap_package import verify; print(verify(pathlib.Path(sys.argv[1])))" $zip
```

## Recompute the image and geometry results on CPU

The original analysis used Python 3.12.7, PyTorch 2.8.0+cu129 in CPU mode, NumPy 1.26.4, pandas 2.2.2 and Pillow 12.2.0. The installed distribution versions are recorded in `outputs/shadow_cap/replay_environment.json` alongside the original `outputs/research/requirements.txt`. On the host the imported OpenCV binary reports 4.10.0 while the `opencv-python` distribution metadata reports 4.11.0.86. The trained weights, verified RoMa-derived input features, photographs, camera calibration, source-to-object registrations and physical scan data for the six studied objects are included. Replaying the completed experiment uses the stored feature bundles and geometry maps. Keep Python assertions enabled.

```powershell
& $py scripts/cap_package.py $r replay
```

The replay regenerates both full and capped input images from the fixed weights, re-scores the hidden same-pose photos, refreezes the changed-surface masks from measured scans and trainer-centered inputs, re-audits the checkpoints and maps, applies the original/fresh seed comparison, and recalculates the changed-surface and identical-input controls. The replay checks the resulting CSVs and surface masks against their extracted originals. All previously released full-range image bytes can also be compared directly to the archived input folder.

For individual stages, run the commands below from a fresh extracted copy. Refreezing the treated-surface masks recomputes physical scan projections for all six objects on CPU. It takes longer than scoring the already frozen masks. The original broad dark-surface masks are preserved in the earlier study release. They use a separate definition from the changed-pixel treatment masks.

```powershell
& $py scripts/shadow_cap_inputs.py $r
& $py scripts/shadow_cap_photo.py $r
& $py scripts/cap_surface.py $r freeze
& $py scripts/cap_score.py $r
& $py scripts/cap_independent_check.py $r --crosscheck
& $py scripts/cap_surface.py $r score
& $py scripts/cap_replication.py $r
& $py scripts/cap_figures.py $r
```

## Find the inputs and outputs

| Location under the root | Contents |
|---|---|
| `outputs/shadow_cap` | Locked protocols, method and geometry results, figure, audit records, input and surface coverage, trajectory inventory and the final report |
| `work/shadow-cap-exports/scanID/{full,capped}/predicted` | Twelve uncentered PNGs per arm; each scan's manifest records the two image sets, exact checkpoint and observed input identities |
| `work/shadow-runs/scanID/{direct_two,current}/input` | Actual centered images consumed by the full-range and published-curve trainers. Identical-input repeat jobs use the full-range source |
| `work/shadow-cap-runs/scanID/capped/{original,fresh}/input` | Centered capped training photographs and the matched fixed COLMAP sparse model |
| `work/shadow-cap-runs/scanID/ARM/GROUP/seed_N/ARM` | Newly trained model, recorded command, 6,000-step checkpoint and three held-out renders and per-ray maps |
| `work/shadow-runs/scanID/{direct_two,current}/seed_N` | Historical 6,000-step models and their maps, bound to the earlier release through its checksums |
| `work/extension-input-ID/scanID/references` and `work/object-masks/scanID` | Registered, held-out canonical frame, geometry and foreground evidence |
| `work/data` and `outputs/fresh_scene_staging` | Required original DTU photos, calibration, clouds and observation volumes, together with staging, integrity and source records |
| `outputs/shadow_brightening/model/direct_two.pt` | Frozen 11,089-parameter head selected at update 400. Its SHA-256 starts with `06deea58`. The frozen selective base is in `outputs/selective_model/selective.pt` |

## Regenerate a 3DGS trajectory

The CPU replay uses the archived completed models. A new reconstruction requires a CUDA-capable environment, the pinned Graphdeco backend at `work/gaussian-splatting`, and its rasterizer, KNN and SSIM extensions. The exact Git revisions, training flags, renderer settings, seeds, input digests and checkpoint hashes are in each trajectory's manifests. Keep the 12 centered images, canonical-assisted initialization and held-out reference consistent with the frozen experiment. GPU reduction and densification can introduce run-to-run variation even for identical input bytes and seeds.

The queue treats existing completion markers as completed work. For a new fit, use a separate working copy with an empty destination for the selected new-run group, while retaining its historical inputs and fixed references. Example for the fresh-seed capped arm on object 105:

```powershell
& $py scripts/cap_geometry.py $r --scene 105 --arm capped --group fresh
```

The original verification and package commands are `python scripts/cap_package.py ROOT preflight`, `python scripts/cap_package.py ROOT test-inputs`, `python scripts/cap_package.py ROOT build` and `python scripts/cap_package.py ROOT verify`. Packaging checks the available drive capacity, requires the reports and a complete model population, then reads back the finished ZIP and verifies every member against its SHA-256 inventory. The additional `verify-extracted` action consumes the finished ZIP, performs the CPU replay inside a temporary extracted copy and writes a detached `release_replay.json` receipt that binds the replayed tables to the archive SHA-256.
