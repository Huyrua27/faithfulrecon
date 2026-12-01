# Reproducing the capped-input versus GC-ILA benchmark

The experiment uses six DTU objects (105, 106, 110, 114, 118 and 122), six reconstruction seeds (0–5), 12 training images per object, three held-out cameras (12, 19 and 28) and 6,000 3DGS steps. The 72 new trajectories are the two GC-ILA variants, each applied to raw mixed-light training photos. The 36 capped-input vanilla trajectories and the frozen correction weights come from the preceding release. Seed groups are called `original` for 0–2 and `fresh` for 3–5.

## Restore and rescore the published evidence on CPU

Download the two ZIPs and the detached release JSON sidecar. Keep the predecessor ZIP intact. The scorer verifies the archived capped checkpoint and ray evidence against that ZIP. Create the following layout in a directory of your choice.

| Relative path | Purpose |
|---|---|
| `outputs/shadow_cap/shadow_cap_evidence.zip` | The 1,690,583,508-byte predecessor containing the fixed preprocessing weights, capped inputs, 36 reused trajectories, physical references and camera calibration. SHA-256 `9aed1a2aa880a1cbd88d4df34d93ecbfc13098feaacc5a3b495441d29c2c3581` |
| `outputs/gc_benchmark/gc_benchmark_delta.zip` | Additional and changed files including the new GC checkpoints, masks, input provenance, training logs, alignment coefficients, rendered images, physical map arrays, scripts and result tables. The exact size and SHA-256 are in the detached release JSON |
| `outputs/gc_benchmark/release.json` | File sizes, archive fingerprints and inventory counts. `release_replay.json` records the original CPU verification |

The ZIP contains a per-member SHA-256 inventory in `GC_DELTA_MANIFEST.json`. Parent paths with the same file hash are inherited. The image-input audit is also available independently as `input_evidence.zip` with `input_release.json`. The main delta contains or inherits all 500 of that audit's individual inputs, so the input-only ZIP is optional.

Use Python 3.12 with the versions in the parent release's `outputs/shadow_cap/replay_environment.json`. The original analysis used NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2, Pillow 12.2.0, Matplotlib 3.9.2 and PyTorch 2.8.0+cu129 in CPU mode. The parent contains the project requirements. Leave Python assertions enabled. The following PowerShell commands check the two archives before reading scripts from them. Replace the first two paths with the local installation and release root.

```powershell
$py = 'C:/Users/phatl/anaconda3/python.exe'
$releaseRoot = 'C:/path/to/release'
$out = Join-Path $releaseRoot 'outputs/gc_benchmark'
$delta = Join-Path $out 'gc_benchmark_delta.zip'
$parent = Join-Path $releaseRoot 'outputs/shadow_cap/shadow_cap_evidence.zip'
$release = Get-Content -LiteralPath (Join-Path $out 'release.json') -Raw | ConvertFrom-Json
$baseHash = '9aed1a2aa880a1cbd88d4df34d93ecbfc13098feaacc5a3b495441d29c2c3581'
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $parent).Hash.ToLower() -ne $baseHash) { throw 'Parent SHA-256 mismatch' }
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $delta).Hash.ToLower() -ne $release.delta.sha256) { throw 'Delta SHA-256 mismatch' }
$bootstrap = Join-Path $env:TEMP ('gc-scripts-' + [guid]::NewGuid().ToString('N'))
& $py -c "import pathlib,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); [z.extract('scripts/'+f+'.py',sys.argv[2]) for f in ('gc_benchmark_check','gc_benchmark_package')]" $delta $bootstrap
$pack = Join-Path $bootstrap 'scripts/gc_benchmark_package.py'
$replayRoot = Join-Path $env:TEMP ('gc-results-' + [guid]::NewGuid().ToString('N'))
& $py $pack $releaseRoot restore --destination $replayRoot
if ($LASTEXITCODE -ne 0) { throw 'Evidence restoration failed' }
Set-Location -LiteralPath $replayRoot
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py scripts/gc_benchmark_score.py $replayRoot
if ($LASTEXITCODE -ne 0) { throw 'Primary scoring failed' }
& $py scripts/gc_benchmark_check.py $replayRoot --crosscheck
if ($LASTEXITCODE -ne 0) { throw 'Independent scoring failed' }
& $py scripts/gc_benchmark_figure.py $replayRoot
```

The restored relative paths resolve the original Windows locations in the frozen manifests. `paired_scenes.csv` contains the scene-level estimates, `paired_summary.csv` contains the across-object sign tests, and `geometry_verdict.json` binds the 108 reconstructions, locked protocol and official outputs. `independent_check.json` contains the separate direct-map calculation for both physical supports, both baselines and both triplets. The independent check projects foreground from measured calibration, recomputes available-ray MAE and coverage, and reduces premature opacity over all physical support rays.

To check the historical context, run `gc_benchmark_history.py ROOT`. It independently pairs the clean and synthetic-strong teammate runs within seed and object, recovers the 12 scene/method effects and verifies their source files.

For the stronger replay that regenerates results in a separate temporary directory, copy the published result files and the detached `release.json` alongside the delta first. A fully restored copy already has the result files, so you can put the delta and its sidecar into that copy and run the following. The helper creates a fresh extraction, omits the old scoring tables before executing either scorer, and compares the regenerated tables, verdict, independent check and figure with the released files.

```powershell
Copy-Item -LiteralPath $delta -Destination (Join-Path $replayRoot 'outputs/gc_benchmark')
Copy-Item -LiteralPath (Join-Path $out 'release.json') -Destination (Join-Path $replayRoot 'outputs/gc_benchmark')
& $py $pack $replayRoot replay
```

## Rerun the two GC-ILA arms in a fresh output directory

Creating new GPU trajectories is a separate test of run-to-run reproducibility. The radiometric preprocessing weights and the one-stop deployment cap are frozen. This command restores the photos, source masks, sparse initialization, held-out evidence, prior capped controls and research sources into another new directory, without bringing over any GC trajectory completion markers. The 72 new jobs compare against the released capped checkpoints. GPU reductions and densification can vary between otherwise matched executions.

```powershell
$trainRoot = Join-Path $env:TEMP ('gc-train-' + [guid]::NewGuid().ToString('N'))
& $py $pack $releaseRoot restore-inputs --destination $trainRoot
if ($LASTEXITCODE -ne 0) { throw 'Training-input restoration failed' }
Set-Location -LiteralPath $trainRoot
& $py scripts/gc_benchmark_inputs.py $trainRoot 105 106 110 114 118 122
if ($LASTEXITCODE -ne 0) { throw 'Input registration failed' }
```

The original Windows runtime used Python 3.12.7, PyTorch 2.8.0+cu129 and an NVIDIA GeForce RTX 4060 Laptop GPU. The launcher verifies exact Python, PyTorch, GPU, CUDA and renderer identities against the capped controls. Recreate that environment for this matched benchmark. The separate GC input-support audit imports the fused-SSIM module used by the adapted trainer. Build the module before running this audit in a new environment. For native dependencies, use the recorded Graphdeco checkout and build its Gaussian rasterization, simple-KNN and fused-SSIM modules for the local CUDA/PyTorch environment. The manifest at `work/gc-ila-scan63/manifest.json` records every backend/submodule commit, the original trainer SHA and its adapted SHA. The release contains the trainer, its adaptation and the upstream license. In a fresh training restore, obtain the complete upstream checkout as follows.

```powershell
$backend = Join-Path $trainRoot 'work/gaussian-splatting'
git clone --no-checkout https://github.com/graphdeco-inria/gaussian-splatting.git $backend
git -C $backend checkout --detach 54c035f7834b564019656c3e3fcc3646292f727d
git -C $backend submodule update --init --recursive -- submodules/diff-gaussian-rasterization submodules/simple-knn submodules/fused-ssim
$env:TORCH_CUDA_ARCH_LIST = '8.9'
& $py -m pip install --no-build-isolation --no-deps (Join-Path $backend 'submodules/diff-gaussian-rasterization') (Join-Path $backend 'submodules/simple-knn') (Join-Path $backend 'submodules/fused-ssim')
if ($LASTEXITCODE -ne 0) { throw 'Renderer module installation failed' }
& $py scripts/gc_benchmark_input_audit.py $trainRoot
if ($LASTEXITCODE -ne 0) { throw 'Input support audit failed' }
& $py scripts/gc_benchmark_run.py $trainRoot --workers 2
if ($LASTEXITCODE -ne 0) { throw 'GC reconstruction queue failed' }
& $py scripts/gc_benchmark_score.py $trainRoot
if ($LASTEXITCODE -ne 0) { throw 'Primary scoring failed' }
& $py scripts/gc_benchmark_check.py $trainRoot --crosscheck
if ($LASTEXITCODE -ne 0) { throw 'Independent scoring failed' }
& $py scripts/gc_benchmark_figure.py $trainRoot
```

For a single three-seed group, use `gc_benchmark_run.py ROOT --scene 105 --arm gc_mixed --group original`. Each of the 24 groups writes `complete.json` after producing its three 6,000-step checkpoints and evaluations. The two scorers expect the entire six-object, three-arm, six-seed population. The full-support and object-support primary estimates give each held-out camera, seed and object equal weight at the corresponding reduction level. Positive depth gain means lower error for the capped input. Premature opacity and coverage use the opposite subtraction order, capped minus GC-ILA.

## Evidence paths

| Relative path | Contents |
|---|---|
| `work/gc-benchmark-inputs/scanID` | Original training silhouette files and hashes, registered masks, fit and loss counts |
| `work/extension-base/scanID/mixed_raw` | Actual centered raw trainer images and matched COLMAP sparse model |
| `work/gc-benchmark-runs/scanID/ARM/GROUP/seed_N/ARM` | New GC trajectory log, alignment parameters, 3DGS checkpoint, camera metadata, held-out RGB and physical depth/opacity maps |
| `work/shadow-cap-runs/scanID/capped/GROUP/seed_N/capped` | Prior matched vanilla model trained on the capped input |
| `work/extension-input-ID/scanID/references` | Fixed measured DTU rays and calibration records |
| `outputs/gc_benchmark` | Locked design, methods, historical comparison evidence, all official tables, independent check, report and figure |

