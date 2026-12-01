# Reproduce the network decision experiments

Use the [pilot setup](../research/README.md) to restore the original DTU adapter, pinned 3DGS renderer, compiled CUDA extensions, RoMa caches and six-view/12-view input exports. The experiment uses Python 3.12.7 and the original 320×240 input size. The user-facing [protocol](protocol.md) specifies the scene split, selection rule and numerical operating points.

## Repeat the downstream comparison

In PowerShell, set the pilot path and choose an unused directory for the new runs. Extract the evidence ZIP into that directory. The following example reconstructs the primary scan 1 trajectories. The input dictionary in each run manifest contains absolute local paths. When moving the workspace, remap those paths to the restored training exports and check them against the accompanying file hashes.

```powershell
$pilot = 'C:\Users\phatl\Documents\Codex\2026-11-25\read-3dgs-photometric-harmonization-research-plan'
$bundle = Join-Path $pilot 'outputs\network_decision'
$fresh = Join-Path $pilot 'work\independent-repeat'
New-Item -ItemType Directory -Path $fresh -ErrorAction Stop
Expand-Archive -LiteralPath "$bundle\reproduction_evidence.zip" -DestinationPath "$fresh\evidence"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$m = Get-Content "$fresh\evidence\work\long-scan1\manifest.json" -Raw | ConvertFrom-Json
$m.inputs | ConvertTo-Json | Set-Content -Encoding utf8NoBOM "$fresh\inputs.json"
python "$bundle\source\geometry_trajectories.py" $pilot "$pilot\work\nested-pilot\scan1" "$fresh\inputs.json" "$fresh\long-scan1" --steps 1500 3000 6000 --seeds 0 1 2
```

For the scan 6 core trajectory, use the manifest from `long-scan6`, the scene directory `work/separate-subset/scan6` and `--steps 6000`. For the additional arms use `comparators-scan1` or `comparators-scan6` with the same scene directory and `--steps 6000`. The checkpoint files and per-ray maps remain in the pilot workspace. The archive provides their checksums, input and evaluator provenance, logs, per-view metrics and fixed reference arrays. A fixed seed preserves camera order in the traced replicates. Exact retraining can produce different Gaussian parameters on this GPU. Re-evaluating a saved checkpoint and retraining from scratch answer different reproducibility questions.

## Regenerate corrections and diagnostics

* The scan 6 photographs came from the official DTU SampleSet and the archived `scan6_subset.json`. Run the existing fetcher with `--scenes 6 --training 7 9 11 13 16 18 21 24 26 29 31 34`. Use `pilot.py --photos-only --cases E3` with this config, the original held-out cameras and shared RoMa cache. Direct these steps to a fresh run root when recreating outputs.
* Run `gate_baselines.py PILOT SCENE_DIR NEW_EXPORT_DIR` for affine RGB gains and offsets, sparse guidance with the 5×5 local field, independent CLAHE, the smooth luminance partial oracle and the original four inputs. Supply `--sparse-min-edge 4` with a different export directory for the sensitivity arm. The original source snapshot preserves the version used before adding this optional argument. The default keeps the original 24 matches per edge.
* Run `oracle_grid.py PILOT SCENE_DIR` to fit the existing 5×5 field to the same-pose training targets. Run `exposure_diagnostic.py PILOT OUTPUT_JSON` for absolute versus incremental exposure recovery on the previous six-view controls. For new runs of scripts with fixed output names, use a fresh pilot layout with the necessary existing datasets and source inputs available.
* The CHROMA comparison uses the official model at commit `8e0e6a33ab2ef7c28c7dbfe539eb24770a6406d3` and the authors' inference checkpoint, loaded strictly with gradient updates disabled. Put the checkout under `work/chroma-reference` and the checkpoint at `work/chroma-final.pth`. The adapter uses camera 18 as the shared reference, 224×224 encoder frames, one sequence chunk and official bilateral slicing at the original input resolution. Run `chroma_comparator.py PILOT SCENE_DIR [SCENE_DIR ...]`. The optional `--case clean` or `--case E1` uses the archived six-view control directories. The local environment needed the extra package `huggingface_hub==0.35.3` in a separate target directory on `PYTHONPATH`. The project’s proposed network is separate from this frozen competitor. [Official CHROMA release](https://github.com/jsshin98/CHROMA)
* The free-space sweep runs with `validate_free_space_sweep.py PILOT OUTPUT_JSON`. Two copies of `trace_repeat.py PILOT NEW_REPEAT_DIRECTORY` reproduce the technical tracing experiment using the archived scan 1 canonical seed-0 training command. The two input tracing paths used here were `work/tech-repeat/a` and `work/tech-repeat/b`. Evaluating those runs uses `evaluate_repeats.py PILOT`.
* Regenerate the tables with `summarize_gate.py PILOT_WORK NEW_OUTPUT_DIRECTORY`. Each reconstruction is reduced over the same three camera views, then compared within seed. The independent units remain scenes and reconstruction runs. The held-out pixels share image content and the three seeds share the same split.

The two development scenes differ in subject and training subset. Their difference cannot isolate a camera-subset effect. Both use fixed canonical-photo-assisted initialization from training cameras. Scan 15 was reserved and never opened in this experiment.

## Follow-up runs

* Run `local_prior_control.py PILOT SCENE_DIR` for the quarter-strength regularization arm. The script checks pixel-for-pixel agreement with the original local fit at unit strength. For its matched oracle run `oracle_grid.py PILOT SCENE_DIR --prior-scale 0.25`. The downstream manifests use the directory names `prior-scan1`, `prior-scan6`, `matched-prior-scan1` and `matched-prior-scan6`.
* Run `recoverable_partition.py PILOT SCENE_DIR` for the two training-target interventions. The downstream manifests use `partition-scan1` and `partition-scan6`. Every arm uses the same 6,000-iteration endpoint and seeds. Run `decision_metrics.py OUTPUT_DIRECTORY` after generating the tables to reproduce the operating-point decisions.
* Run `support_diagnostic.py PILOT OUTPUT_JSON` to compare the broad luminance errors with usable training matches. A covered pixel lies within four pixels of at least one retained match endpoint on the photometric fitting split. The result measures spatial availability of observations. It cannot certify the endpoint's illumination or correspondence accuracy.
* Run `stage_scene_split.py PILOT OUTPUT_JSON --training 2 4 13 38` for the prospective scene-disjoint data. The downloader fetches selected members from the official rectified-image, point-cloud and SampleSet archives, checks ZIP CRCs, decodes the images and records SHA-256 digests. The staged validation object is scan 24. The held-out final object is scan 15. Four additional object IDs support an initial experiment only. We visually screened training candidates for obvious material issues and replaced scan 8 after observing a glossy sphere. Scan 33 shared the animal figure in scan 2 and was excluded. Formal material labels remain unavailable. [Official DTU dataset](https://roboimagedata.compute.dtu.dk/?page_id=36)
