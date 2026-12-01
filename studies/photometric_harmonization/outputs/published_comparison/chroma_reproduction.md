# Reproducing the fixed-reference CHROMA comparison

The project evaluated [Shin and colleagues' official CHROMA release](https://github.com/jsshin98/CHROMA/tree/8e0e6a33ab2ef7c28c7dbfe539eb24770a6406d3) with its pretrained inference checkpoint. We supplied the observed canonical-light training camera (18) as the common reference for both methods. The upstream application ordinarily selects its reference automatically. The other 11 mixed-light training images form a single chunk, in ascending physical camera order. The official BGFormer sees 224×224 inputs and applies its grids to the original 320×240 photographs. The adapter preserves the reference, clamps outputs to the display interval and writes 8-bit RGB before the shared COLMAP camera-centering step. It reads same-camera light-3 captures only after prediction, for scoring and camera metadata.

## Required files

The CHROMA reconstruction evidence ZIP contains the exact physically mixed inputs to the preprocessing network, the images and sparse files consumed by 3DGS, per-scene provenance, settings, training commands and logs, all 36 final PLYs, 108 held-out render images and 108 physical per-camera depth/opacity map bundles. The detached `chroma_release.json` gives its byte length and SHA-256. The internal `CHROMA_CONTENTS.json` lists every payload member. The prior [capped-model release](../shadow_cap/release.json) identifies the reused candidate, evaluation surfaces and archived data; SHA-256 of the prior ZIP is `9aed1a2aa880a1cbd88d4df34d93ecbfc13098feaacc5a3b495441d29c2c3581`. Source DTU paths retain their original physical camera and lighting identifiers.

For new CHROMA inference, check out upstream commit `8e0e6a33ab2ef7c28c7dbfe539eb24770a6406d3` into `work/chroma-reference`. Place the authors' 544,169,035-byte checkpoint at `work/chroma-final.pth`, SHA-256 `fa360f7c173f5c46e5a0398159820eacd0b3aa1b7027d8d7e76d048ec475f202`. The archived adapter SHA-256 is `b1fe624f188a6f537111d481eeb964ee69142b63bd5dd323649a8558eeb4ab2c`. Additional package `huggingface_hub==0.35.3` is available in this host's `work/chroma-vendor`. Training also requires the previous study's pinned Graphdeco checkout with compiled CUDA extensions, independent DTU scans, and the original canonical traversal data at the recorded paths. [Official checkpoint download](https://drive.google.com/file/d/1zxd2E0tOSAywLfNmCWGGdJYXFRiY3Pdc/view) · [Prior environment and renderer setup](../network_decision/reproduce.md)

## Commands

To reproduce the existing scores without retraining, restore the capped-model ZIP at the study root, then overlay the new CHROMA ZIP. The primary scorer additionally checks the earlier GC-ILA benchmark's archived capped rows by name and SHA-256. Its delta ZIP must reside at `outputs/gc_benchmark/gc_benchmark_delta.zip`, and its two source tables must be extracted to `outputs/gc_benchmark/geometry_by_camera.csv` and `rgb_by_camera.csv`. Its SHA-256 is `84f4c832d769ffac489e4da131d13978c0e17a36065689119233350098e1cd7c`. The `verify-extracted` command stages these three releases into a temporary directory, regenerates the official tables, independent check and paired figure, and compares each with its archived version. The CHROMA preprocessing `replay` action additionally uses the authors' repo and checkpoint.

Set the study root and Python interpreter to their local paths. Run the CHROMA adapter in a clean experimental workspace with the original study data and empty new export/run directories. The adapter deliberately fails on pre-existing export directories. The independent forward check uses a new temporary location and compares its exports with saved files.

```powershell
$r = 'C:/path/to/study'
$py = 'C:/Users/phatl/anaconda3/python.exe'
$env:PYTHONPATH = "$r/work/chroma-vendor"
$env:OMP_NUM_THREADS = '1'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$sceneDirs = 105,106,110,114,118,122 | ForEach-Object { "$r/work/extension-input-$_/scan$_" }
& $py scripts/chroma_comparator.py $r @sceneDirs
& $py scripts/published_chroma_runs.py $r
& $py scripts/published_chroma_release.py $r replay
& $py scripts/published_chroma_release.py $r verify
& $py scripts/published_chroma_release.py $r verify-extracted
```

The run driver checks raw mixed-light source pixels, common initialization, camera and anchor hashes, preprocessing checkpoint and official revision, six-seed optimizer settings, fixed physical scan reference and final manifests. It runs up to two simultaneous 3DGS optimizations on an RTX 4060 Laptop GPU. Successful repeats of a 3DGS fit can differ numerically even under the same seed. The archive retains actual scored checkpoints and maps. The forward replay uses a fresh Git clone at the pinned revision, six independent output directories plus historical scan 63, and compares each trainer PNG, export metric file, camera file and initializer byte for byte.
