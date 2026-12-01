# Reproducing the photometric harmonization study

Run the commands below from `studies/photometric_harmonization` in the `photometric-harmonization-v1` revision. The source, research plan, fitted-model descriptions, decisions and tables are in the repository. The release stores the fitted weights, evidence arrays, rendered images and historical experiment bundles. [Release assets](https://github.com/Huyrua27/faithfulrecon/releases/tag/photometric-harmonization-v1) · [Public file manifest](assets-manifest.json)

## Check the committed results

Python 3.11 or newer can verify the historical replay receipt, its 13 CSV tables, both figure files, audit records and original scoring scripts. This command requires no packages or network connection.

```shell
python tools/verify_study.py
```

## Recompute the final comparison on CPU

Use Python 3.12 in an isolated environment. These versions match the historical analysis libraries and OpenCV runtime. The original host ran a CUDA build of PyTorch on CPU. The CPU wheel is sufficient for this replay. [Recorded environment](outputs/shadow_cap/replay_environment.json)

```shell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 Pillow==12.2.0 matplotlib==3.9.2 opencv-python==4.10.0.84 scikit-image==0.24.0 scikit-learn==1.5.1 plyfile==1.1.3 pytest==7.4.4
python -m pytest -q -p no:cacheprovider outputs/research/test_pipeline.py
python tools/fetch_evidence.py
python tools/replay_comparison.py --output work/recomputed-comparison
```

The downloader checks the size and SHA-256 of the three public archives before reuse. The download totals about 2.46 GB. Allow another 2 GB for temporary extraction. The scorer uses a fresh temporary directory and accepts an unused destination for its output. Pass `--cache PATH` to both commands to relocate the download cache, or `--temp-dir PATH` to the scorer to relocate temporary files. Cached archives can also be populated using `python tools/fetch_evidence.py --source-dir PATH` with the original GitHub asset filenames.

The replay rechecks the 72 fitted model fingerprints, 216 held-out renders, physical scan depths, foreground masks, view membership, identical initialization and paired seeds. It recomputes the 13 result tables, both figures, a 432-row independent geometry check and six scene-level sign tests. The final receipt reports the public archive identities and which tables and figures were byte-identical. For cross-platform comparisons, the verifier also checks the parsed tables (`rtol=1e-10`, `atol=1e-8`), independent scientific evidence and figure pixels. This workflow needs neither a GPU nor third-party model weights.

On the original analysis environment, replaying the three public release archives reproduced all 13 tables and both figures byte-for-byte. [Public replay receipt](outputs/published_comparison/public_replay.json)

### Historical and public evidence

The original scorer authenticated its GC-ILA input by hashing the entire historical archive. The public archive omits private team material and normalizes personal machine paths. The adapter checks the public archive digest, requires the historical GC parent identity, authenticates the four exact GC and shadow CSV inputs used by the original scorer, and runs the original measurement and aggregation functions. Every changed run-manifest digest must match both sides of the public manifest's per-file mapping. The adapter also reads Windows-style historical command paths on other platforms. [Frozen scorer](scripts/published_chroma_score.py) · [Historical replay receipt](outputs/published_comparison/chroma_extracted_replay.json)

## Restore other experiments or the fitted correction model

```shell
python tools/fetch_evidence.py --list
python tools/fetch_evidence.py --asset study-models-and-arrays.zip
python -m zipfile -e work/public-evidence/study-models-and-arrays.zip .
```

The weights bundle restores 11 first-party checkpoints and five computed arrays to their original `outputs/` paths. Its internal `MODEL_ARRAY_CONTENTS.json` records their digests. Use `--asset NAME` for another stage or `--all` for all 20 assets. For a historical stage, unpack the selected stage archives in a fresh directory, preserving their internal layout. The public manifest lists the historical archive path and any public changes to members. Original scripts that require an entire historical ZIP to match its old SHA-256 will reject a changed public ZIP. Their original receipts remain available alongside the public archive records.

## Rerun preprocessing and 3DGS optimization

The archived release replay evaluates the original fits. Training anew additionally requires the original data, the GPU trainer and the relevant upstream checkpoints. The pilot instructions include dataset fetching, exact Graphdeco revision and CUDA build steps. The CHROMA instructions identify the official checkpoint and revision. Replace historical host path examples with the local study root and Python interpreter. [Pilot setup and data acquisition](outputs/research/README.md) · [Classical controls](outputs/network_decision/reproduce.md) · [Capped-model reproduction](outputs/shadow_cap/reproduce.md) · [CHROMA inference and reconstruction](outputs/published_comparison/chroma_reproduction.md)

The final benchmark uses DTU scans 105, 106, 110, 114, 118 and 122. Camera 18 is the shared observed reference in the 12 input views. Cameras 12, 19 and 28 are held out. Each method uses six paired seeds, 6,000 vanilla 3DGS iterations, 320×240 images and common initialization from canonical training photographs. The two arms share the backend. GPU reruns can vary even with a fixed seed. [Experiment protocol](outputs/published_comparison/protocol.md)
