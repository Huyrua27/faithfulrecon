# Reproduce the DTU development pilot

Run these commands from the task workspace in PowerShell. The code is in `outputs/research`. Use Python 3.12 with a CUDA-enabled PyTorch installation. The observed setup was Python 3.12.7, PyTorch 2.8.0+cu129, torchvision 0.23.0+cu129, CUDA 12.9, NVIDIA driver 576.57, MSVC 14.39 and an RTX 4060 Laptop GPU with 8 GB VRAM. The local experiment added packages under `work/vendor` to preserve the original environment. The OpenCV runtime reported its version in each run manifest. For a fresh environment, install a single OpenCV distribution.

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r outputs/research/requirements.txt
python -m pip install --no-deps romatch==0.1.2
git clone https://github.com/graphdeco-inria/gaussian-splatting.git work/gaussian-splatting
git -C work/gaussian-splatting checkout 54c035f7834b564019656c3e3fcc3646292f727d
git -C work/gaussian-splatting submodule update --init --recursive --depth 1 -- submodules/diff-gaussian-rasterization submodules/fused-ssim submodules/simple-knn
```

Build the extensions from an x64 Visual Studio developer shell. Adjust the architecture list for your GPU. The GUI viewer submodule is unnecessary.

```powershell
$env:TORCH_CUDA_ARCH_LIST = "8.9"
$env:MAX_JOBS = "3"
$env:DISTUTILS_USE_SDK = "1"
python -m pip install --no-build-isolation --no-deps work/gaussian-splatting/submodules/diff-gaussian-rasterization work/gaussian-splatting/submodules/simple-knn work/gaussian-splatting/submodules/fused-ssim
```

Fetch the official DTU `SampleSet` members. The downloader supports `--zip` for a complete local official archive. Cite Jensen et al., CVPR 2014 when using the dataset. [Official DTU MVS data](https://roboimagedata.compute.dtu.dk/?page_id=36)

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
python outputs/research/fetch_dtu.py work/data
python outputs/research/fetch_dtu.py work/data --scenes 1 --training 7 10 15 22 26 34
curl.exe -fL -o work/roma_outdoor.pth https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth
curl.exe -fL -o work/dinov2_vitl14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth
```

RoMa v2 obtains the official v2.0.1 checkpoint and pinned DINOv3 source through Torch Hub. Match caches record model, weight checksums and native confidence. RoMa v1 has no native precision matrix in the API used here. Its Windows run uses a 336 px coarse resolution, PyTorch local correlation and two one-way calls. RoMa v2 uses the 320 px turbo setting and two one-way calls. RoMa v1 is installed with its frozen-inference dependencies from the requirements file. Its optional benchmark and training dependencies are outside this environment. [RoMa v1 source and license](https://github.com/Parskatt/RoMa) · [RoMa v2 source and releases](https://github.com/Parskatt/RoMaV2)

```powershell
python -m pytest outputs/research/test_pipeline.py -q -p no:cacheprovider
python outputs/research/validate_renderer.py --repo work/gaussian-splatting --output work/gpu-validation-new
python outputs/research/pilot.py --data work/data --cache work/matches --repo work/gaussian-splatting --jobs work/jobs --output work/pilot-6-new --matcher-check
python outputs/research/pilot.py --config outputs/research/pilot_12_views.json --data work/data --cache work/matches --repo work/gaussian-splatting --jobs work/jobs --output work/pilot-12-new --matcher-check
python outputs/research/pilot.py --config outputs/research/pilot_recoverable_exposure.json --data work/data --cache work/matches --repo work/gaussian-splatting --jobs work/jobs --output work/pilot-exposure-new --matcher-check
python outputs/research/compare_matchers.py --data work/data --weights work --output work/matcher-comparison-new
python outputs/research/compare_references.py --repo work/gaussian-splatting --data work/data --run work/pilot-6-new --output work/reference-comparison-new.json
python outputs/research/attribute_candidates.py --repo work/gaussian-splatting --data work/data --run work/pilot-6-new --output work/natural-attribution-new.json
python outputs/research/perceptual_metrics.py --runs work/pilot-6-new work/pilot-12-new work/pilot-exposure-new --data work/data --output work/lpips-new
python outputs/research/summarize.py --runs work/pilot-6-new work/pilot-12-new work/pilot-exposure-new --output work/summary-new
```

Use a fresh output basename for each run because it also identifies checkpoints under `--jobs`. The pilot supports `--scenes`, `--cases` and `--photos-only`. Pair-level diagnostics include accepted coverage, forward–backward and epipolar errors, plus scan-backed endpoint error where measured depth is visible in both cameras. The matching cache stores native warp, overlap, raw confidence and precision when exposed by the model. The fit excludes samples touching simulated clipping or near-black or near-saturated values. The experiments preserve the full RGB image when producing a correction.

## Read the result files

- `run.json` records the configuration, package versions, renderer revisions and code hashes. Each case manifest includes source checksums, case settings, split and seed, camera and initialization identities, and match cache IDs. The training command, checkpoint SHA-256 and measured time are in the evaluation metrics.
- `photometry.json` reports per-input canonical PSNR, SSIM, luma-gradient error, clipping, fit history and fixed within-case match residuals. Exact canonical pairs use `exact: true` and JSON `null` PSNR. `correction_fields.npz` stores per-view log gains. For the local arm these are residual fields composed with the global transforms.
- `fixed_reference.npz` stores held-out real-to-real matches, scan depth, pseudo-depth and propagated pixel-noise uncertainty. A reference-depth array uses meters and NaN for unassessed pixels. `geometry_*.npz` stores model depth, opacity and free-space maps for 10, 20 and 40 mm tolerances.
- CUDA inverse depth is the unnormalized sum of compositing weight divided by Gaussian center Z. The evaluator divides composited alpha by that sum to get the harmonic mean of center Z, with a 0.05 opacity threshold. The auxiliary white-on-black render exposes alpha. For free-space scoring, each ray uses the next lower 10 mm center-Z cutoff. The actual CUDA ordering, alpha cutoff and early termination apply. Depth near edges and overlapping layers should be interpreted with those conventions.
- `reconstruction.csv` contains one row per held-out view. Report scene means and paired differences. The three views from one scene share a reconstruction and are dependent observations.
- `lpips.csv` records post-hoc LPIPS VGG v0.1 on the original-size adapter outputs and on held-out renders cropped to their common valid footprint. The metadata records both metric weight hashes. [LPIPS official implementation](https://github.com/richzhang/PerceptualSimilarity)

The correction has no dependency on a trained 3DGS scene. Training reads only the exported training views. The held-out images enter the reference/evaluation path. Upstream 3DGS is pinned under its research-use license. [Graphdeco source and license](https://github.com/graphdeco-inria/gaussian-splatting)
