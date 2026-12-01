# Run the final capped model on twelve views

From `studies/photometric_harmonization`, run the following in a Python 3.11+ environment with CPU PyTorch, NumPy and Pillow. The original inference used Python 3.12 and PyTorch 2.8. This example uses DTU scan 63, one of the earlier development scenes.

```shell
python tools/run_capped_example.py
```

The command downloads the 3.5 MB [model and array archive](https://github.com/Huyrua27/faithfulrecon/releases/download/photometric-harmonization-v1/study-models-and-arrays.zip), verifies its release checksum, and extracts the prepared observations and two frozen checkpoints into a temporary directory. For an offline run with a previously downloaded copy, supply the archive and a new output directory.

```shell
python tools/run_capped_example.py --asset /path/to/study-models-and-arrays.zip --output work/capped-example-offline
```

Open the twelve numbered RGB images in `work/capped-example/` or the directory you selected. Filenames identify physical cameras. The runner applies the fitted first stage, computes the checkpoint’s 5×5 residual grid, weights the interpolated field by the original correspondence support and caps the residual linear-RGB gain at 2×. It verifies that the anchor photograph for camera 18 remains pixel-identical. `prediction.json` records the input and checkpoint hashes, camera IDs, grid dimensions, maximum residual gain and PyTorch version.

The input bundle already contains images, fitted proposals and neighborhood features. The example runs image inference on CPU. The published geometry comparisons additionally require vanilla 3DGS reconstruction and independent scan evaluation. [Original controlled export](../scripts/shadow_cap_inputs.py) · [Model and geometry results](../outputs/shadow_cap/report.md)
