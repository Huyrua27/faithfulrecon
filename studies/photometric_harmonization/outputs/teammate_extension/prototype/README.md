# Run the exploratory correction network

The release includes a 9,411-parameter PyTorch model, selected weights and a twelve-view scan 63 input example. In this directory, use the same Python environment as the research pilot, or install compatible versions of PyTorch, NumPy and Pillow. The tested PyTorch version is 2.8.0+cu129. Prediction on prepared inputs runs on CPU.

```powershell
python field_predictor.py predict sample_inputs.npz checkpoint.pt corrected
```

This writes twelve PNGs at 320 × 240, a `fields.npz` archive and prediction provenance. The archive contains the 5×5 local RGB log-gain for each camera, the fixed global gain, and a pixel-level clipping mask. The sample has input images and correspondence features only. The verification run reproduced all twelve images used in the scan 63 geometry experiment byte for byte. [Source](field_predictor.py) · [Weights](checkpoint.pt) · [Sample inputs](sample_inputs.npz) · [Verification](verification.json)

## Model and training

A shared CNN with two 3×3 convolutions and ReLU activations reads 19 channels on a 15×20 observation grid. Those channels contain source and anchor RGB, signed and absolute verified-neighbor log-color differences, log match support, the frozen global RGB fit and a local classical prior. Adaptive average pooling and a 1×1 output head produce a residual on the 5×5 grid. The residual and total local field are bounded to one stop per channel. The separately fitted global gain can contribute an additional stop. The anchor and disconnected cameras use identity. New calibrated frames need the frozen RoMa v2 observations and the classical fit before this network runs. The observation builder in the reproduction bundle takes input frames, cameras and clipping masks. Its dataset experiment wrapper also writes a separate target file for scoring.

Four objects supplied 16 object/lighting cases. Mixed lighting, swapped physical lights, clean captures and recoverable exposure attenuation all had equal sampling weight. Each optimizer update processed one twelve-view case. Training uses canonical-target sRGB error, a luma-gradient term, a low-weight verified correspondence term and a penalty on the residual field. Canonical targets enter model fitting and checkpoint scoring. At inference the model consumes the input bundle alone. The trainable weights contain no per-scene parameters. [Training configuration and hashes](training.json)

Scan 24 selected update 320 from checkpoints at steps 0 through 400. Equal-case, non-anchor validation RMSE fell from 0.16547 to 0.08805. The independently repeated CPU fit produced the same selected tensors and validation history. Zero network residual gives exactly the classical field coefficients. Relative to the archived classical PNGs, float32 rendering changed a single 8-bit code in 0.00043% of channel values on scan 63 and 0.00058% on scan 83. [Selection history](validation.csv) · [Scan 63 check](export_scan63.json) · [Scan 83 check](export_scan83.json)

## Transfer and limitations

On mixed physical light the network reduced non-anchor RMSE from 0.1699 to 0.1414 on scan 63 and from 0.1853 to 0.1628 on scan 83 versus the frozen classical field. On known clean images the network introduced 0.0218 and 0.0391 RMSE. On exposure-only inputs it reduced raw RMSE from 0.0515 to 0.0219 and from 0.0491 to 0.0263. The anchor remained exact in every test case. On scan 83 the mixed-light luminance-gradient error was slightly higher than both raw and classical. Shadows under the objects remain visible in the image-error maps. [All photometric controls](transfer_photometry.csv) · [Images and correction fields](transfer_examples.png)

The four training objects, validation object, fixed camera layout and one network seed bound the interpretation. The repeat checks software reproducibility on this host. It does not measure variation from independent model initializations. Scans 63 and 83 were held out from optimization and checkpoint selection. Their classical reconstruction scores were known when this prototype was built. Scan 15 remains reserved for a later blind test. [Geometry decision](../report.md)
