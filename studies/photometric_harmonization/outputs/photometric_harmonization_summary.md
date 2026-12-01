# Harmonizing mixed-light photographs for sparse-view 3D Gaussian Splatting

**Our capped model achieved the lowest average depth error and the highest held-out image quality on six DTU objects. Both GC-ILA variants produced less opacity in front of measured surfaces.** The evidence supports carrying the model forward for independent validation. A consistent geometry advantage remains unproven.

## Method

We harmonize the training photographs before running standard 3D Gaussian Splatting (3DGS). A frozen first stage corrects global and local color differences. A small convolutional network then uses appearance and color differences at matched points across views to predict a **5×5 grid of brightness gains for each photograph**. We interpolate the grid to image resolution and attenuate the correction where correspondence support is weak. The reference photograph stays fixed. We cap this final gain at **+1 stop (2× in linear RGB)**. With the same weights and support, allowing +2 stops increased mean foreground depth error by 2.50 mm on three fresh reconstruction seeds. [Fixed-weight experiment](shadow_cap/report.md)

## Results

We compared the model with two GC-ILA variants, which align rendered colors during 3DGS training. The benchmark used six previously surveyed DTU objects, 12 training views, three held-out views and six paired seeds per object, totaling 108 reconstructions. Independent structured-light scans supplied the depth reference.

| Method | Full-scan depth MAE ↓ | Foreground depth MAE ↓ | Foreground premature opacity ↓ | Held-out PSNR ↑ |
|---|---:|---:|---:|---:|
| Our capped model | **43.25 mm** | **27.69 mm** | 0.1975 | **19.19 dB** |
| Foreground-fit GC-ILA | 47.26 mm | 30.98 mm | 0.1914 | 18.41 dB |
| Broad-fit GC-ILA | 43.80 mm | 29.56 mm | **0.1820** | 17.41 dB |

Against foreground-fit GC-ILA, our model reduced foreground depth error by **3.30 mm** on average. Four of six objects improved (one-sided sign test, *p* = 0.344). Omitting the most influential object, scan 105, reduced the mean gain to **0.51 mm**. Both GC-ILA variants placed less opacity at least 20 mm in front of the measured foreground surfaces. [Benchmark and per-object results](gc_benchmark/report.md)

## Future work

1. **Test transfer before changing the network.** Freeze the +1-stop model and compare it with raw mixed-light photos and both GC-ILA variants on untouched objects. Pair reconstruction seeds and repeat identical inputs to measure how much depth and opacity vary between runs.
2. **Test selective shadow brightening.** Allow gains above +1 stop only where multiple matched input views agree that a region is underlit. Compare against the fixed cap and require a foreground depth gain that preserves the opacity safeguard. The earlier image audit found that extra gain helped recoverably darkened pixels and increased color error elsewhere. [Shadow-region evidence](shadow_cap/input_effects.md)
