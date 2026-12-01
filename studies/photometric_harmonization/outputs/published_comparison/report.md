# Our input correction versus CHROMA

**Our capped model produced better held-out RGB on all six objects and lower foreground depth error on four. CHROMA produced less premature foreground opacity on five.** The matched benchmark supports an appearance improvement on these objects. The geometry advantage varied with reconstruction seed.

We ran the authors' released CHROMA model on the same six DTU objects as our capped input-correction model. Both saw the same 12 mixed-light photos with camera 18 fixed as the appearance reference. We used the same poses, canonical-training-photo-assisted initialization, 6,000-step vanilla 3DGS trainer and six paired seeds. Three held-out cameras supplied RGB and structured-light depth. These objects had already informed our model selection. [CHROMA release](https://github.com/jsshin98/CHROMA) · [Matched protocol](protocol.md)

| Inputs to vanilla 3DGS | Full-scan MAE ↓ | Foreground MAE ↓ | Foreground opacity ↓ | PSNR ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| Our capped model | **43.25 mm** | **27.69 mm** | 0.1975 | **19.19 dB** | **0.672** |
| Fixed-reference CHROMA | 45.71 mm | 31.07 mm | **0.1625** | 18.57 dB | 0.646 |

Our mean depth gains were **2.46 mm** on the full scan and **3.38 mm** on the foreground. Each endpoint favored us on 4/6 objects (one-sided sign test, *p* = 0.344). Foreground MAE favored CHROMA by 3.33 mm on seeds 0–2 and our model by 10.09 mm on seeds 3–5. No object passed both depth and opacity/coverage checks in both triplets. Premature opacity measures accumulated opacity at least 20 mm in front of a scanned surface. [Paired results](contrasts.csv) · [Independent check](independent_check.json)

![CHROMA depth error minus our depth error by DTU object](paired_chroma.png)

Positive bars favor our model. CHROMA had lower depth error on both supports for scans 110 and 122. In the earlier comparison with our team's two GC-ILA variants, our model also had lower average depth error and higher premature opacity. [GC-ILA benchmark](../gc_benchmark/report.md)

![Raw input, our correction, CHROMA and canonical photograph for scan 105, camera 7](input_example.png)

Scan 105, camera 7 is the same example selected in our earlier shadow study. Our correction brightens part of the chest but leaves rectangular brightness transitions. Across all non-anchor inputs, same-camera target RMSE averaged **0.1046** for ours and **0.1171** for CHROMA. [Input measurements](input_by_scene.csv)

<!-- page -->

# What the published methods demonstrate

These are the authors' results under their own acquisition and evaluation protocols. Page 1 reports our matched experiment.

### CHROMA · Shin et al., ICLR 2026

CHROMA predicts local RGB affine transforms from multiview images. On DL3DV with simulated camera processing, it raised vanilla 3DGS novel-view PSNR from **21.43 to 25.26 dB**. Our final correction uses a 5×5 scalar gain field weighted by correspondence support. Both methods can feed the same 3DGS trainer. [Paper, Table 1](https://arxiv.org/html/2507.15748v3#S4.T1)

### GS-I³ · Wang et al., ICASSP 2026

GS-I³ adds illumination adjustment and surface-normal supervision to reconstruction. On 15 synthetically perturbed DTU objects, including our six, it reported **0.97 cm mean mesh Chamfer**, versus 1.76 cm for PGSR and 1.17 cm for histogram matching plus PGSR. Chamfer measures distance between surfaces. Our depth error is measured along held-out camera rays. [Paper, Table I](https://arxiv.org/html/2503.12335v3#S4.T1)

### Generative Multiview Relighting · Alzayer et al., CVPR 2025

The authors jointly relight photographs using diffusion, then fit a NeRF with shading embeddings. On 18 real NAVI objects, the full pipeline reached **25.55 dB PSNR and 0.929 SSIM**, versus 24.01 dB and 0.918 for NeROIC. These scores measure rendered appearance under extreme lighting changes. [Paper, Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Alzayer_Generative_Multiview_Relighting_for_3D_Reconstruction_under_Extreme_Illumination_Variation_CVPR_2025_paper.pdf)

### Lighting transfer through local color transforms · Zhang et al., 2017

This method matched patches with multiview stereo and propagated local color transforms along image edges. Its experiments demonstrated shadow transfer, including comparison with a known target rendering. Correspondence-guided local lighting correction therefore has clear prior art. [Paper, Section 4 and Figure 6](https://link.springer.com/article/10.1007/s41095-017-0085-5)

### Gaussian-DK · Ye et al., Computer Graphics Forum 2024

Gaussian-DK models camera response and changes optimization to suppress near-camera floaters. Across 12 dark iPhone scenes with varying exposure, the authors reported **6.4 dB higher mean PSNR than vanilla 3DGS**. Their floater evidence is visual. We measure opacity ahead of an independently scanned surface. [Paper, Section 5](https://arxiv.org/html/2408.09130v1#S5)

### ExposureGS · Qiao et al., Knowledge-Based Systems 2026

ExposureGS also targets sparse views. It separates illumination from content within the Gaussians and uses color and depth priors to correct exposure. A common test would vary exposure separately from physical light direction. [Publisher's description](https://www.sciencedirect.com/science/article/pii/S095070512600657X)

## What our study adds

Our study measures how bounded input correction changes depth and premature opacity with a fixed reconstruction backend. The CHROMA comparison tests the complete preprocessing pipeline. Attributing a gain to correspondences requires a capacity-matched ablation on untouched scenes. Comparing with GS-I³ requires common lighting conditions, surface extraction and mesh scoring.
