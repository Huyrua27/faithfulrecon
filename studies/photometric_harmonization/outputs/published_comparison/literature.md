# Six published approaches to inconsistent lighting

**CHROMA is the closest comparison for preprocessing. GS-I³ is the closest comparison for the intended geometry outcome.** CHROMA predicts corrections to the training photographs before reconstruction. GS-I³ optimizes a surface model and scores its recovered mesh against measured DTU geometry. Our benchmark asks whether bounded corrections to 12 physically mixed-light input views improve scan-referenced depth and premature opacity in vanilla 3D Gaussian Splatting (3DGS). Each result below uses its authors' own data and baseline. [Our benchmark protocol](../gc_benchmark/protocol.md)

### CHROMA — Shin et al., ICLR 2026

A multiview transformer predicts a grid of local RGB affine transforms for each photograph. The grid varies over image position and intensity, and the reference view supplies the target appearance. This makes CHROMA a direct input-level competitor to our correspondence-supported 5×5 scalar residual over a corrected base. The authors trained with synthetic camera-processing variations on DL3DV and unpaired real variations on WildRGB-D. On held-out DL3DV scenes with simulated camera variations, Table 1 reports **21.43 to 25.26 dB** in ordinary novel-view PSNR when vanilla 3DGS receives CHROMA-corrected inputs. After separately fitting a global per-channel color correction at evaluation, PSNR goes from 26.25 to 27.28 dB. These are image measurements. The local benchmark evaluates whether a similar gain extends to physical depth and free-space opacity. [ICLR paper, Table 1](https://proceedings.iclr.cc/paper_files/paper/2026/file/92f6e26483236ba4993c72c20712a37c-Paper-Conference.pdf) · [Authors' code and training data](https://github.com/jsshin98/CHROMA)

### GS-I³ — Wang et al., ICASSP 2026

The model combines learned illumination adjustment with surface-normal constraints inside reconstruction. On 15 DTU objects with synthetic brightness, contrast and gamma perturbations, Table I reports **0.97 cm mean mesh Chamfer distance** for GS-I³, **1.76 cm** for PGSR and **1.17 cm** for histogram preprocessing followed by PGSR. All six of our object IDs occur in that table. Their images receive synthetic perturbations, and their metric compares reconstructed surfaces to the reference scan. Our depth metric measures error along held-out camera rays under real captured light changes. Shared object IDs alone cannot support a numerical ranking. [Authors' Table I and experimental setup](https://arxiv.org/html/2503.12335v3#S4.T1) · [Conference publication](https://doi.org/10.1109/ICASSP55912.2026.11464314)

### Generative Multiview Relighting — Alzayer et al., CVPR 2025

This method jointly relights a posed image collection to a reference illumination with a diffusion model, then fits a modified NeRF with per-view shading embeddings. It targets strong lighting changes and shiny objects. On 18 real NAVI scenes with at least 64 frames, Table 2 reports **25.55 dB PSNR, 0.929 SSIM and 0.060 LPIPS**, versus **24.01 dB, 0.918 and 0.079** for NeROIC. The scores measure novel views under the target illumination and reflect both relighting and the authors' reconstruction model. Our sparse-view result concerns vanilla 3DGS after bounded color correction. [CVPR paper, Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Alzayer_Generative_Multiview_Relighting_for_3D_Reconstruction_under_Extreme_Illumination_Variation_CVPR_2025_paper.pdf)

### Lighting Transfer Across Multiple Views — Zhang, Laffont and Sim, 2017

The authors estimate local color transforms from corresponding patches identified by multiview stereo and propagate them with edge-aware weighting. This establishes prior work for correspondence-guided local lighting correction and for combining multiple reference views. Their synthetic St. Basil experiment used three viewpoints and 30 lighting conditions. Figure 6 compares a corrected photograph with a ground-truth rendering and shows smaller image residuals using two target views than using one in the illustrated example. Our work tests downstream geometry after learning a bounded correction field. [Computational Visual Media paper, Section 4.2 and Figure 6](https://link.springer.com/content/pdf/10.1007/s41095-017-0085-5.pdf)

### Gaussian-DK — Ye et al., Computer Graphics Forum 2024

Gaussian-DK models camera response using exposure metadata and changes optimization to suppress near-camera floaters. Its 12-scene benchmark uses iPhone photographs under static dark lighting with automatic exposure. The authors report an average **6.4 dB PSNR improvement over vanilla 3DGS**. This establishes evidence for handling camera-induced inconsistency in low light. The reported gain is a rendering metric, while our 20 mm premature-opacity measurement uses independent scan geometry. [Author manuscript, Sections 4.1–4.3 and Table 1](https://arxiv.org/html/2408.09130) · [Journal publication](https://doi.org/10.1111/cgf.15213)

### ExposureGS — Qiao et al., Knowledge-Based Systems 2026

ExposureGS studies sparse-view underexposure, overexposure and multiple exposures by separating illumination and content components within the Gaussians, guided by color and depth priors. The publisher's description establishes a related sparse-view task. The present benchmark concerns physically different light sources as well as differences in observed brightness. We did not run ExposureGS on our captured-light split. [Publisher paper](https://www.sciencedirect.com/science/article/pii/S095070512600657X)

The paired comparison with CHROMA under the same reconstruction recipe evaluates the whole capped pipeline against a pretrained harmonizer. Attributing any difference to correspondence guidance itself requires a separate ablation with the same model capacity.
