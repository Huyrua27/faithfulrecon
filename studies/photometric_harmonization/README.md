# Photometric harmonization for sparse-view 3D Gaussian Splatting

Does correcting inconsistent lighting in the training photographs improve the geometry of a reconstruction? This companion study to FaithfulRecon uses independent DTU structured-light scans to measure depth, valid coverage and opacity accumulated in front of the physical surface. The final model changes the input images and uses a standard 3DGS trainer.

## Findings

On six previously surveyed DTU objects, our model improved held-out PSNR and SSIM over fixed-reference CHROMA on every object. Depth favored our model on four objects, with the mean foreground advantage reversing between seed triplets. CHROMA yielded less foreground opacity before the scanned surface on five objects. Neither the CHROMA comparison nor the GC-ILA benchmark established a consistent geometry advantage.

| Input correction or comparator | Full-scan depth MAE ↓ | Foreground depth MAE ↓ | Premature foreground opacity ↓ | Held-out PSNR ↑ |
|---|---:|---:|---:|---:|
| Ours, fixed +1-stop cap | 43.25 mm | 27.69 mm | 0.1975 | 19.19 dB |
| CHROMA, fixed reference | 45.71 mm | 31.07 mm | 0.1625 | 18.57 dB |
| GC-ILA, foreground fit | 47.26 mm | 30.98 mm | 0.1914 | 18.41 dB |
| GC-ILA, broad fit | 43.80 mm | 29.56 mm | 0.1820 | 17.41 dB |

Each method used the same six objects, six paired reconstruction seeds and three held-out views per object. The capped-model runs appear in both benchmarks and count once. The opacity endpoint measures estimated opacity at least 20 mm in front of a scanned foreground surface. [CHROMA protocol and results](outputs/published_comparison/report.md) · [GC-ILA definitions and paired results](outputs/gc_benchmark/report.md)

## Read and reproduce

- [Original research specification](outputs/shadow_cap/3dgs_photometric_harmonization_research_plan.md) and [initial geometry decision](outputs/network_decision/decision_report.md). The classical correction missed the original geometry criterion and the subsequent network studies were exploratory.
- [Concise method report (PDF)](outputs/photometric_harmonization_summary.pdf) and [published-method comparison (PDF)](outputs/published_comparison/published_method_comparison.pdf).
- [Interactive visualizer of the earlier prototype](visualization/correspondence-guided-correction.html). Download the HTML and open it locally to walk through how matched points support the correction.
- [Run the final model on 12 example views](tools/CAPPED_EXAMPLE.md). This CPU example downloads 3.5 MB and writes the corrected photographs.
- [Reproduction guide](REPRODUCING.md), [pilot code and environment](outputs/research/README.md), [experiment drivers](scripts/) and [downloadable checkpoints and reconstruction evidence](https://github.com/Huyrua27/faithfulrecon/releases/tag/photometric-harmonization-v1).
- [Public evidence manifest](assets-manifest.json) records asset names, sizes, SHA-256 digests and changes to the public copies of historical archives. Large checkpoints, arrays and reconstruction evidence are release downloads. Historical receipts describe the study as executed. The public guide gives the commands for this distribution. [Archive audit](public_archive_check.json)

## Experiment record

| Question | Protocol or result |
|---|---|
| Can photometry and physical depth be measured independently? | [Classical pilot](outputs/DTU_pilot_report.md) · [seed replication](outputs/seed_replication/seed_replication_report.md) |
| Which effects held across objects before introducing a learned correction? | [Four-scene decision and exploratory exception](outputs/teammate_extension/report.md) · [method comparison](outputs/method_comparison/) |
| What did the network learn? | [Design](outputs/network_design/design.md) · [selective model](outputs/selective_model/report.md) · [7×7 and 10×10 grids](outputs/grid_replication/report.md) · [target-grid experiment](outputs/target_grid/report.md) |
| Did the result transfer to additional objects? | [Expansion data](outputs/scene_expansion/DATA.md) · [six-object protocol and results](outputs/expanded_preprocessing/report.md) · [tone guides](outputs/tone_guides/protocol.md) · [tone residuals](outputs/tone_residual/report.md) |
| How did shadow brightening affect geometry? | [Fresh split](outputs/fresh_scene_staging/SPLIT.md) · [curve and direct gain](outputs/shadow_brightening/report.md) · [fixed-weight gain cap](outputs/shadow_cap/report.md) |
| How does the method compare with other approaches? | [GC-ILA audit](outputs/gc_ila/report.md) · [six-seed GC-ILA benchmark](outputs/gc_benchmark/report.md) · [CHROMA and related work](outputs/published_comparison/report.md) |

The final correction predicts a 5×5 scalar gain grid for each photograph over a frozen first-stage correction. It interpolates the grid to image resolution, uses cross-view correspondence support to weight the change and caps the residual gain at 2× the frozen first-stage output in linear RGB. The observed reference view stays fixed. [Gain-cap implementation](scripts/shadow_cap_inputs.py) · [Controlled comparison](outputs/shadow_cap/protocol.md)

DTU is citeware. Please cite Rasmus Jensen, Anders Dahl, George Vogiatzis, Engin Tola and Henrik Aanæs, *Large Scale Multi-view Stereopsis Evaluation*, CVPR 2014. [DTU dataset](https://roboimagedata.compute.dtu.dk/?page_id=36) · [Third-party notices](third_party_notices/)
