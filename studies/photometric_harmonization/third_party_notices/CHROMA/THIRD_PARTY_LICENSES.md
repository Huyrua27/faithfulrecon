# Third-Party Licenses

This repository vendors or derives code from the following projects. The MIT
license in [LICENSE](LICENSE) applies only to the original CHROMA code; the
components below remain under their own licenses.

| Component | Location | Origin | License |
|---|---|---|---|
| AnySplat | `externals/AnySplat/` | [OpenRobotLab/AnySplat](https://github.com/OpenRobotLab/AnySplat) | MIT (see upstream) |
| VGGT | `models/BGTR_models/`, `models/heads/`, `models/layers/` (architecture derived) | [facebookresearch/vggt](https://github.com/facebookresearch/vggt) | VGGT license (Meta Platforms; see upstream) |
| DINO / DINOv2 | `models/layers/vision_transformer.py` and related layers | [facebookresearch/dino](https://github.com/facebookresearch/dino), [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 |
| CroCo | `externals/AnySplat/src/model/encoder/backbone/croco/` | [naver/croco](https://github.com/naver/croco) | CC BY-NC-SA 4.0 (non-commercial) |
| BilaRF (bilateral grid utilities) | `utils/bilateral_grids.py` (slicing/apply operations) | [yuehaowang/bilarf](https://github.com/yuehaowang/bilarf) | BSD-style (see upstream) |

Notes:

- `externals/AnySplat/` is a partial vendored copy (the `src/` tree) used only to load a
  frozen pretrained AnySplat model for the self-supervised rendering loss and
  the feed-forward reconstruction baseline. Upstream training configs and entry
  points are not included; please refer to the upstream repository for those.
- The CroCo backbone inside AnySplat is licensed for **non-commercial use**.
  If you need a commercial-use setup, remove the AnySplat/CroCo components
  (they are only required for the self-supervised training loss, not for
  CHROMA inference).
- Pretrained weights you download separately (DINO, VGG, AnySplat) are subject
  to their own licenses.
