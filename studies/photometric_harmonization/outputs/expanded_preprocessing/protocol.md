# Six-scene input-only harmonization experiment

Protocol fixed on November 28, 2026 before scoring candidate images or reconstructions on these objects.

## Cohort and hypotheses

Use the six DTU objects 37, 40, 55, 65, 69 and 97 in that order. They have independent scan data and IDR foreground silhouettes. These objects are disjoint from network training (2, 4, 13, 38), validation (24) and earlier development comparisons (1, 6, 63, 83). Keep reserved scan 15 unopened. This is a convenience sample from one capture rig.

The primary candidate is a 5×5 signed scalar local tone residual added to the frozen selective 5×5 predictor. Learn only its preprocessing head from the original training objects. Use the fixed recipe and checkpoint decision on validation 24 before evaluating new objects. Preserve camera 18 exactly. The two references are raw mixed-light photos and the frozen selective predictor. The matched secondary ablation removes explicit neighbor color features from the added head while retaining the frozen base's inputs. Run ablation geometry only on the first two objects. The four image arms will be scored on all six objects.

## Fixed reconstruction

Keep the existing 12 training cameras and mixed-light assignment, 320×240 input resolution, shared scene-specific canonical-photo-assisted sparse initialization, vanilla 3DGS trainer, settings and evaluation implementation. For each main arm train 6,000 steps using paired seeds 0, 1 and 2 on the same GPU type. Evaluate the same three held-out cameras (12, 19, 28) against independent scan-derived depth, using both all measured scan rays and the registered object silhouette. Planned total is 60 reconstructions. Hash inputs, reference, training checkpoints and evaluated maps. Canonical target images for the new objects are for scoring and the established shared initialization only. They cannot select model weights or enter image inference.

## Decision criteria

Reduce camera metrics equally within seed, then pair arms by seed within scene. A scene passes against one reference on one support if mean depth MAE decreases by at least 2 mm, at least two of three paired seeds improve, mean premature-opacity increase at 20 mm is at most 0.005, and coverage falls by at most 0.5 percentage points. A joint scene pass requires every condition on both supports against both references.

Call a general six-object benefit significant only if at least four scenes pass jointly and all four one-sided exact sign tests of scene-mean paired depth gains (two supports by two references) give p < 0.05. This is an intersection claim. Zero differences are excluded from each sign-test denominator. With six non-tied objects all six directions must agree for each test. Scenes are the units of inference. The three seeds and three camera views are repeated measurements. Report continuous differences and failures even if the joint claim fails. The two-scene ablation and comparisons of the frozen predictor with raw are descriptive.

Measure equal-weight non-anchor input RMSE in sRGB against same-camera canonical photos separately from geometry, and retain safety checks for clean drift and saturation. Record evidence of a negative or mixed result even when statistical power is limited. Do not choose a new method, scene subset or endpoint based on these results and present it as the primary test.
