# Does the second stop of shadow brightening improve geometry?

**Keep the existing curve as the reference method.** Giving the same trained model a second stop of brightening produced a small full-scan depth gain and a larger foreground loss on fresh reconstruction seeds. Only scan 118 passed the prespecified depth, opacity and coverage checks on both measured regions. The study required four of six objects to pass and both scene-level sign tests to reach 0.05.

## The intervention

The earlier one- and two-stop heads had been fitted separately. Here both exports use the same learned weights, 5×5 fields, soft support mask, frozen base, anchor and gamut limit. The full arm permits up to 4× brightening in linear RGB. The capped arm clips the **realized** multiplier at 2×. Replaying the model reproduced all 72 original full-range images byte for byte. Of 5,068,800 non-anchor pixel locations, 150,873 (2.98%) changed after 8-bit encoding. The differences ranged from 0.17% of locations on scan 122 to 10.02% on scan 114. [Input audit and definitions](input_effects.md)

The experiment used the same six DTU objects, 12 training cameras, lighting assignments, 320×240 resolution, fixed poses, canonical-training-photo-assisted initialization, and 6,000-step vanilla 3DGS recipe on one RTX 4060 Laptop GPU. Cameras 12, 19 and 28 supplied held-out views with independent structured-light depth. Seeds 3–5 were fresh on these objects. Seeds 0–2 supplied a separate replication. The correction model was frozen throughout. [Locked protocol](protocol.md)

## What the primary comparison showed

| Fresh-seed endpoint | Full range | +1-stop cap | Objects favoring full | One-sided sign p |
|---|---:|---:|---:|---:|
| Full-scan depth MAE, mm | 38.91 | 39.69 | 5/6 | 0.1094 |
| Foreground depth MAE, mm | 27.14 | 24.64 | 4/6 | 0.3438 |

On the foreground, the full model gained 9.81 mm on scan 118 and lost 24.28 mm on scan 105. Two of the four gains were below 0.30 mm. Full range also increased premature foreground opacity by 0.0173 on average. The depth difference was 2.51 mm in favor of the cap when both arms were scored on exactly the same valid foreground rays.

The original three seeds favored full range on average by 3.41 mm on foreground. Across all six seeds that advantage shrank to 0.45 mm, with 0.0088 more premature foreground opacity. On the earlier fixed subset of repeatedly darkened surfaces, the original seeds favored full range by 3.15 mm and the fresh seeds favored the cap by 3.59 mm. The pooled six-seed comparison is descriptive; the decision rule was applied to the fresh seeds. [Geometry results](geometry_report.md) · [Per-object gains and safeguards](scene_comparisons.csv)

![Fraction of pixels changed and paired depth gains on each object](paired_depth.png)

## Did the extra gain help where it was applied?

Independent physical scan geometry identified 105,199 foreground rays whose visible projections reached a changed pixel in at least one training camera. That was 23.8% of the 442,713 foreground rays visible to a non-anchor camera. A surface can be seen in many input photos, so this fraction uses a different denominator from the 2.98% image change. The masks were frozen before reconstruction scores were read.

On these surfaces, full range **increased** fresh-seed depth MAE by 3.69 mm and premature opacity by 0.0312. On the visible complement the corresponding increases were 3.56 mm and 0.0181. Restricting to surfaces changed in at least two views gave a 0.84 mm depth increase across the five eligible objects. Scan 122 had no qualifying rays on that stricter definition. These comparisons are descriptive because Gaussian updates can affect other rays. [Surface protocol](cap_surface_protocol.md) · [Footprint counts, overlaps and per-object depth](cap_surface_results.md)

The input photos tell a more specific story. Where the gain exceeded 2× and the canonical photo confirmed recoverable darkening, the extra stop reduced sRGB RMSE from 0.1120 to 0.1041. On other pixels receiving that much gain, it raised RMSE from 0.1356 to 0.1481. Whole-frame RMSE changed only from 0.10503 to 0.10483 and saturation rose from 0.481% to 0.540%. The canonical images defined these diagnostic groups during scoring. A deployable rule must identify supported shadows from the observed views. [Per-region image scores](input_effects_summary.csv)

## What replicated against the existing curve?

| Training inputs, fresh seeds 3–5 | Full-scan MAE (mm) ↓ | Foreground MAE (mm) ↓ | Foreground premature opacity ↓ | Held-out PSNR (dB) ↑ | Held-out SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| Existing curve | 46.28 | 32.79 | 0.2062 | 19.17 | 0.6721 |
| Same two-stop model capped at +1 stop | 39.69 | **24.64** | **0.1858** | **19.22** | **0.6732** |
| Same model at full range | **38.91** | 27.14 | 0.2031 | 19.08 | 0.6715 |

The full model's average foreground advantage over the existing curve was similar on the original and fresh seeds (5.51 and 5.65 mm). **Every object's foreground comparison changed direction between the two sets of seeds.** Scan 105 went from a 46.68 mm advantage to a 20.20 mm disadvantage. Scan 110 went from an 11.28 mm disadvantage to an 11.64 mm advantage. A similar average across cohorts therefore gives little guidance about which objects benefit. [Matched controls and all six reversals](control_report.md) · [Three-method metrics](fresh_method_overview.csv)

A descriptive comparison added after the primary analysis also makes the capped model worth independent validation. On fresh seeds, the cap had lower full-scan error than the curve on 6/6 objects and lower foreground error on 5/6. On the original seeds each count was 2/6. This comparison was outside the prospective hypothesis test. [Paired capped-versus-curve results](exploratory_cap_vs_curve.csv)

## How much did identical runs vary?

On scan 105 the mean absolute difference in foreground MAE between duplicate full-range launches was **35.08 mm** over three same-seed pairs. Scan 122 gave **6.37 mm**. The corresponding mean absolute cap-versus-full differences were 42.74 and 3.54 mm. The largest repeat difference was 101.99 mm on scan 105, seed 4. At held-out camera 12, foreground MAE changed from 216.63 to 14.57 mm with 100% valid foreground depth in both launches. The recorded random seed, training images, initialization and training options were identical. The particular source of numerical divergence remains unresolved. Results from these two deliberately selected objects are a repeatability diagnostic. [Camera measurements](control_geometry_by_camera.csv) · [Per-seed control differences](same_input_trained_again_vs_cap.csv)

## Research decision and scope

Keep the existing curve as a baseline and take the capped direct-gain model forward as a candidate. The earlier six-object win over raw images applied to the entire fitted preprocessing model. The fixed-weight test gives insufficient evidence to attribute that win to brightening beyond +1 stop. Before fitting another head, repeat the capped-versus-curve comparison on untouched objects, with identical-input repeats for both arms. Include raw mixed light if the next claim concerns benefit over using the original photos. Any later experiment that selectively permits a second stop should make that decision using only observed input views.

This study used one lighting schedule and camera subset, previously surveyed objects and a shared initialization derived from canonical training photos. Scan 110 is reflective and scan 114 is glossy. The measured endpoints are rendered depth and premature opacity on observed scan rays. The experiment supplies no new scene-generalization test, surface-mesh score or primitive-level floater classification.

All 78 planned new reconstruction jobs finished. The experiment used 18 archived full-range and 18 archived curved reconstructions for matched historical comparisons. Two independent scoring implementations reproduced the 24 fresh per-arm, object and region depth means exactly. The evidence package preserves the inputs, 114 reconstruction checkpoints and held-out maps, per-camera tables, provenance and replay commands. [Independent verification](independent_check.json) · [Reproduction instructions](reproduce.md) · [Evidence archive](shadow_cap_evidence.zip)
