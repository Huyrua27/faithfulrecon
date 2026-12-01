# Fresh-object test of shadow brightening

Locked November 29, 2026 before opening fresh-scene results. The previous six-object experiment motivated a change to the scalar transformation used for preprocessing.

## Split and arms

Use DTU scenes 105, 106, 110, 114, 118 and 122, the six remaining objects in the pinned mask source after excluding earlier development, training, validation, transfer and reserved objects. Select by availability and numeric ID. Keep scene 15 reserved. Retain the same 12 training cameras, lighting assignments, anchor 18 and three withheld cameras 12, 19 and 28. The new split changes objects and retains camera geometry to isolate transfer across objects.

1. **Raw** uses the original mixed-light photographs.
2. **Current** uses the previously selected signed 5×5 head and the published highlight-preserving curve. Its scalar log-gain input ranges from −1 to +1 stop.
3. **Direct one** uses a scalar direct linear-RGB multiplier from 0.5× to 2×. Limit the common multiplier by available RGB headroom to preserve channel ratios.
4. **Direct two** uses the same direct formula and raises the positive bound to 4×. Its negative bound stays at 0.5×. The learned weights can adapt in each arm. This tests which transformation works when trained with the same recipe.

Use the identical frozen selective base, correspondence inputs, spatial 5×5 grid, support map, dark bypass, anchor identity, supervision and selection criteria. Only the signed head is fitted for the two direct arms. Use the old training scenes 2, 4, 13 and 38 and validation scene 24. Lock the weights before scoring any transfer targets. Clean-image validation RMSE must be ≤0.01 and clean saturation increase ≤0.005. Track actual activation of the new brightening range. Export normal RGB inputs and preserve every pixel shared with the frozen base outside the support of the head.

## Geometry and decisions

On each object run four arms at 6,000 iterations and paired seeds 0, 1 and 2 on the same local GPU, totaling 72 reconstructions. Use the previous vanilla Graphdeco trainer and renderer, the same scene-specific canonical-training-photo-assisted initialization, intrinsics, poses, 320×240 resolution, camera subset and densification schedule across arms. Use each object's physical structured-light scan and registered silhouette. The correction model must not see held-out cameras or hidden same-camera target photographs at inference.

Reduce the three held-out cameras equally within each seed, then pair arms by seed and reduce equally across objects. Report the curve contrast (direct one versus current), the brightening-range contrast (direct two versus direct one), and direct two versus each of raw and current. For a per-object, per-support pass require at least 2 mm mean depth MAE gain, at least two positive seed differences, a mean premature-opacity increase at 20 mm ≤0.005 and a coverage loss ≤0.5 percentage points. Report both full-scan and foreground results, with shared-valid-ray sensitivity.

Claim general two-stop geometry benefit only if at least four of the same six objects pass all guards on both supports against all three references (raw, current and direct one) and all six one-sided exact scene sign tests yield p < 0.05. This is an intersection claim; exclude exact zero differences from sign denominators. Report continuous effects and the component comparisons even when the claim fails. Auxiliary input-photo metrics, gain-use and clipping diagnostics and held-out RGB scores are descriptive. Retain all six objects irrespective of material, geometry or observed performance.
