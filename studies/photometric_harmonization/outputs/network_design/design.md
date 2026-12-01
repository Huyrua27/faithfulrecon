# Network design for correspondence-guided photometric correction

## Research question

Can a network recognize where a proposed photometric correction is supported by multiple views, and preserve measured geometry by reducing the correction elsewhere? The original plan supplies the architecture outline: jointly calibrate the training images, align neighboring observations through frozen dense correspondences, estimate bounded local color transforms, export corrected images, then train vanilla 3DGS. This design tests one narrower hypothesis inside that outline. It is a proposal for an experiment. Its performance has yet to be measured.

The previous 9,411-parameter CNN already saw signed and absolute correspondence residuals. It pooled the observations from all edges into a 15×20 grid and predicted an additive residual on a 5×5 classical field. It applied the full classical global gain on every connected view. Across scans 63 and 83, it improved full-scan depth MAE from 95.44 to 90.66 mm versus raw, while object MAE rose from 32.32 to 34.24 mm. The two GC-ILA variants also changed rank across scenes when background participation changed. Those results motivate testing when to trust each correction. They do not establish why either method failed. [Prototype](../teammate_extension/prototype/README.md) · [Comparison](../method_comparison/transfer_by_scene.csv)

## Proposed forward pass

1. Use the existing calibrated overlap graph, frozen RoMa v2 cache, and verified training-view matches. Fix view 18 as the observed reference for the current DTU split. The reference supplies its own RGB only. Reuse the anchored classical three-channel global log gains and quarter-strength classical local log-gain proposals. Both stages operate in linear RGB.
2. Keep observations separate by neighbor until aggregation. For each verified edge, sample the neighbor at its actual matched coordinates and compute signed RGB log residuals after global calibration. Bin into the existing 15×20 target grid with the existing confidence weights. Record mean signed residual, per-channel residual magnitude, support mass and valid fraction for each neighbor. A neighbor with no samples has zero weight. A match establishes a candidate common surface observation. It does not establish which lighting is correct.
3. Apply a shared two-layer pointwise encoder (16 hidden channels, ReLU) to each neighbor's binned observations. Pool the embeddings using confidence-weighted mean and variance over distinct neighbors. Concatenate the distinct-neighbor count, target RGB, target luminance-gradient magnitude, pooled support and local classical proposal. Include the observed anchor's warped residual and validity where a direct match exists. Indirectly connected views retain the global anchor constraint from the classical solver. The model consumes a variable number of neighbors and is invariant to their order.
4. A shared two-layer 3×3 CNN with 24 channels reads the aggregated map. A spatially pooled head gives one scalar global multiplier per view. A local head pooled to 5×5 gives one scalar multiplier per grid knot. Sigmoid outputs constrain both to [0, 1]. Multipliers are shared across RGB channels, preserving the channel ratios of each proposed log correction. Initialize the final head weights to zero and biases to −4, giving a starting multiplier of about 0.018. Raw RGB is the exact identity control. For the anchor and disconnected views, bypass processing and copy the original bytes.
5. Multiply the frozen global proposal by the global multiplier. Multiply each local proposal knot by its local multiplier and bilinearly interpolate the product. At output pixels, suppress the local term where the enclosing 15×20 observation cell contains zero usable matches. Use a bilinearly interpolated occupied-cell mask within supported cells to taper the correction near gaps. On channels with unrecoverable input saturation or near-black signal, bypass the local term and record the affected fraction, using the existing photometric fit cutoffs. Save pre-clamp overflow and final saturation separately. Apply a final clamp only for image export.

For an input pixel with linear RGB I, the proposed transform is

    Y = I × exp(global_multiplier × global_log_gain + support × interpolated_local_log_gain)

Here interpolated_local_log_gain already includes the local multiplier. Each classical stage retains its existing one-stop bound. The combined gain can reach two stops. Every output samples its own original pixel. Warping is confined to measuring neighbor evidence. Export the corrected RGB with the original camera and initialization files.

**Expressive limit.** This model can interpolate between identity and the supplied global and local corrections. It cannot reverse a wrong-sign proposal or create a shadow boundary finer than its support and grid permit. A more flexible residual head is a separate hypothesis. This restriction makes it possible to ask whether selective application alone is worth learning.

## Capacity test before training

Use paired canonical images on the four training objects to fit the best possible global and local multipliers within the proposed bounds using the same support map. Fit by canonical image loss. Compare this target-assisted diagnostic with raw, the full classical proposal and the earlier additive field. Report the residual on well-exposed supported pixels, lost-signal pixels, and clean images separately. If bounded attenuation gives no reproducible improvement over the better of raw and classical on mixed training objects, revisit the proposal before implementing the learned predictor. This is a capacity check for the chosen photometric loss. Its outcome cannot establish geometry benefit.

## Training and identification

Use scans 2, 4, 13 and 38 for fitting, 24 for validation, 63 and 83 as previously inspected transfer cases, and reserve 15 for a later blind evaluation. Start with the existing clean, exposure attenuation, mixed physical light, and swapped-light cases, sampled equally by object and condition. Use the same cameras, resolution, cases, 400-update budget and initial random seed as the preceding prototype for the first controlled comparison. Keep per-case and per-scene scores. Additional independent network seeds measure training variation if the first comparison advances.

Use paired canonical image error on non-anchor views, a low-weight robust cross-view residual on verified matches, a clean identity penalty and a gradient-detail term against the paired target. Normalize each term by its own valid support and handle empty masks explicitly. Reserve disjoint spatial match blocks for the cross-view diagnostic before solving the proposals or computing encoder inputs. Record all numeric loss weights and validation selection rules before training. A starting reference is the previous image/detail/pair weighting of 1/0.10/0.02. Clean drift, clipping and reduced contrast are diagnostics alongside image RMSE.

| Comparison | What it tests |
|---|---|
| Raw, frozen global only, full classical global + local | Benefit of either proposed transform without learned selection |
| One learned global and one learned local scalar shared by all pixels and scenes | Whether ordinary shrinkage explains the benefit |
| Same predictor with neighbor features zeroed, retaining identical support masks and parameter count | Value of the aligned neighbor evidence beyond target appearance and match availability |
| Full predictor, plus inference with neighbor order permuted | Selective correction and implementation invariance |
| Existing additive predictor, CHROMA, literal and foreground GC-ILA | Competitiveness against preprocessing and reconstruction-stage alternatives |

Use identical objectives and training budgets for the new scalar and learned ablations. The archived additive predictor is an external baseline for this comparison because its objective and feature construction differ. Where checkpoint selection changes, rerun a matched ablation before attributing a gain to architecture.

## Decision and deliverables

Select a checkpoint on scan 24 only. Prior to selection, define acceptable clean drift and clipping on training controls. Among acceptable checkpoints select the lowest equal-condition non-anchor image RMSE. Designate the untouched raw export as fallback if none qualifies. Freeze the selected weights before downstream evaluation. The transfer criterion remains the existing paired geometry rule under identical calibration, initialization, camera order policy, resolution, densification, 6,000 steps and seeds 0/1/2. Compare on foreground object rays and full scan-supported rays separately for both scenes. Each comparison requires ≥2 mm mean depth gain, positive gain in ≥2 seeds, ≤0.005 increase in mean premature opacity at 20 mm and ≤0.5 percentage points of coverage loss. Use raw as primary comparator, report the matched classical and shrinkage comparators, and require a gain over the neighbor-free ablation before attributing benefit to explicit correspondences. Do not interpret the two known transfer objects as a blind population-level result.

Record corrected images, both multiplier maps, neighbor count and disagreement, clipping, clean drift, match-cache IDs, checkpoint-selection history and paired geometry results. First evaluate the capacity check and constant shrinkage control. They can show whether the learned part is justified before committing compute to a more expressive architecture.
