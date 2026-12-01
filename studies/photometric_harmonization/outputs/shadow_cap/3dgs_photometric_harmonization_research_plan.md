# Geometry-First Photometric Harmonization for Sparse-View 3D Gaussian Splatting

**Research and implementation brief for Codex**  
**Status:** Proposal; no experimental results or verified novelty claims yet.  
**Priority:** Establish controlled experiments and trustworthy geometry evaluation before developing a learned correction model.

## 1. Research motivation

Conventional 3D Gaussian Splatting (3DGS) reconstructs a static scene by optimizing Gaussians against multi-view RGB observations. It is most effective when the observations provide sufficient coverage, overlap, parallax, and reliable camera poses, and when appearance is compatible with a stationary, potentially view-dependent radiance field.

Two factors of particular interest are:

1. **Sparse viewpoints:** insufficient geometric constraints can result in ambiguous or incorrect reconstructed geometry.
2. **Inconsistent photometrics:** auto-exposure, auto white balance, and changes in environmental illumination can create conflicting observations of the same physical surface.

A reconstruction optimizer may absorb these conflicting observations into Gaussian colors, spherical harmonics, opacity, position, scale, or densification. One possible consequence is spurious Gaussian geometry in empty space (floaters). Photometric inconsistency is neither the sole cause of floaters nor a guarantee that floaters occur.

The central idea is to resolve photometric inconsistency **at the input-image level**, rather than changing the 3DGS training process. In addition, use dense feature correspondences between held-out real photographs to independently assess reconstructed geometry and automatically localize potential floaters.

### Research questions

- RQ1: How much do exposure, white balance, and environmental illumination changes degrade 3DGS geometry and increase free-space opacity, individually and in combination?
- RQ2: Can explicit, confidence-aware dense correspondences guide a geometry-preserving photometric correction method that improves downstream reconstruction without modifying 3DGS?
- RQ3: Does the benefit of correction increase as viewpoint coverage becomes sparser?
- RQ4: Can held-out correspondence-based geometric verification and Gaussian contribution analysis reliably detect floaters without manual inspection?

### Working hypotheses (to test, not assume)

- H1: Increasing photometric inconsistency increases geometric errors and/or free-space opacity at fixed camera poses, initialization, view subset, and training settings.
- H2: Joint multi-view correction is more effective than independent single-image enhancement or sequential pairwise correction.
- H3: Explicit dense correspondence guidance provides measurable geometric benefit beyond global color correction and learned multi-view harmonization baselines.
- H4: A hierarchical global-plus-local photometric correction improves environmental-illumination cases without unnecessarily changing scene texture.
- H5: Correspondence-based pseudo-reference depth and free-space opacity measurements agree with independent physical reference geometry sufficiently well to support automated artifact assessment.

## 2. Scope and exclusions

### Included

- Static scenes and objects, approximately diffuse/Lambertian opaque surfaces.
- Camera-induced inconsistencies: auto-exposure, auto white balance, and associated tone/color response where appropriate.
- Environmental illumination changes: changes in light intensity, color, direction, and recoverable cast shadows.
- Sparse and more densely sampled calibrated viewpoints.
- Reconstruction-independent preprocessing; vanilla 3DGS remains the primary downstream reconstruction model.
- Geometry and floater evaluation in addition to ordinary novel-view rendering metrics.

### Excluded from the primary study

- Reflective/specular materials, mirrors, transparency, refraction, and complex view-dependent BRDF effects. Select suitable scenes or mask affected regions and document exclusions.
- Moving objects, changing geometry, and transient occluders.
- Deliberate generation of new texture or geometric content.
- Severe clipping, saturation, or darkness that destroys the underlying signal: record these as failure/stress cases rather than assuming they can be corrected by color transforms.
- Changes to 3DGS loss, densification, or pruning in the proposed preprocessing method. Existing reconstruction-stage methods can be comparison baselines.
- Improving SfM camera estimation as the primary experiment. A later end-to-end experiment may investigate it separately.

## 3. Related work and novelty constraints

Do not claim that correspondence-based color correction, multi-view appearance harmonization, relighting before reconstruction, or geometric evaluation of illumination-robust 3DGS is new in isolation.

The following are starting points from the prior literature discussion. Before implementation, verify the exact bibliographic details, official repositories, licenses, model weights, and relevant experimental protocols. These links are research pointers, not a freshly verified exhaustive novelty review.

| Work | Relevance | Reference |
|---|---|---|
| CHROMA: Consistent Harmonization of Multi-View Appearance via Bilateral Grid Prediction | Closest learned multi-view appearance preprocessing baseline; reference conditioning and spatially adaptive transformations. | https://arxiv.org/abs/2507.15748 ; https://github.com/jsshin98/CHROMA |
| Lighting Transfer Across Multiple Views Through Local Color Transforms (2017) | Sparse geometric correspondences, local color transformations and propagation; strong classical overlap. | https://link.springer.com/article/10.1007/s41095-017-0085-5 |
| Non-Rigid Dense Correspondence with Applications for Image Enhancement (2011) | Dense correspondence-based image enhancement and color transfer. | https://pages.cs.huji.ac.il/danix-lab/cglab/projects/nrdc/ |
| Optimizing Color Consistency in Photo Collections (2013) | Globally consistent correction across partially overlapping views. | https://pages.cs.huji.ac.il/danix-lab/cglab/projects/color-consistency/ |
| Efficient Global Color Correction for Large-scale Multiple-view Images (2021) | Nonlinear correction using observations of common SfM points. | https://doi.org/10.1016/j.isprsjprs.2020.12.011 |
| openMVG color harmonization | Practical classical baseline for global gain/offset optimization. | https://openmvg.readthedocs.io/en/latest/software/colorHarmonization/color/ |
| Generative Multiview Relighting for 3D Reconstruction under Extreme Illumination Variation (2025) | Relight before reconstruction; establishes the broader two-stage idea. | https://arxiv.org/abs/2412.15211 |
| Gaussian in the Dark / Gaussian-DK (2024) | Photometric inconsistency and floaters; reconstruction-stage compensation. | https://arxiv.org/abs/2408.09130 |
| GS-3I: Gaussian Splatting for Surface Reconstruction from Illumination-Inconsistent Images | Geometry-oriented competing reconstruction method; reported Chamfer evaluation. | https://arxiv.org/abs/2503.12335 ; https://github.com/TFwang-9527/GS-3I |
| Bilateral Guided Radiance Field Processing | Learn per-view photometric transformations within reconstruction. | https://bilarfpro.github.io/ |
| SPARF (CVPR 2023) | Dense correspondences and rendered-depth reprojection as training supervision; similar mathematics to proposed held-out evaluator. | https://arxiv.org/abs/2211.11738 |
| RoMa / RoMa v2 | Robust pretrained dense feature matching; compare rather than assume v2 is better under illumination changes. | https://github.com/Parskatt/RoMa ; https://github.com/Parskatt/RoMaV2 ; https://arxiv.org/abs/2511.15706 |
| TIDI-GS | Candidate related work on floater detection/pruning; verify applicability. | https://arxiv.org/abs/2601.09291 |
| MCSplat | Candidate related work on photometric/geometric consistency in feed-forward Gaussian Splatting; verify publication and method details. | https://arxiv.org/abs/2610.25345 |

**Potential differentiator, not a confirmed novelty claim:** a reconstruction-independent, explicit dense-correspondence-conditioned photometric normalization method designed and evaluated for geometry preservation, together with a separately validated held-out floater evaluation protocol. A replacement of an existing attention module with RoMa alone is not a sufficient novelty argument.

## 4. System overview

```mermaid
flowchart TD
    A[Inconsistent training RGB views] --> B[Frozen dense matcher]
    B --> C[Verified multi-view correspondence graph]
    A --> D[Global photometric calibration]
    C --> D
    D --> E[Warped neighbors and residual maps]
    C --> E
    E --> F[Local correction field estimator]
    D --> F
    F --> G[Canonical training images]
    G --> H[Unmodified 3DGS training]
    H --> I[Render held-out RGB and depth]
    J[Real held-out views and calibrated cameras] --> K[Independent matching and triangulation]
    K --> L[Reference depth and free-space constraints]
    I --> M[Geometry and floater evaluation]
    L --> M
    H --> M
    N[Independent scan or mesh when available] --> M
```

The preprocessing pipeline must not depend on a trained 3DGS scene. It may use calibrated camera poses, frozen matching models, and sparse SfM geometry where available. The evaluation pipeline is independent of the correction model and uses fixed held-out reference evidence.

## 5. Method: dense-correspondence-guided photometric correction

### 5.1 Notation and image formation

- `I_i(p)`: observed RGB at pixel `p` in camera `i`.
- `P_i = K_i [R_i | t_i]`: calibrated camera projection matrix; `R_i,t_i` map world to camera coordinates.
- `W_ij(p)`: dense match from pixel `p` in image `i` to subpixel coordinates in image `j`.
- `w_ij(p)`: reliability weight for this correspondence.
- `J_i`: globally calibrated image.
- `Y_i`: final photometrically harmonized image.

A simplified diffuse model in linear RGB is

```text
I_i(p) = g_i(A(X) ⊙ S_i(X)) + noise,
```

where `A` is intrinsic surface reflectance, `S_i` is illumination/shading, and `g_i` represents camera response. This is a modeling approximation. From RGB correspondences alone, camera response and environmental illumination cannot always be uniquely separated; global vs. local correction is an engineering decomposition, not a claim of physical identifiability.

### 5.2 View graph and matching

1. Construct a graph with images as nodes. Select candidate edges based on overlap, pose proximity, viewing direction, and available SfM tracks. Adjacent capture order is a starting point, not a requirement.
2. Run frozen RoMa and RoMa v2 on candidate image pairs. Preserve native confidence/covariance outputs as supported by each model's actual API. Do not interpret raw confidence as calibrated probability without testing.
3. Convert matcher coordinates to a single documented pixel-center convention at original image resolution. Cache correspondence fields and metadata. Handle resizing, padding, lens distortion, and subpixel interpolation consistently.
4. Verify or weight correspondences using forward-backward agreement, epipolar distance, visibility/occlusion checks, and multi-view cycle consistency where possible. Exclude out-of-frame points and invalid image regions. A match that fails confidence checks is **unknown**, not a positive illumination inconsistency.
5. Use texture/gradient and saturation information to identify ambiguous or unrecoverable observations. At image boundaries, matching uncertainty can create large residuals; avoid treating these automatically as lighting changes.
6. Connect additional overlapping views when needed to reduce drift. Report connected components, per-view degree, accepted match density, and coverage. A disconnected component has no common photometric reference unless additional constraints are supplied.

For each accepted match:

```text
warped_j_to_i(p) = bilinear_sample(I_j, W_ij(p))
E_ij(p)          = ||I_i(p) - warped_j_to_i(p)||_1
```

Use soft residual maps instead of thresholding immediately into inconsistent/consistent regions. Compute photometric differences in an explicitly documented working color space, preferably approximately linear RGB for simple gain models. Consider both luminance and chromatic residuals. Matching should be relatively illumination-invariant, while the RGB residual should remain sensitive to illumination.

### 5.3 Stage A: global calibration (non-learning first)

Begin with constrained global per-image exposure and white balance transformations:

```text
J_i(p) = diag(g_i) I_i(p) + b_i,
```

where `g_i` is positive channel-wise gain and `b_i` is optional offset. Start with exposure-only and diagonal RGB gains before adding offsets, color matrices, or monotonic tone curves. Apply reasonable bounds, track clipping, and avoid silently optimizing on clipped display values.

Optimize all views jointly using robust correspondence residuals:

```text
L_global = weighted_mean_over_valid_matches(
    robust_loss(J_i(p) - J_j(W_ij(p)))
) + lambda_identity * regularization(g, b)
```

Fix a canonical reference image or equivalent gauge constraint. For the reference-conditioned setup, keep the reference global transform at identity. Without such anchoring, an all-black solution or arbitrary global color shift can minimize correspondence disagreement. If reference conditions differ across regions, use well-supported anchors or explicitly report underconstrained regions.

A global correction cannot generally remove moving shadows or changes in directional lighting. Recompute residuals after Stage A to estimate what remains:

```text
R_ij(p) = J_i(p) - bilinear_sample(J_j, W_ij(p)).
```

### 5.4 Stage B: local residual correction (non-learning baseline)

Before training a network, fit a low-resolution scalar/RGB log-gain field or smooth affine field for each image using the correspondence graph. For example:

```text
Y_i(p) = exp(s_i(p)) ⊙ J_i(p),
```

where `s_i` is a spatial correction field represented on a coarse grid and upsampled with bilinear or edge-aware interpolation. Start with simple smoothness regularization. Add a more flexible representation (e.g., bilateral grid, spline, or edge-aware field) only if needed.

Optimize jointly across overlapping images:

```text
L_local = lambda_mv * L_mv
        + lambda_id * L_identity
        + lambda_reg * L_spatial
        + lambda_detail * L_structure
```

with

```text
L_mv = sum_{(i,j),p} w_ij(p) * rho(Y_i(p) - Y_j(W_ij(p)))
       / sum_{(i,j),p} w_ij(p).
```

Use a robust loss such as Huber or Charbonnier; normalize over valid weights and handle empty masks. Anchor the canonical target and regularize unobserved regions toward minimal correction. A low-resolution field may fail at sharp shadow boundaries; an unconstrained high-resolution field may erase texture. Report this trade-off explicitly.

### 5.5 Stage C: trainable correction network (only after baseline evidence)

Proposed initial architecture: a lightweight CNN/U-Net with shared per-image weights, confidence-aware aggregation of warped neighboring observations, and explicit global/local separation. A graph-conditioned Transformer is optional later, not required for the first prototype.

Inputs for each target view may include:

- Original RGB or globally corrected RGB `J_i`.
- Warped RGB from `K` selected neighbors, with validity masks (or a robust confidence-weighted aggregate).
- Signed photometric residuals, luminance/chromatic discrepancy maps, and correspondence confidence/uncertainty.
- Gradients or structural features from the original image.
- Optional canonical-reference conditioning, clearly distinguished from training-only supervision.

Predict a bounded correction field (initially RGB/scalar log-gain or a coarse affine/bilateral grid), not an unconstrained generated RGB image. This makes the transformation photometric by construction, avoids spatial warping, and reduces hallucination risk, but still does not guarantee texture preservation. Initialize to identity if possible. For regions with no reliable match, rely on a regularized local prior and avoid aggressive unsupported corrections.

Training loss candidates:

```text
L = lambda_mv     * L_multiview
  + lambda_gt     * L_canonical_target
  + lambda_id     * L_identity
  + lambda_reg    * L_spatial
  + lambda_detail * L_structure.
```

- `L_multiview`: confidence-weighted robust discrepancy between corrected corresponding observations.
- `L_canonical_target`: paired supervision when a real canonical-light photograph at the same pose is available during network training. Do not expose unavailable canonical targets at inference.
- `L_identity`: discourage changes to already consistent/reference images and poorly supported regions.
- `L_spatial`: bounded and regularized correction fields, optionally edge-aware.
- `L_structure`: preserve material texture and geometric boundaries without blindly preserving shadow edges that should be removed.

Potential extensions after the basic model: cross-view graph message passing, uncertainty-aware confidence gating, multiscale illumination fields, shadow-aware detail preservation, and generalization to variable neighbor counts. Do not implement all of them by default. Use measured baseline failures to choose the next modification.

## 6. Independent geometry and floater evaluation

**Important:** photometric mismatch is not a floater label. A same-pose rendering can match the real image while the geometry is wrong. Low matcher confidence can indicate blur, lack of texture, occlusion, or domain shift. The evaluator should separate image-space artifact candidates from geometric evidence and primitive-level floater candidates.

### 6.1 Image-space diagnostic (optional, not primary geometry metric)

Render the reconstruction from a known held-out camera pose. Match rendered RGB to the corresponding real image, using a reference lighting condition or a documented appearance alignment when possible.

```text
E_disp(p) = ||W_render_to_real(p) - p||_2.
```

Report displacement distributions and matching coverage, not only mean error on accepted matches. This is an artifact heatmap, not geometric ground truth. Use it to aid debugging and visualization.

### 6.2 Held-out real-to-real reprojection verification

For calibrated real held-out images `i,j`, obtain fixed reliable matches `q = W_ij(p)` using only real images. Render the trained model's depth at camera `i`.

If depth is camera-axis Z (not ray distance), using homogeneous pixel coordinate `p_h`:

```text
X_camera = D_GS_i(p) * inverse(K_i) * p_h
X_world  = transpose(R_i) * (X_camera - t_i)
q_hat    = project(K_j, R_j, t_j, X_world)
E_geo(p) = ||q_hat - q||_2.
```

If the renderer outputs ray distance or another convention, convert explicitly. Record which depth definition is used (e.g., normalized expected, median, threshold depth) and investigate sensitivity to multiple Gaussian layers. Treat zero-opacity/invalid depth as missing geometry, not as correct or silently dropped. Reject degenerate view pairs and ensure consistent units and camera coordinates.

Use fixed held-out reference matches and masks for all reconstruction methods. Report error together with valid depth coverage/failure rate. Prefer multiple reference observations and meaningful parallax rather than only adjacent cameras.

### 6.3 Triangulated pseudo-reference depth

Triangulate high-confidence real-image tracks from two or preferably three or more calibrated views. Check positive depth, reprojection error, triangulation angle, and track consistency; refine with robust optimization if useful. Estimate uncertainty using matching covariance or reprojection sensitivity, and propagate it to reference depth where possible.

```text
X_ref = triangulate(real_image_track, calibrated_cameras)
D_ref_i(p) = camera_z(R_i * X_ref + t_i)
Delta_D(p) = D_GS_i(p) - D_ref_i(p)
```

Interpret signed depth errors as:

- `Delta_D < -tolerance`: predicted geometry is too close; potential foreground floater or displaced surface.
- `abs(Delta_D) <= tolerance`: depth agrees within uncertainty.
- `Delta_D > tolerance`: potential missing/displaced surface or depth bias.

This is **pseudo-ground-truth**, not an independent physical scan. A nearer predicted depth is not automatically a distinct floater. Validate this estimator on scenes with measured geometry. Do not use evaluation correspondences or pseudo-depth as training supervision for the main reconstruction-independent experiment.

### 6.4 Free-space opacity and Gaussian attribution

Use known reference surface depth, from a measured scan/mesh or independently triangulated correspondences, to identify the confidently empty segment of each evaluation ray. Only evaluate opaque, valid reference surfaces. Use a tolerance `epsilon(p)` accounting for reference uncertainty, surface extent, and resolution.

In the standard front-to-back Gaussian compositing approximation:

```text
T_k(p) = product_{l < k} (1 - alpha_l(p))
weight_k(p) = T_k(p) * alpha_k(p)
F_epsilon(p) = sum_{k: z_k < D_ref(p) - epsilon(p)} weight_k(p).
```

`F_epsilon` is premature accumulated opacity, a candidate floater-related score. A first prototype may use the renderer's Gaussian sorting depth `z_k`. This is an approximation, not exact volumetric free-space occupancy; large or slanted Gaussians and imperfect depth ordering may be misclassified. Later investigate extent-aware support or ray-specific depth, and compare with surface distance and renderer behavior. Document clipping, alpha thresholds, early termination, and Gaussian ordering.

Aggregate per-ray scores across fixed evaluation views:

- Mean and percentiles of premature opacity; fraction of rays above predefined thresholds.
- Per-view 2D heatmaps and valid evaluation masks.
- Per-Gaussian accumulated premature contribution and total visible contribution.
- A per-Gaussian suspicion score, e.g. premature contribution divided by total contribution plus a small stabilizer, with minimum support and multi-view evidence requirements.
- Optional exported Gaussian-center point cloud with suspicion scores and a visualization overlay.

Avoid raw Gaussian count as the sole quality metric: density, scale, opacity, and visibility matter. Report both absolute and normalized scores and evaluate sensitivity to tolerance. Inactive or never-visible Gaussians are unassessed, not confidently clean. A per-Gaussian score is a candidate label unless validated against independently defined reference labels.

Implementation may require instrumenting a Gaussian rasterizer to expose primitive IDs, per-pixel alpha and transmittance, and depth ordering. First build a small CPU/PyTorch reference compositing test or use an existing supported backend output. Do not modify the core training renderer until correctness is demonstrated; any instrumentation should preserve RGB rendering behavior.

### 6.5 Independent validation and avoiding circular evaluation

- Precompute evaluation correspondences from real held-out images only. Reuse identical matches, poses, visibility masks, and tolerances across baselines.
- Do not tune the photometric model against held-out evaluation geometry or images. Keep scene-level development and test splits separate.
- Use a secondary matcher where feasible and report sensitivity to matcher choice. Using RoMa for both preprocessing and pseudo-reference evaluation can create shared-model bias.
- Validate pseudo-reference depth and floater scores against structured-light/LiDAR scans, ground-truth meshes/depth, or synthetic reference scenes. Reference geometry remains the strongest evidence.
- Report evaluator coverage, uncertainty, and failure modes. Low confidence does not imply a floater; absence of measured error in unobserved regions does not imply correct geometry.

## 7. Dataset and controlled experiments

### 7.1 Primary candidate: DTU MVS dataset

Official source: https://roboimagedata.compute.dtu.dk/?page_id=36

DTU provides calibrated viewpoints, multiple physical lighting conditions (commonly seven per viewpoint), and structured-light reference geometry. Verify exact available image variants, camera conventions, units, resolution, masks, and scan coverage in the downloaded subset. Choose static diffuse scenes and exclude reflective/translucent regions. The reference point clouds may not be watertight; derive depth/free-space masks only where observed geometry is reliable, and do not assume unscanned space is empty. Use official DTU geometry evaluation where appropriate.

Define a canonical illumination condition per scene. Construct input sequences by selecting different captured lighting conditions per training camera. Preserve the same camera IDs and underlying geometry. The corresponding canonical-light images provide paired supervision for correction-model training and an oracle reconstruction baseline.

For reference-conditioned experiments, choose an actual training input already captured under the designated canonical illumination and hold it fixed across conditions. Do not provide canonical images of other viewpoints to test-time correction. In a separate optional reference-free experiment, explicitly define the target gauge and evaluate geometry without claiming recovery of a specific physical lighting condition.

### 7.2 Independent degradation factors

| Case | Exposure | White balance | Environmental illumination |
|---|---|---|---|
| Clean | Fixed | Fixed | Fixed canonical condition |
| E1 | Variable | Fixed | Fixed |
| E2 | Fixed | Variable | Fixed |
| E3 | Fixed/controlled where possible | Fixed/controlled where possible | Mixed physical DTU lighting |
| E4 | Variable | Variable | Mixed physical DTU lighting |

For exposure and white balance, generate deterministic per-image perturbations in approximate linear RGB (e.g., exposure stops with gain `2**EV`, bounded positive per-channel white-balance gains). Convert to and from sRGB consistently; use a realistic camera response/ISP simulation later if justified. JPEG/sRGB inversion does not recover true RAW sensor values; label these tests as simulated camera variations. Record all perturbation parameters and clipping masks. Separate recoverable ranges from extreme information-loss stress tests.

Physical lighting changes may include changes in overall exposure or camera processing if not explicitly controlled by the dataset. Verify metadata and describe this confound rather than claiming perfect physical isolation.

### 7.3 View-count and severity matrix

Suggested initial view counts: 6, 12, 24, and 48 (or the largest feasible count after reserving held-out cameras). Choose subsets with documented geometric coverage; use nested subsets where possible and repeat with more than one deterministic subset. Keep the exact same views across compared photometric conditions. Reserve separate real cameras for geometry evaluation and novel-view metrics.

For each degradation type, start with clean, mild, and strong variation, using configured parameter ranges and fixed seeds. Choose and document severity levels in a pilot; do not treat arbitrary perturbation parameters as established benchmarks. For physical illumination, define severity using available lighting configurations and/or a fixed reference discrepancy measure independent of the proposed method.

Begin with a small pilot (e.g., 2–3 suitable scenes, one dense and one sparse subset, a limited number of corruption settings). Expand to more scenes, view counts, seeds, and combined cases only after data loading, matching, and evaluation are reliable. Exact compute budget is not yet known.

### 7.4 Data splitting and experimental controls

- Correction-network development: split by scene/object into train, validation, and test, not randomly by images of the same object. Canonical targets on training scenes are allowed; test targets are for evaluation only.
- Within each reconstruction scene: reserve held-out camera views before constructing the input-view subsets. Never use their images for photometric correction, 3DGS initialization, or training in the primary experiment.
- Fix camera calibration, camera coordinate convention, initialization point cloud, training subset, densification schedule, iterations, renderer configuration, resolution, and seeds within each paired reconstruction comparison.
- For controlled reconstruction experiments, initialize from a fixed sparse point cloud obtained using only the designated training cameras (or a separately documented shared initialization). If using canonical training photographs to derive an initialization, disclose this as an oracle-assisted controlled condition and keep it separate from end-to-end results.
- Use multiple seeds and subsets. Report per-scene results and paired differences; compute uncertainty over scenes/seeds as appropriate rather than treating pixels as independent experiments.
- A separate end-to-end SfM experiment may allow raw or corrected RGB to determine poses and point clouds, clearly separated from the fixed-pose experiment.

## 8. Baselines and ablations

Implement the cheapest baselines before a trainable architecture. All preprocessing baselines should use the same downstream vanilla 3DGS implementation and comparable budgets.

| ID | Input preprocessing | Purpose |
|---|---|---|
| B0 | Raw inconsistent RGB | Main negative baseline |
| B1 | Reference histogram matching / simple color normalization | Naive photometric correction |
| B2 | Dense-match global exposure/diagonal RGB gains | Tests how much is solved by global correction |
| B3 | Global affine/nonlinear color harmonization using the same correspondence graph | Stronger classical baseline |
| B4 | Independent image enhancement (e.g., Retinexformer, if applicable) | Tests individual enhancement versus joint consistency |
| B5 | Dense-match global + regularized local field (no learned network) | Key proposed classical baseline |
| B6 | CHROMA pretrained harmonization (if available/reproducible) | Closest learned preprocessing competitor |
| B7 | Learned global/local correction with explicit dense matching | Proposed method, after validation |
| Oracle | Actual canonical-light training images | Reference for achievable improvement; not an absolute geometric upper bound |

Where compatible, also compare Gaussian-DK, GS-3I, or another established illumination-robust reconstruction method. These are separate reconstruction-stage comparisons, not identical-architecture preprocessing ablations. Verify official settings, licenses, and dataset compatibility. If a baseline cannot be reproduced, record why; do not substitute invented numbers or quietly omit it.

Ablate:

- RoMa vs. RoMa v2; sparse SfM matches vs. dense matches; optional ground-truth correspondences as an explicitly labeled diagnostic oracle.
- Adjacent-only pairwise vs. overlap graph / joint optimization.
- Global-only vs. local-only vs. global-plus-local.
- Hard discrepancy mask vs. soft confidence-aware conditioning, if useful.
- With/without correspondence filtering, confidence weighting, canonical anchor, structure preservation, and spatial regularization.
- Classical field optimization vs. learned predictor with comparable field capacity.
- Vary match density, local-grid resolution, and view count. Report compute, memory, preprocessing time, and downstream training time.

## 9. Metrics and reporting

### Photometric preprocessing

- Confidence-weighted cross-view RGB/luminance/chromatic residual on valid matches (include coverage; use a separately fixed match set where possible).
- PSNR, SSIM, LPIPS against the canonical-light images at the same input camera poses when available. These are image correction metrics, not geometry metrics.
- Texture/detail preservation and clipping rates; visualize correction fields and residual maps. Avoid treating all shading gradients as texture.

### Novel-view rendering

- PSNR, SSIM, LPIPS on held-out real RGB views under a common target illumination.
- If color-aligned metrics are added, report them separately with the exact alignment protocol. They should not replace unaligned metrics.

### Geometry (primary)

- Surface accuracy, completeness, Chamfer distance, and F-score at documented distance thresholds, using the same mesh extraction or point-cloud evaluation procedure for all compatible models.
- Depth MAE/RMSE, signed depth bias, and valid depth coverage against independent depth or pseudo-reference depth (report separately).
- Held-out real-to-real reprojection error and evaluation coverage.
- Normal consistency if reliable reference normals are available.
- Mean/percentile free-space opacity, premature-opacity pixel fraction, per-Gaussian suspicion scores, and visible artifact maps.

For vanilla 3DGS, geometry extraction is not uniquely defined. Use a documented, fixed surface-extraction method if reporting mesh metrics; do not compare raw Gaussian centers directly to a surface mesh as if they were a surface. Include depth/free-space metrics that work directly with the representation.

### Floater detector validation

- Precision, recall, F1, precision-recall curve/AUPRC, and localization error on controlled injected artifacts with known primitive IDs and validated negative examples.
- Sensitivity to opacity, scale, distance from true surface, viewing angle, reference uncertainty, and evaluator coverage.
- Agreement/correlation between pseudo-reference and independently measured geometry-based scores, including rank correlation across reconstructions if meaningful.
- Report naturally occurring artifacts separately from injected artifacts. Real floaters are not automatically ground-truth-labeled by the detector itself.

## 10. Controlled floater injection experiment

The goal is to verify the evaluator, not to improve the training method or claim that artificial floaters perfectly represent natural ones.

1. Use a reconstruction or synthetic scene with independently validated reference geometry and known free-space regions. A baseline 3DGS reconstruction alone is not guaranteed floater-free.
2. Copy the model and inject a controlled set of Gaussian primitives into verified free space. Save the original primitive IDs and injected IDs in a separate manifest. Preserve the original model.
3. Vary the number, covariance/scale, opacity, color, distance from the reference surface, and visibility. Include small and partially transparent artifacts; avoid measuring only easily visible examples.
4. Include zero-injection negative controls and well-supported genuine surface primitives. For naturally imperfect baseline Gaussians, do not automatically label every original primitive as non-floater; use independently validated negatives or report injected-versus-original discrimination separately.
5. Render held-out views before and after injection. Compute reference-based and pseudo-reference-based scores with fixed masks and tolerances. Measure detection/localization performance and failure cases.
6. Define label visibility criteria before evaluation: an injected Gaussian with no contribution in any evaluated ray is not detectable by the proposed evaluator. Report it separately rather than artificially inflating or deflating precision/recall.
7. Test the same evaluator on naturally occurring artifacts from inconsistent-view reconstructions and compare against independent scan-derived free-space evidence.

## 11. Implementation plan for Codex

### Phase 0 — Repository and environment audit (start here)

Inspect the existing repository, hardware, Python/CUDA/PyTorch versions, installed Gaussian renderer, and available dataset paths before selecting dependencies. Do not assume a particular GPU, OS, dataset download status, or repository structure. Reuse existing conventions where possible. Read existing code and preserve unrelated changes.

Create a minimal configuration-driven experiment entrypoint and a data manifest. Record dependency versions and external repository commits. Verify that the baseline renderer can train and render a tiny scene. Do not introduce a large new dependency stack unless required.

### Phase 1 — DTU data adapter and deterministic corruptions

- Load calibrated images, camera parameters, lighting IDs, masks, and reference scan/depth data when present.
- Implement fixed scene/view splits, canonical lighting selection, and deterministic synthetic exposure/white-balance perturbations.
- Export compatible images and camera metadata for the chosen existing 3DGS pipeline.
- Add visual previews and unit tests for color-space conversion, exposure transforms, coordinate conventions, and manifest reproducibility.
- Check that clean input at zero corruption is unchanged apart from documented encoding.

### Phase 2 — Dense matching and match validation

- Implement a wrapper for RoMa/RoMa v2 with an interchangeable matcher API. Follow the real repository/API; do not invent nonexistent methods or assume identical output schemas.
- Build an overlap graph, cache matches, implement warping and confidence filtering, and export visual diagnostics.
- Validate matcher coordinate conversion and forward-backward consistency with synthetic identity/translation tests.
- Use calibrated real DTU views, and independent depth/reference geometry where valid, to evaluate correspondence endpoint accuracy, epipolar error, and coverage under each degradation type. Same-pose lighting variants provide useful identity-matching sanity checks.
- Compare RoMa variants using accuracy–coverage curves and runtime; select based on the results, not model version number.

### Phase 3 — Non-learning photometric correction

- Implement identity and histogram-matching baselines, then joint anchored global exposure/RGB gains.
- Implement a robust global affine or monotonic mapping variant if justified.
- Implement a coarse, regularized local correction field, using identical graph constraints for reproducibility.
- Save corrected RGB, transforms, residual maps, confidence maps, clipping statistics, and objective convergence. Check disconnected views and unmatched regions.
- Compare with actual canonical targets; measure whether local correction improves over global-only on physical-light variation without degrading clean or exposure-only cases.

### Phase 4 — Geometry and floater evaluator

This phase can run in parallel with Phase 3 if the baseline model is available.

- Render held-out RGB/depth/opacity using unchanged vanilla 3DGS; validate depth convention on known geometry.
- Build fixed held-out real-to-real match sets; triangulate reference tracks with uncertainty/quality checks.
- Implement reprojection and signed depth errors, reference coverage reporting, and optional same-pose matching diagnostics.
- Implement free-space opacity and primitive attribution, initially on a reference compositing example. Instrument the renderer only as needed and verify that RGB outputs remain unchanged.
- Validate with independent geometry and controlled floater injection. Export per-view heatmaps and per-Gaussian scores.

### Phase 5 — Controlled baseline 3DGS pilot

Train raw inconsistent, global-corrected, local-corrected, and actual canonical-input models on identical view subsets and settings. Add CHROMA or other relevant baselines when reproducible. Run the primary geometry and novel-view metrics and produce a concise pilot report.

If there is no measurable geometry degradation from photometric inconsistency, first investigate whether the dataset/severity/metrics are appropriate. If actual canonical-light input provides little benefit, reconsider whether input correction can address the targeted failure. If a classical correction already recovers most of the geometry improvement, do not train a network merely to add complexity; identify a concrete residual failure case.

### Phase 6 — Trainable network (conditional)

Proceed only if the pilot identifies a reproducible limitation of classical correction that a learned model may plausibly address. Start with shared CNN/U-Net prediction of bounded local log-gain fields, frozen correspondences, and paired canonical training targets plus multi-view losses. Use scene-disjoint validation and track identity behavior, texture preservation, coverage, and downstream geometry. Compare against an equally expressive non-learning baseline before increasing model complexity.

### Phase 7 — Expanded experiments and literature validation

Scale to more scenes, view sparsity levels, corruption severities, seeds, and baselines. Confirm novelty against the closest verified works. Prepare ablations, uncertainty analysis, qualitative figures, and a limitations section. Do not claim statistically significant improvements without suitable analysis.

## 12. Suggested project layout (adapt to existing repository)

```text
project/
  configs/                   # Dataset, perturbation, matching, correction, training, eval
  src/
    data/                    # DTU loader, manifests, camera conventions, corruptions
    matching/                # Frozen model wrappers, graph, verification, cache
    photometric/             # Global fit, local fields, learned predictor (later)
    reconstruction/          # Adapter to existing 3DGS train/render implementation
    evaluation/              # Reprojection, triangulation, depth, surface, free space
    visualization/           # Warps, residuals, masks, floater maps
  scripts/                   # Reproducible CLI entrypoints
  tests/                     # Unit tests, synthetic camera/compositing tests
  outputs/                   # Run manifests, corrected images, checkpoints, metrics
  docs/                      # Experiment decisions, related work, pilot notes
```

Potential entrypoints (illustrative; adapt filenames/arguments to actual code):

```bash
python scripts/prepare_dataset.py --config configs/pilot.yaml
python scripts/cache_matches.py --config configs/pilot.yaml
python scripts/correct_photometry.py --config configs/pilot.yaml --method global
python scripts/correct_photometry.py --config configs/pilot.yaml --method local
python scripts/train_3dgs.py --config configs/pilot.yaml --method raw
python scripts/evaluate_geometry.py --config configs/pilot.yaml --run-id RUN_ID
python scripts/validate_floater_detector.py --config configs/pilot.yaml
python scripts/compare_runs.py --config configs/pilot.yaml
```

These commands are a proposed interface, not existing executable scripts. Do not build a second training system if the repository already provides a compatible 3DGS pipeline.

### Minimum run manifest

Every experiment should record scene ID, split/view IDs, canonical reference ID, per-view illumination and corruption parameters, random seed, camera/initialization hashes, matcher name/version/settings, correspondence cache identity, correction method/config, training config, renderer version, checkpoint path, evaluation reference/mask version, runtime, and metrics. Avoid overwriting previous runs. Use JSON/CSV for metrics, and cache metadata alongside arrays. Dataset files and pretrained weights should not be committed to source control.

## 13. Sanity checks and acceptance criteria

These are engineering gates, not promised research performance. Numerical thresholds must be selected from development data or independent geometry accuracy and frozen before final testing.

| Component | Required check |
|---|---|
| Dataset | Deterministic manifests; correct lighting IDs, image coordinates, units, and camera projections; no held-out leakage. |
| Perturbations | Zero perturbation preserves input; configured gains match known synthetic transforms; clipping is measured. |
| Matcher | Identity/known-warp tests pass; validated accuracy and coverage under each lighting type; invalid matches are excluded/weighted. |
| Global fit | Recovers known recoverable synthetic gains on connected well-observed test data; canonical gauge prevents collapse; no uncontrolled clipping. |
| Local correction | Improves residuals or canonical-target accuracy on a relevant pilot case while preserving texture and avoiding unsupported large corrections; compare to global-only. |
| Reconstruction | Same poses, initialization, settings, and view IDs in paired runs; correct depth units and rendering conventions. |
| Reprojection | Known synthetic geometry gives near-zero error within numerical precision; perturbed depth increases error for nondegenerate baselines. |
| Free-space scoring | Zero foreground opacity in a controlled clean-ray example; scores increase as known foreground contribution increases; surface tolerance behaves as expected. |
| Floater validation | Known visible injected primitives are evaluated using fixed thresholds; precision/recall and independent-geometry agreement are reported, including failures. |
| Research gate | Train a learned method only after demonstrating an actual gap over classical methods and a plausible downstream geometry benefit. |

## 14. Immediate request to Codex

**Start with Phases 0–2, then build the global non-learning baseline and the smallest controlled reconstruction pilot. Do not begin by implementing a large trainable architecture.**

1. Audit the existing code and environment, identify the 3DGS backend and available datasets, and report what already exists versus what must be implemented.
2. Identify missing prerequisites (dataset paths, camera metadata, model weights, GPU/CUDA compatibility, renderer depth outputs). Do not fabricate data or bypass environment restrictions.
3. Propose the smallest practical implementation sequence using existing repository conventions, then implement and test the dataset adapter, deterministic corruptions, and frozen matcher integration.
4. Produce match visualizations, confidence/coverage statistics, and an initial illumination-inconsistency map on actual available test data. If no dataset is present, use a clearly labeled synthetic sanity test, not a substitute for the research experiment.
5. Implement anchored joint global photometric correction and record corrected images and residual/target comparisons. Extend to local fields only when the simpler baseline is verified.
6. Prepare the raw/clean/corrected 3DGS pilot and independent geometry evaluation. Keep a short experiment log describing observed results, limitations, deviations from this proposal, and decisions required from the researcher.

If compute/data/dependencies prevent a phase from running, report the blocker and deliver the tested portions and reproducible commands rather than claiming completion. Clearly distinguish completed experiments, untested proposals, and future work. Keep the method and evaluator modular so either can be studied independently.

## 15. Expected research outputs (conditional on evidence)

- A controlled benchmark protocol that isolates exposure, white balance, and physical illumination inconsistency across view sparsity levels.
- A reproducible dense-correspondence-guided photometric preprocessing pipeline, with a learned component only if justified.
- A separately validated held-out geometric and floater assessment tool, including uncertainty and coverage reporting.
- Quantitative and qualitative comparisons of actual geometry, free-space artifacts, image quality, and computational cost.
- A defensible novelty statement based on verified related work and experimental evidence, or a documented negative result if preprocessing is not beneficial.

**Core research principle:** Use correspondences to establish *where* photometric observations refer to the same physical surface during preprocessing, and independent held-out correspondences to test *whether* reconstructed geometry is compatible with real observations during evaluation. Neither matching confidence nor visual fidelity alone constitutes ground-truth geometry.
