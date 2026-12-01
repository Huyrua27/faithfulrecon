# GC-ILA implementation and reproduction

## Source and experimental change

The reference is the teammate's v3 A_std_app experiment with appearance=gc_log and sat_mask=True. Its notebook patches a trainer at runtime. We inspected the patch and tested its isolated numerical alignment function directly against the local implementation. Cell 8 contains the formula and mask loss, and cell 12 selects the settings. The local adapter injects the two loss terms into the inspected Graphdeco trainer at build time and records a source hash for the generated file. The original trainer file remains pinned at SHA-256 078cb36bde69090fbd48936a7dfd0d204fe411498a8a4d1649f75b6d2260717c. Teammate v3 notebook (team archive) · [Predeclared protocol](protocol.md)

At each training step, the method fits log(target) = a × log(render) + b independently by channel for the sampled camera. Log inputs have a floor of 0.001. Within eligible pixels, the target channel must lie strictly between 0.02 and 0.98. All three channels need more than 64 samples to update. The covariance/variance ratio has a 0.001 ridge toward unit slope. The fresh slope is clamped to [0.5, 2.0], and the intercept is the mean log target minus slope times mean log render. Both coefficients get a 0.2 exponential moving-average update. All seen cameras are then normalized channelwise to geometric-mean slope one and mean intercept zero. Post-normalization slopes can exceed the fresh-solve bounds. Gradients flow to the rendered image through the transform. The coefficients are detached. Final evaluation uses the native rendered output in the fitted common appearance.

The teammate composited backgrounds to white, so the source uses any target channel below 0.99 as the support of the appearance transform. Our training photos preserve the room, support table, objects and cast shadows. The primary registered arm intersects this source condition with the externally supplied training-view foreground silhouette. The literal arm retains the exact source condition on the original local images. For the saturation-masked loss, both variants exclude a target pixel only when it lies inside the object mask and any channel is at least 0.98. The remaining image contributes to the loss. The masked 11×11 SSIM loss weights each window center in the same way as the source. Neighboring pixels can still contribute to windows around retained centers.

The original teammate series used 8 training views, synthetic perturbations, 10,000 gsplat steps and a different scene normalization. This transfer study preserves the local 12-view, 6,000-step Graphdeco setup, 320×240 exports, densification schedule and shared neutral-colored, canonical-training-photo-assisted initialization. We kept their alignment constants. The masks supply additional foreground supervision to this family, including the mask-only control. The frozen preprocessing network uses training-view RGB and frozen correspondences. Comparisons are between experimental methods with these stated inputs.

## Masks and measurement

For each local training camera, project rays from its centered 320×240 camera into the original IDR mask calibration and take the nearest original binary mask pixel. Pixel coordinates outside the source mask receive background. Validate agreement of camera centers and that projections at 0.6 and 1.0 m coincide. Check per-camera support before training. Held-out object masks and reference depths come from the earlier registered comparison. Only the twelve training masks are accessible to the training loop. The renderer and loss never read a held-out mask, photograph, reference scan or target-only canonical image for the mixed arms. The evaluation driver opens the held-out data separately. [Training mask sources](mask_sources.json) · [Calibration overlays](mask_registration.png) · [Earlier held-out registration](../teammate_extension/camera_registration.json)

## Running the experiment

Use the environment and staged data from the preceding DTU experiment. In PowerShell, set the experiment root in `$pilotRoot` and run the following commands from the directory containing `scripts`. The runner reads the original local manifests and verifies training image, calibration, sparse point cloud, renderer and evaluator hashes. Install the teammate masks and camera matrices under `work/teammate-scout/data/dtu/scan63` and `scan83` following the mask inventory. The prior extension supplied the held-out masks and the two camera archives. The reference parity test also needs the original v3 notebook in `work/teammate-scout`. [Previous setup](../teammate_extension/reproduce.md)

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:PYTHONPATH = "$pilotRoot/work/vendor"
python scripts/validate_gc_ila.py $pilotRoot
python scripts/run_gc_ila.py $pilotRoot 63
python scripts/run_gc_ila.py $pilotRoot 83
python scripts/score_gc_ila.py $pilotRoot
python scripts/diagnose_gc_ila.py $pilotRoot
python scripts/plot_gc_ila.py $pilotRoot
```

Each run directory records exact commands, masks, per-camera fitted parameters, input and evaluator identities, checkpoint hashes and held-out maps. The runner resumes completed reconstructions with matching manifests. Scoring recomputes the metrics from each depth/opacity array, verifies stored scan-backed metrics and confirms the reused checkpoint and map hashes against the earlier independent audit. A matched seed pairs camera sampling and training settings. Prior technical repeats on this GPU showed numerical variability in Gaussian optimization. Per-seed and per-scene differences are the independent comparisons used here.

The post hoc training-camera replay applies the final saved coefficients to the final checkpoint, reads the input PNG belonging to that arm, and reports mean absolute sRGB error with and without that transform. It uses the fixed final coefficients and the same saturation mask. This diagnoses what the transform fits on its own training images. The co-primary geometry verdict uses independent held-out views.
