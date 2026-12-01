# Independent geometry assessment of shadow brightening

The two-stop correction did not meet the prespecified six-object criterion. 0 of six objects passed the depth, opacity and coverage requirements on both supports against all three references. The criterion requires four such objects and six one-sided scene sign tests with p < 0.05.

Each reconstruction used the same 12 training cameras and 6,000 iterations. Measurements come from three separate held-out cameras with structured-light depth and registered foreground masks. Positive depth gains mean lower error for the candidate. Each scene has equal weight, and each seed weights its three cameras equally.

| Candidate | Reference | Support | Mean depth gain (mm) | Same-ray gain (mm) | Engineering passes | Positive directions / non-ties | One-sided p |
|---|---|---|---:|---:|---:|---:|---:|
| direct_one | current | full scan | -1.42 | -1.29 | 1/6 | 2/6 | 0.8906 |
| direct_two | current | full scan | +5.34 | +5.33 | 1/6 | 3/6 | 0.6562 |
| direct_two | direct_one | full scan | +6.76 | +6.65 | 2/6 | 4/6 | 0.3438 |
| direct_two | raw | full scan | +8.74 | +8.79 | 3/6 | 5/6 | 0.1094 |
| direct_one | current | object | -0.45 | -0.44 | 1/6 | 1/6 | 0.9844 |
| direct_two | current | object | +5.51 | +5.49 | 1/6 | 2/6 | 0.8906 |
| direct_two | direct_one | object | +5.96 | +5.96 | 2/6 | 4/6 | 0.3438 |
| direct_two | raw | object | +7.88 | +7.88 | 4/6 | 6/6 | 0.0156 |

## Shared-ray sensitivity and rendering

Across all 48 object, support and method comparisons, the largest change in depth gain after restricting both methods to shared valid depth rays was 0.9140 mm. The minimum common valid fraction for any camera, seed, support and comparison was 0.964674. Foreground and full-scan geometry use their own measured supports. RGB PSNR is scored on valid centered image pixels. SSIM uses the original evaluator's target-filled image borders. Both RGB measures cover the full camera image. [Held-out RGB](rgb_by_scene.csv) · [Shared counts and errors](common_rays_by_camera.csv)

## Identical-input repeats

None of the six arm pairs had identical centered input RGB across all 12 views of an object. This trial therefore provides no identical-input estimate of backend repeatability.

[Input identity](input_identity.csv) · [Identical-input repeats](identical_input_repeatability.csv) · [Per-object gates and guardrail changes](comparisons.csv) · [Paired seed effects](paired_seeds.csv) · [Audit of fixed inputs and references](geometry_audit.json)
