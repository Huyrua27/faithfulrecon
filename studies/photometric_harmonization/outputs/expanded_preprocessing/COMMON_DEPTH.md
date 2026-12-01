# Depth gain on identical valid rays

This secondary check compares the frozen tone-residual candidate with raw inputs and the frozen selective model. For every held-out camera in each paired seed, both reconstructions must return positive finite camera-Z on a ray with a physical scan reference. Each error uses the same fixed scan depth and the same registered region as the primary analysis. Gain is reference MAE minus candidate MAE, so a positive value favors the candidate. Camera effects are averaged equally within seed, then seeds equally within scene.

| Unit | Paired effects | Sign reversals | To/from exact tie | Mean absolute change (mm) | Max absolute change (mm) |
|:--|--:|--:|--:|--:|--:|
| Camera within seed | 216 | 0 | 0 | 0.0007 | 0.0662 |
| Seed within scene | 72 | 0 | 0 | 0.0007 | 0.0221 |
| Scene | 24 | 0 | 0 | 0.0007 | 0.0088 |

Each row below weights the six scenes equally.

| Reference | Support | Available-ray gain (mm) | Shared-ray gain (mm) | Scene sign reversals |
|:--|:--|--:|--:|--:|
| raw | full scan | +0.6810 | +0.6811 | 0/6 |
| raw | object | -0.0404 | -0.0404 | 0/6 |
| selective | full scan | +7.9031 | +7.9020 | 0/6 |
| selective | object | +7.3785 | +7.3770 | 0/6 |

The largest scene-level difference occurs on scan 69 against selective on object support. The primary available-ray gain is +5.1086 mm and the shared-ray gain is +5.0998 mm. Of 24 scene-level depth contrasts, 0 crossed the predeclared 2 mm improvement threshold. The minimum common coverage across scene, seed, reference and region was 99.960%, calculated from the three cameras' ray counts.

The accompanying CSV gives both MAEs, both paired gains and the counts of common, candidate-only, reference-only and mutually missing rays. Missing predicted depths carry no depth error on the shared mask. Coverage and premature opacity retain their original role in the primary decision.

Reproduce with `python scripts/expanded_common_depth.py <experiment-root>` in the existing experiment environment. The source is included in the six-scene evidence archive.
