# Matched reconstruction scores

Each depth difference in millimetres equals the GC-ILA error minus the capped model's error. Each opacity and coverage difference equals the capped estimate minus GC-ILA. Premature opacity is measured at least 20 mm ahead of the physical surface. All three held-out cameras, all seeds in a group and all six objects receive equal weight at their respective levels.

| GC comparator | Six-seed support | Depth gain (mm) | Shared-ray gain (mm) | Opacity change | Coverage change (pp) | Improving objects | Sign p |
|---|---|---:|---:|---:|---:|---:|---:|
| gc_mixed | full scan | +4.01 | +3.88 | +0.0119 | -0.047 | 5/6 | 0.10938 |
| gc_mixed | object | +3.30 | +3.31 | +0.0062 | +0.036 | 4/6 | 0.34375 |
| gc_mixed | shadow surface | +2.70 | +2.70 | +0.0048 | +0.000 | 4/6 | 0.34375 |
| gc_literal | full scan | +0.54 | +0.62 | +0.0202 | +0.004 | 4/6 | 0.34375 |
| gc_literal | object | +1.87 | +1.91 | +0.0156 | +0.053 | 3/6 | 0.65625 |
| gc_literal | shadow surface | +1.33 | +1.33 | +0.0187 | +0.000 | 3/6 | 0.65625 |

The directional exact sign tests use one mean difference per object and discard exact ties. The primary decision requires both full-scan and foreground tests against foreground-restricted GC-ILA to have p < 0.05. The broad-support variant and the frozen shadow surface are descriptive.

The capped method did not meet the two directional thresholds against gc_mixed. The historical three-seed depth, direction, opacity and coverage rule passed on both supports for 0/6 objects on seeds 0–2 and 3/6 on seeds 3–5. 0/6 passed in both triplets.

The capped method did not meet the two directional thresholds against gc_literal. The historical three-seed depth, direction, opacity and coverage rule passed on both supports for 2/6 objects on seeds 0–2 and 0/6 on seeds 3–5. 0/6 passed in both triplets.

The objects were previously used to study the capped candidate. GC-ILA uses raw images, training-view silhouettes and a training-time appearance adjustment. The capped model corrects the 12 input photos before vanilla 3DGS training. Held-out RGB is evaluated in both methods' unadjusted outputs against the same canonical-light target.
