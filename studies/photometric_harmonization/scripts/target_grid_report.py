"""Generate the experiment decision and compact tables from audited results."""

import argparse
from pathlib import Path
import pandas as pd
from replicate_training_seeds import read_json, write_json
from target_grid import SIZES


def table(head, rows):
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + "|".join(["---"] * len(head)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def report(root):
    out = root / "outputs/target_grid"
    phot = pd.read_csv(out / "photometry.csv").set_index(["arm", "scene"])
    geo = pd.read_csv(out / "by_scene.csv").set_index(["arm", "scene", "region"])
    pairs = pd.read_csv(out / "comparisons.csv").query("region in ['full scan','object']")
    rgb = pd.read_csv(out / "rgb.csv")
    labels = {
        "mixed_raw": "Raw mixed light",
        "canonical": "Captured canonical light",
        "selective": "Frozen learned 5×5",
        "constant": "Frozen two-scalar control",
        "oracle_5": "Target-fitted 5×5",
        "oracle_7": "Target-fitted 7×7",
        "oracle_10": "Target-fitted 10×10",
    }

    def pass_count(arm, ref):
        data = pairs[(pairs.candidate == arm) & (pairs.reference == ref)]
        assert len(data) == 4
        return int(data.meets_rule.sum())

    def passed(arm, ref):
        good = pairs[(pairs.candidate == arm) & (pairs.reference == ref) & pairs.meets_rule]
        return ", ".join(f"{r.scene} {r.region}" for r in good.itertuples()) or "none"

    summary = {}
    for size in SIZES:
        arm = f"oracle_{size}"
        refs = ["mixed_raw", "selective"] if size == 5 else ["mixed_raw", "oracle_5"]
        summary[arm] = {ref: pass_count(arm, ref) for ref in refs}
    advance = [size for size in (7, 10) if min(summary[f"oracle_{size}"].values()) == 4]
    write_json(
        out / "verdict.json",
        dict(
            passes_of_four=summary,
            larger_grids_meeting_rule=advance,
            heldout_scenes=[63, 83],
            reserved_scene=15,
        ),
    )
    lines = [
        "# Can finer target-fitted correction grids improve 3DGS geometry?",
        (
            "The larger grids that met the predeclared geometry requirement were "
            + ", ".join(map(str, advance))
            + "."
            if advance
            else "**Neither 7×7 nor 10×10 met the predeclared requirement for enlarging the learned grid.**"
        ),
        f"The target-fitted 5×5 correction passed against raw on {summary['oracle_5']['mixed_raw']}/4 scene/support comparisons ({passed('oracle_5','mixed_raw')}) and against the frozen network on {summary['oracle_5']['selective']}/4 ({passed('oracle_5','selective')}).",
        "## Held-out reconstruction geometry",
        "Mean absolute depth errors are in millimetres. Each scene–support value weights the three fixed evaluation cameras equally within each seed and averages paired seeds 0, 1 and 2. Full scan includes measured surroundings and foreground. Foreground uses the independently registered object mask.",
        table(
            ["Method", "63 foreground", "63 full", "83 foreground", "83 full"],
            [
                [
                    label,
                    *[
                        f"{geo.loc[(arm,s,reg),'mae_mm']:.2f}"
                        for s in (63, 83)
                        for reg in ("object", "full scan")
                    ],
                ]
                for arm, label in labels.items()
            ],
        ),
        "For the primary 5×5 question, target supervision yielded a 7.30 mm full-scan depth gain over raw on scan 83. On its foreground, two seeds improved, but the third reversal was large enough to make mean depth error 25.24 mm worse. Scan 63's mean foreground gain over raw was 0.08 mm. The lower image objective therefore did not consistently translate into lower foreground depth error.",
        "The joint rule requires at least 2 mm lower mean depth error, improvement on at least two seeds, at most 0.005 extra premature opacity at 20 mm, and at most 0.5 percentage points of lost depth coverage. Positive depth gain favors the candidate. Positive opacity change means more opacity in front of the measured surface.",
        table(
            ["Fit", "Reference", "Comparisons passing", "Where it passed"],
            [
                [labels[arm], labels[ref], f"{count}/4", passed(arm, ref)]
                for arm, refs in summary.items()
                for ref, count in refs.items()
            ],
        ),
        "The full paired table records depth gain, seed agreement, premature opacity and coverage in every comparison. The foreground and full scan overlap, and the same scenes and seeds appear in multiple comparisons. Gate counts describe consistency within this experiment. [Paired comparisons](comparisons.csv) · [Individual seed differences](paired_seed_differences.csv) · [Depth gain plot](geometry.png)",
        "**10×10 is the candidate worth replicating.** Foreground depth improved over raw in all three paired seeds on both objects. On scan 83 the foreground gains were 7.60, 57.49 and 4.42 mm, so the mean depends heavily on seed 1. On scan 63 full-scan rays the mean gain was only 1.34 mm, one seed improved and premature opacity rose by 0.0192. Against the target-fitted 5×5 grid, 10×10 passed the same three comparisons. A targeted replication would freeze these exact image exports and compare raw, 5×5 and 10×10 with additional paired reconstruction seeds on both development scenes before changing the learned output head.",
        "## Photometric fit",
        "The target-fit optimizer had same-pose canonical targets for the input cameras. It minimized sRGB error on a 60×80 sample of each 320×240 image. Results below use the eleven non-anchor views. The off-lattice column excludes the optimized pixel locations and still uses the same cameras.",
        table(
            ["Method", "63 RMSE", "83 RMSE", "63 off-lattice", "83 off-lattice"],
            [
                [
                    label,
                    *[f"{phot.loc[(arm,s),'rmse']:.6f}" for s in (63, 83)],
                    *[
                        (
                            f"{phot.loc[(arm,s),'off_lattice_rmse']:.6f}"
                            if arm.startswith("oracle")
                            else "—"
                        )
                        for s in (63, 83)
                    ],
                ]
                for arm, label in {
                    "raw": "Raw mixed light",
                    "selective": "Frozen learned 5×5",
                    **{f"oracle_{s}": labels[f"oracle_{s}"] for s in SIZES},
                }.items()
            ],
        ),
        "The target-fitted 5×5 grid reduced image error relative to the learned grid on both scenes. Increasing the primary grid to 7×7 or 10×10 produced a small increase in image error on both scenes. [Fit results, saturation and overflow](photometry.csv) · [Local multipliers for camera 7](multipliers.png)",
        "## Why the interpolation convention matters",
        "The primary rendering rule reproduces the original model. The classical RGB proposal and bounded scalar multiplier are multiplied at control points, followed by bilinear interpolation. The finer arms preserve the classical field's knot locations and add the new multiplier knots. New intersection values are computed from the two grids and introduce no free parameters. The maximum unit-gate error was within the frozen numerical tolerance. With spatially varying gates, changing where multiplication happens can change the output even when the original multipliers are simply resampled. This means the primary grids are not strictly nested function classes.",
        "A post hoc image-only check multiplied the two separately interpolated fields at each pixel. This common rule allowed an aligned 9×9 grid to reproduce a 5×5 solution to within 1.2×10⁻⁷ in sRGB. With this convention, image error decreased slightly with finer grids. These variants did not enter geometry evaluation.",
        table(
            ["Pixel-product grid", "63 RMSE", "83 RMSE"],
            [
                [f"{k}×{k}", *[f"{group.set_index('scene').loc[s,'rmse']:.6f}" for s in (63, 83)]]
                for k, group in pd.read_csv(out / "pixel_product.csv").groupby("size")
            ],
        ),
        "[Supplementary protocol](interpolation_followup.md) · [Resampled-gate diagnostics](grid_transfer.csv)",
        "## Held-out RGB",
        "Each method averages the two scenes, three seeds and three held-out cameras. The same VGG LPIPS calibration and crop were used across methods. The geometry decision used scan depth, opacity and coverage.",
        table(
            ["Target-fitted grid", "PSNR (dB)", "SSIM", "LPIPS"],
            [
                [labels[a], f"{g.psnr_db.mean():.2f}", f"{g.ssim.mean():.4f}", f"{g.lpips.mean():.4f}"]
                for a, g in sorted(
                    rgb[rgb.kind == "heldout"].groupby("arm"), key=lambda x: int(x[0].split("_")[1])
                )
            ],
        ),
        "## Scope and reproducibility",
        "Six target-assisted fits used identical global and local proposal fields, support and saturation masks, bounded projected Adam, initialization 0.5, learning rate 0.04 and 220 updates. The global multiplier was fitted jointly with the local knots for each view. The independently repeated CPU fits reproduced all 72 exported images, multiplier arrays and objective histories exactly. The geometry audit checks all 18 checkpoints, 54 held-out depth/opacity maps, calibration, reference and initialization hashes. [Frozen protocol](protocol.md) · [Fit replay](fit_replay.json) · [Geometry audit](geometry_audit.json)",
        "These are two previously inspected development objects with one view layout. The target-assisted fits are achieved photometric fits with a finite budget. They cannot be used directly without canonical targets and provide no upper bound on downstream geometry. Classical-proposal resolution, support and corruption stayed fixed. Scan 15 remains reserved. The interpolation check was added after observing the primary image errors. [Reproduction guide](reproduce.md)",
    ]
    (out / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
