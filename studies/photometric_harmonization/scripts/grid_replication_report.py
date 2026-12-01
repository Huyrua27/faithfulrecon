"""Report fresh triplet decisions and show how the discovery effects changed."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from replicate_training_seeds import read_json

LABELS = {"mixed_raw": "Raw", "oracle_5": "Target-fitted 5×5", "oracle_10": "Target-fitted 10×10"}
REGIONS = ("object", "full scan")


def table(header, rows):
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "|" + "|".join(["---"] * len(header)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def plot(out, diffs, contrasts):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True)
    colors = ["#728090", "#116b72"]
    ticks = ["Raw\n0–2", "Raw\n3–5", "5×5\n0–2", "5×5\n3–5"]
    for col, scene in enumerate((63, 83)):
        for row, region in enumerate(REGIONS):
            ax = axes[row, col]
            for ref_index, ref in enumerate(("mixed_raw", "oracle_5")):
                for group, cohort in enumerate(("discovery", "fresh")):
                    mask = dict(
                        scene=scene, region=region, reference=ref, cohort=cohort, candidate="oracle_10"
                    )
                    sub = diffs.loc[diffs[list(mask)].eq(pd.Series(mask)).all(axis=1)].sort_values(
                        "seed"
                    )
                    result = contrasts.loc[contrasts[list(mask)].eq(pd.Series(mask)).all(axis=1)].iloc[
                        0
                    ]
                    x = ref_index * 2 + group
                    ax.scatter(
                        x + np.array([-0.16, 0, 0.16]),
                        sub.depth_gain_mm,
                        s=22,
                        color=colors[group],
                        alpha=0.8,
                    )
                    ax.plot(
                        x,
                        result.depth_gain_mm,
                        marker="D",
                        ms=8,
                        mec=colors[group],
                        mew=1.6,
                        mfc=colors[group] if result.meets_rule else "white",
                    )
            ax.axhline(0, lw=0.85, color="#5b6773")
            ax.axhline(2, lw=0.9, ls="--", color="#996722")
            ax.axvline(1.5, color="#c1c8ca", lw=0.8)
            ax.set_xlim(-0.5, 3.5)
            ax.set_xticks(range(4), ticks)
            ax.set_title(f"Scan {scene} · {'foreground' if region=='object' else region}")
            if col == 0:
                ax.set_ylabel("Depth MAE gain (mm)")
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "10×10 depth gain by reference and reconstruction seed\n"
        "Dots are paired seeds. Diamonds are means. Filled diamonds pass the joint rule.\n"
        "Dashed lines mark 2 mm. Vertical scales vary by panel.",
        fontsize=12,
    )
    fig.savefig(out / "paired_seeds.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(root):
    out = root / "outputs/grid_replication"
    c = pd.read_csv(out / "contrasts.csv")
    d = pd.read_csv(out / "paired_differences.csv")
    seeds = pd.read_csv(out / "all_seeds.csv")
    rgb = pd.read_csv(out / "heldout_rgb.csv")
    decision = read_json(out / "decision.json")
    plot(out, d, c)
    fresh = c.query("candidate=='oracle_10' and cohort=='fresh' and region!='remaining'").copy()
    assert len(fresh) == 8
    idx = c[c.candidate == "oracle_10"].set_index(["scene", "region", "reference", "cohort"])
    counts = decision["passes_of_four"]
    decision_text = (
        "The fresh results meet the requirement to test a learned 10×10 head on development data."
        if decision["eligible_to_test_larger_head"]
        else "Keep the learned head at 5×5. The 10×10 fit fell short of the geometry requirement on the fresh seeds."
    )
    scored = []
    history = []
    absolute = []
    for s in (63, 83):
        for reg in REGIONS:
            for ref in ("mixed_raw", "oracle_5"):
                a, b, p = [
                    idx.loc[(s, reg, ref, cohort)] for cohort in ("discovery", "fresh", "pooled")
                ]
                label = "foreground" if reg == "object" else reg
                scored.append(
                    [
                        s,
                        label,
                        LABELS[ref],
                        f"{b.depth_gain_mm:+.2f}",
                        f"{b.positive_seeds}/3",
                        f"{b.opacity20_delta:+.4f}",
                        f"{b.coverage_delta_pp:+.3f}",
                        "pass" if b.meets_rule else "fail",
                    ]
                )
                history.append(
                    [
                        s,
                        label,
                        LABELS[ref],
                        f"{a.depth_gain_mm:+.2f}",
                        f"{b.depth_gain_mm:+.2f}",
                        f"{p.depth_gain_mm:+.2f}",
                        f"{p.depth_median_mm:+.2f}",
                        f"{p.positive_seeds}/6",
                    ]
                )
            latest = (
                seeds[(seeds.scene == s) & (seeds.region == reg) & (seeds.seed >= 3)]
                .groupby("arm")
                .mae_mm.mean()
            )
            absolute.append([s, label, *[f"{latest[k]:.2f}" for k in LABELS]])
    persisted = []
    for ref in ("mixed_raw", "oracle_5"):
        both = [
            (s, reg)
            for s in (63, 83)
            for reg in REGIONS
            if idx.loc[(s, reg, ref, "discovery"), "meets_rule"]
            and idx.loc[(s, reg, ref, "fresh"), "meets_rule"]
        ]
        persisted.append(
            f"Against {LABELS[ref].lower()}, {['none of the three', 'one of the three', 'two of the three', 'all three'][len(both)]} discovery passes repeated"
            + (
                " ("
                + ", ".join(f"scan {s} {'foreground' if reg=='object' else reg}" for s, reg in both)
                + ")."
                if both
                else "."
            )
        )
    s63 = idx.loc[(63, "full scan", "mixed_raw", "fresh")]
    s63_old = idx.loc[(63, "full scan", "mixed_raw", "discovery")]
    lines = [
        "# Fresh-seed replication of the 10×10 grid",
        decision_text,
        f"On reconstruction seeds 3–5, 10×10 passed on **{counts['mixed_raw']}/4** scene/support comparisons against raw and **{counts['oracle_5']}/4** against the target-fitted 5×5 baseline. "
        + " ".join(persisted),
        "## Primary result on fresh seeds",
        "Positive depth gain means the 10×10 reconstruction reduced mean absolute depth error in millimetres. Positive opacity change means more premature opacity at 20 mm before the measured surface. The rule requires at least 2 mm mean gain, improvement on at least two seeds, mean opacity increase no greater than 0.005, and mean coverage loss no greater than 0.5 percentage points.",
        table(
            [
                "Scan",
                "Rays",
                "Reference",
                "Depth gain (mm)",
                "Positive seeds",
                "Opacity change",
                "Coverage change (pp)",
                "Joint rule",
            ],
            scored,
        ),
        f"On scan 63 full-scan rays, 10×10 had higher depth error than raw on {s63.negative_seeds} of the three fresh seeds (previously {s63_old.negative_seeds}/3). The per-seed opacity increase exceeded 0.005 on {s63.opacity_excess_seeds}/3 fresh seeds (previously {s63_old.opacity_excess_seeds}/3). Those frequencies describe individual runs. The joint rule uses the triplet means for opacity and depth.",
        "Absolute depth MAE on fresh seeds, in millimetres, averaged across held-out cameras and then seeds.",
        table(["Scan", "Rays", "Raw", "5×5", "10×10"], absolute),
        "## Discovery and replication",
        "The pooled mean and median give equal weight to all six paired seed differences. Seeds 0–2 informed the decision to run the replication. Pooled results are descriptive and do not override the fresh triplet.",
        table(
            [
                "Scan",
                "Rays",
                "Reference",
                "Discovery mean (mm)",
                "Fresh mean (mm)",
                "Six-seed mean (mm)",
                "Six-seed median (mm)",
                "Positive seeds",
            ],
            history,
        ),
        "[Individual paired differences](paired_differences.csv) · [Distribution by seed](paired_seeds.png) · [All contrasts, including 5×5 versus raw and the measured surroundings](contrasts.csv)",
        "## Held-out rendering",
        "These fresh RGB metrics average three held-out cameras, three seeds and two scenes. The frozen image exports give identical input-camera photometric scores to those in the grid experiment.",
        table(
            ["Method", "PSNR (dB)", "SSIM", "LPIPS"],
            [
                [
                    LABELS[arm],
                    f"{g.psnr_db.mean():.2f}",
                    f"{g.ssim.mean():.4f}",
                    f"{g.lpips.mean():.4f}",
                ]
                for arm in LABELS
                for g in [rgb[rgb.arm == arm]]
            ],
        ),
        "## Controls and scope",
        "All 18 vanilla 3DGS reconstructions used 6,000 updates. The 72 exported input images and all camera and initialization files matched the earlier experiments. Each scene reused its canonical-training-photo-assisted initialization and fixed independent structured-light references for cameras 12, 19 and 28. Scoring verified seed markers, checkpoint hashes, 54 held-out geometry maps, registered masks and agreement with the renderer's recorded full-scan metrics. All camera contributions are equally weighted within each seed.",
        "Only the reconstruction seeds changed. The 5×5 and 10×10 multipliers came from the same previously fitted canonical-target-assisted exports. This experiment measures reconstruction-seed sensitivity on two known development scenes. Blind-scene transfer and the ability of a learned predictor to produce these corrections remain open. Scan 15 remains reserved.",
        "[Frozen protocol](protocol.md) · [Audit](audit.json) · [Reproduction guide](reproduce.md)",
    ]
    (out / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
