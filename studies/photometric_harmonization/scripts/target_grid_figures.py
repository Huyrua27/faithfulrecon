"""Plot fitted attenuation knots and paired geometry effects across reconstruction seeds."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from target_grid import SIZES


def multipliers(root):
    out = root / "outputs/target_grid"
    fig, axes = plt.subplots(
        2,
        5,
        figsize=(12, 5),
        layout="constrained",
        gridspec_kw=dict(width_ratios=[1.33, 1, 1, 1, 1.33]),
    )
    for row, scene in enumerate((63, 83)):
        with np.load(root / f"work/selective-inputs/scan{scene}/mixed/inputs.npz") as z:
            index = z["view_ids"].tolist().index(7)
            axes[row, 0].imshow(z["raw"][index])
        with np.load(root / f"work/field-observations/scan{scene}/mixed/targets.npz") as z:
            axes[row, -1].imshow(z["canonical"][index])
        axes[row, 0].set_ylabel(f"Scan {scene}", fontweight="bold")
        for j, size in enumerate(SIZES, 1):
            path = (
                root / f"work/target-grid-exports/scan{scene}/oracle_{size}/predicted/multipliers.npz"
            )
            with np.load(path) as z:
                image = axes[row, j].imshow(
                    z["local_scale"][index, 0], vmin=0, vmax=1, cmap="viridis", interpolation="nearest"
                )
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    for ax, label in zip(
        axes[0], ["Mixed-light input", "5 × 5", "7 × 7", "10 × 10", "Canonical target"]
    ):
        ax.set_title(label)
    bar = fig.colorbar(
        image, ax=axes[:, 1:4], location="bottom", shrink=0.65, aspect=35, ticks=[0, 0.5, 1]
    )
    bar.set_label("Local attenuation multiplier")
    fig.suptitle("Camera 7  ·  target-fitted local multipliers", fontsize=15)
    fig.savefig(out / "multipliers.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def geometry(root):
    out = root / "outputs/target_grid"
    diffs = pd.read_csv(out / "paired_seed_differences.csv")
    tests = pd.read_csv(out / "comparisons.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), layout="constrained", sharex=True)
    for row, region in enumerate(("full scan", "object")):
        for col, scene in enumerate((63, 83)):
            ax = axes[row, col]
            for x, size in enumerate(SIZES):
                arm = f"oracle_{size}"
                query = (
                    "region==@region and scene==@scene and reference=='mixed_raw' and candidate==@arm"
                )
                gains = diffs.query(query).sort_values("seed").depth_gain_mm.to_numpy()
                verdict = tests.query(query).iloc[0]
                ax.plot(x + np.array([-0.13, 0, 0.13]), gains, "o", ms=4, color="#64748b", alpha=0.8)
                ax.plot(
                    x,
                    verdict.depth_gain_mm,
                    "D",
                    markersize=7,
                    markerfacecolor="#0a766c" if verdict.meets_rule else "white",
                    markeredgecolor="#0a766c",
                    markeredgewidth=1.6,
                )
            ax.axhline(0, color="#708092", linewidth=0.9)
            ax.axhline(2, color="#9b641a", linewidth=0.9, linestyle="--")
            ax.set_xticks([0, 1, 2], ["5 × 5", "7 × 7", "10 × 10"])
            ax.set_xlim(-0.5, 2.5)
            ax.set_title(f"Scan {scene} · {region}")
            ax.spines[["right", "top"]].set_visible(False)
            if col == 0:
                ax.set_ylabel("Depth MAE gain (mm)")
    fig.suptitle(
        "Held-out depth gain over raw input\n"
        "Dots show seeds 0–2. Diamonds show means. Filled diamonds pass the joint rule.\n"
        "Dashed lines mark the 2 mm depth threshold. Each panel uses its own vertical scale.",
        fontsize=12,
    )
    fig.savefig(out / "geometry.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("figure", choices=("multipliers", "geometry"))
    a = p.parse_args()
    (multipliers if a.figure == "multipliers" else geometry)(a.root)
