"""Summarize recorded 3DGS fit time and plot six-seed paired depth gains."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def main(root):
    out = root / "outputs/gc_benchmark"
    models = pd.read_csv(out / "reconstructions.csv")
    if models.duplicated(["arm", "seed", "scene"]).any() or len(models) != 108:
        raise ValueError("Expected 36 distinct fits for each of the three methods")
    time_table = models.groupby("arm").agg(
        fits=("seconds", "size"),
        mean_training_seconds=("seconds", "mean"),
        median_training_seconds=("seconds", "median"),
        min_training_seconds=("seconds", "min"),
        max_training_seconds=("seconds", "max"),
        mean_final_gaussians=("gaussians", "mean"),
    )
    time_table.to_csv(out / "runtime.csv")
    results = pd.read_csv(out / "paired_scenes.csv").query("group == 'combined'")
    regions = [("full scan", "Measured full scan"), ("object", "Measured foreground")]
    object_ids = sorted(results.scene.unique())
    sensitivity = []
    for (comparator, region), group in results[results.region.isin(["full scan", "object"])].groupby(
        ["comparator", "region"]
    ):
        for scene in object_ids:
            retained = group[group.scene != scene]
            sensitivity.append(
                dict(
                    omitted_scene=scene,
                    comparator=comparator,
                    region=region,
                    depth_gain_mm=retained.depth_gain_mm.mean(),
                    opacity20_delta=retained.opacity20_delta.mean(),
                )
            )
    pd.DataFrame(sensitivity).to_csv(out / "leave_one_object_out.csv", index=False)
    y = np.arange(len(object_ids))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.97, top=0.69, bottom=0.16, wspace=0.12)
    fig.text(0.115, 0.92, "Capped preprocessing versus GC-ILA", fontsize=17, weight="bold")
    fig.text(
        0.115,
        0.84,
        "Positive values mean lower depth error for the capped model. Each point averages six paired seeds.",
        fontsize=9.6,
    )
    for ax, (region, title) in zip(axes, regions):
        mat = (
            results[results.region == region]
            .pivot(index="scene", columns="comparator", values="depth_gain_mm")
            .loc[object_ids]
        )
        ax.axvline(0, linewidth=1.0, color="#44505a")
        ax.hlines(y, mat["gc_mixed"], mat["gc_literal"], color="#aab4b8", linewidth=1.2)
        ax.scatter(
            mat["gc_mixed"],
            y,
            marker="o",
            s=42,
            color="#126c78",
            label="Foreground-fit GC-ILA",
            zorder=3,
        )
        ax.scatter(
            mat["gc_literal"],
            y,
            marker="D",
            s=32,
            facecolor="white",
            edgecolor="#a34524",
            linewidths=1.35,
            label="Broad-fit GC-ILA",
            zorder=4,
        )
        ax.set_title(title, fontsize=11, loc="left", pad=9)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("GC-ILA − capped depth MAE (mm)")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#a3adb1")
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, color="#899499", labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4e8e9", linewidth=0.7)
    pair = results[results.region.isin([r for r, _ in regions])].depth_gain_mm
    span = max(1, pair.max() - pair.min())
    for ax in axes:
        ax.set_xlim(min(0, pair.min()) - 0.09 * span, max(0, pair.max()) + 0.09 * span)
    axes[0].set_yticks(y, [f"Scan {obj}" for obj in object_ids])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.84),
        ncol=2,
        frameon=False,
        fontsize=8,
        columnspacing=1.3,
        handletextpad=0.35,
    )
    fig.savefig(out / "paired_depth.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
