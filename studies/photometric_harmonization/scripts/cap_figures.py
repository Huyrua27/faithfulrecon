"""Plot the intervention size and paired geometry response on the same six objects."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def main(root):
    folder = root / "outputs/shadow_cap"
    response = pd.read_csv(folder / "scene_comparisons.csv")
    response = response[response.group.isin(["fresh", "original"])]
    affected = (
        pd.read_csv(folder / "input_effects_by_scene.csv")
        .query("region == 'whole'")
        .set_index("scene")
        .sort_index()
    )
    objects = affected.index.tolist()
    y = np.arange(len(objects))
    fig, axes = plt.subplots(
        1, 3, figsize=(10.8, 4.25), sharey=True, gridspec_kw={"width_ratios": [1, 1.5, 1.5]}
    )
    colors = {"fresh": "#006e82", "original": "#a94718"}
    fig.subplots_adjust(left=0.105, right=0.97, top=0.70, bottom=0.16, wspace=0.26)
    fig.text(0.105, 0.95, "Does the extra stop improve reconstructed depth?", fontsize=17, weight="bold")
    fig.text(
        0.105,
        0.86,
        "Same 5×5 model and support on six DTU objects. Positive depth gain favors the full range.",
        fontsize=10,
    )
    percent = 100 * affected.changed_pixels / affected.pixels
    axes[0].barh(y, percent, height=0.36, color="#768c95")
    for i, val in enumerate(percent):
        axes[0].text(val + 0.25, i, f"{val:.1f}%", fontsize=8, va="center")
    axes[0].set_xlim(0, max(percent) * 1.30)
    axes[0].set_xlabel("Non-anchor input pixels (%)")
    axes[0].set_title("Pixels changed by cap", fontsize=11, loc="left", pad=10)
    axes[0].set_yticks(y, [f"Scan {v}" for v in objects])
    axes[0].invert_yaxis()
    geom = response[response.region.isin(["full scan", "object"])]
    lo = min(0, geom.depth_gain_mm.min())
    hi = max(0, geom.depth_gain_mm.max())
    span = max(hi - lo, 1)
    for ax, region, name in zip(
        axes[1:], ["full scan", "object"], ["Measured full scan", "Measured foreground"]
    ):
        values = (
            geom[geom.region == region]
            .pivot(index="scene", columns="group", values="depth_gain_mm")
            .loc[objects]
        )
        ax.axvline(0, color="#35454f", linewidth=1.0)
        ax.hlines(y, values.original, values.fresh, linewidth=1.4, color="#a1a9ad")
        ax.scatter(
            values.original,
            y,
            s=33,
            facecolors="white",
            edgecolors=colors["original"],
            linewidths=1.5,
            label="Original seeds 0–2",
            zorder=3,
        )
        ax.scatter(values.fresh, y, s=34, color=colors["fresh"], label="Fresh seeds 3–5", zorder=4)
        ax.set_xlim(lo - 0.10 * span, hi + 0.12 * span)
        ax.set_xlabel("Capped − full depth MAE (mm)")
        ax.set_title(name, fontsize=11, loc="left", pad=10)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.87),
        frameon=False,
        ncol=2,
        fontsize=8,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    for ax in axes:
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#aeb8bd")
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, color="#88959b", labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e6eaec", linewidth=0.7)
    fig.savefig(folder / "paired_depth.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
