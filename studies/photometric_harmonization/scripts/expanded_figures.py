"""Visualize the signed per-scene effects and one fixed-camera transfer example."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from expanded_geometry import SCENES


def main(root):
    dest = root / "outputs/expanded_preprocessing"
    pairs = pd.read_csv(dest / "comparisons.csv").query("candidate=='tone_residual'")
    canonical = pd.read_csv(dest / "canonical_comparisons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, region, title in zip(
        axes, ("full scan", "object"), ("All measured rays", "Object foreground")
    ):
        ax.axvline(0, color="#343c44", lw=0.9)
        ax.axvline(2, color="#71838b", ls="--", lw=1, label="2 mm depth criterion")
        for data, ref, shift, color, marker, label in (
            (pairs, "raw", -0.20, "#247899", "o", "Signed correction vs. raw"),
            (pairs, "selective", 0.0, "#b95f35", "o", "Signed correction vs. frozen 5×5"),
            (canonical, "raw", 0.20, "#257050", "^", "True canonical photos vs. raw"),
        ):
            selection = (
                data[(data.reference == ref) & (data.region == region)]
                .set_index("scene")
                .loc[list(SCENES)]
            )
            yy = np.arange(len(SCENES)) + shift
            ax.scatter(selection.depth_gain_mm, yy, color=color, marker=marker, s=40, label=label, zorder=3)
        ax.set_title(title)
        ax.grid(axis="y", color="#e6e9ed")
        ax.set_xlabel("Decrease in depth MAE (mm)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(np.arange(len(SCENES)), [f"DTU {s}" for s in SCENES])
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.suptitle("How the input photographs change reconstructed depth", weight="bold")
    fig.savefig(dest / "depth_effects.png", dpi=180)
    plt.close(fig)

    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from data import DTU

    view, scene = 7, 40
    exp = root / f"work/tone-exports/scan{scene}"
    ims = [
        np.asarray(Image.open(exp / arm / f"predicted/{view:03}.png"))
        for arm in ("raw", "selective", "tone_residual")
    ]
    ims.append(DTU(root / "work/data", scene, 320).image(view, 3)[0])
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.5), layout="constrained")
    for ax, im, title in zip(
        axes, ims, ("Raw mixed light", "Frozen selective 5×5", "Signed tone residual", "Canonical target")
    ):
        ax.imshow(im)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("DTU 40 · Training camera 7", weight="bold")
    fig.savefig(dest / "fixed_view.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
