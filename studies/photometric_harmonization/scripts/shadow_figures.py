"""Plot per-object depth changes and photograph the same training view under each correction."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from shadow_geometry import SCENES


def main(root):
    out = root / "outputs/shadow_brightening"
    data = pd.read_csv(out / "comparisons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.8), sharex=True, sharey=True, layout="constrained")
    contrasts = (
        ("direct_one", "current", "Direct ±1 vs. current", "#335f85", "o"),
        ("direct_two", "direct_one", "Direct +2 vs. direct ±1", "#aa5830", "s"),
        ("direct_two", "raw", "Direct +2 vs. raw", "#367460", "^"),
    )
    for ax, region, title in zip(
        axes, ("full scan", "object"), ("All measured scan rays", "Object foreground")
    ):
        ax.axvline(0, lw=0.8, color="#27333b")
        ax.axvline(2, lw=1, ls="--", color="#78858f", label="2 mm depth criterion")
        for offset, (candidate, reference, label, color, marker) in zip((-0.22, 0, 0.22), contrasts):
            sel = data[
                (data.region == region) & (data.candidate == candidate) & (data.reference == reference)
            ]
            values = sel.set_index("scene").loc[list(SCENES)].depth_gain_mm
            ax.scatter(
                values,
                np.arange(len(SCENES)) + offset,
                s=38,
                color=color,
                marker=marker,
                label=label,
                zorder=3,
            )
        ax.set_title(title)
        ax.set_xlabel("Decrease in depth MAE (mm)")
        ax.grid(axis="y", color="#e3e8eb")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(np.arange(len(SCENES)), [f"DTU {s}" for s in SCENES])
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.suptitle("Shadow correction on six fresh DTU objects", fontweight="bold")
    fig.savefig(out / "depth_effects.png", dpi=165)
    plt.close(fig)

    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from data import DTU

    scene, view = SCENES[0], 7
    folder = root / f"work/shadow-exports/scan{scene}"
    images = []
    for arm in ("raw", "current", "direct_one", "direct_two"):
        with Image.open(folder / arm / f"predicted/{view:03}.png") as im:
            images.append(np.array(im))
    images.append(DTU(root / "work/data", scene, 320).image(view, 3)[0])
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.4), layout="constrained")
    for ax, im, label in zip(
        axes,
        images,
        ("Raw", "Current curve", "Direct ±1 stop", "Direct −1/+2 stops", "Canonical target"),
    ):
        ax.imshow(im)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"DTU {scene} · camera {view}", fontweight="bold")
    fig.savefig(out / "fixed_view.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root.resolve())
