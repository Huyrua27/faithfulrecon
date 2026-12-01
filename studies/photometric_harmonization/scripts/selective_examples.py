"""Show the same non-anchor view on both evaluation objects and its local multipliers."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def plot(root):
    view = 7
    fig, axs = plt.subplots(
        2, 5, figsize=(12.7, 4.9), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1, 0.77, 1]}
    )
    for row, scene in enumerate((63, 83)):
        p = root / f"work/selective-exports/scan{scene}/selective/predicted"
        with np.load(p / "gates.npz") as z:
            idx = z["ids"].tolist().index(view)
            local = z["local_multiplier"][idx, 0]
        with np.load(root / f"work/selective-inputs/scan{scene}/mixed/inputs.npz") as z:
            raw = z["raw"][idx]
        with np.load(root / f"work/field-observations/scan{scene}/mixed/targets.npz") as z:
            target = z["canonical"][idx]
        output = np.asarray(Image.open(p / f"{view:03}.png"))
        change = np.abs(output.astype(float) - raw).mean(-1)
        for col, x in enumerate((raw, output, target)):
            axs[row, col].imshow(x)
        axs[row, 3].imshow(local, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        axs[row, 4].imshow(change, cmap="magma", vmin=0, vmax=16)
        axs[row, 0].set_ylabel(f"DTU {scene}", fontweight="bold")
        for ax in axs[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ax, title in zip(
        axs[0],
        (
            "Mixed-light input",
            "Network output",
            "Canonical target",
            "5 × 5 local multiplier",
            "Mean absolute change",
        ),
    ):
        ax.set_title(title, fontsize=11)
    for col, ticks, label, cmap in (
        (3, [0, 0.5, 1], "Multiplier", "viridis"),
        (4, [0, 8, 16], "8-bit RGB codes, capped at 16", "magma"),
    ):
        cb = fig.colorbar(
            axs[1, col].images[0],
            ax=axs[:, col],
            location="bottom",
            ticks=ticks,
            shrink=0.88,
            aspect=20,
            pad=0.03,
        )
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=8)
    fig.suptitle("Selective correction on camera 7 under physical light 0", fontsize=15)
    fig.savefig(root / "outputs/selective_model/examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
