import argparse
import json
from pathlib import Path

import numpy as np


def compare_pair(raw, local):
    reference = raw["scan"]
    np.testing.assert_equal(reference, local["scan"])
    common = np.isfinite(reference) & (reference > 0)
    supported = int(common.sum())
    for model in (raw, local):
        common &= np.isfinite(model["depth"]) & (model["depth"] > 0)
        for key in ("premature_0.01", "premature_0.02", "premature_0.04"):
            common &= np.isfinite(model[key])
    ref = reference[common].astype(float)
    delta_error = abs(local["depth"][common] - ref) - abs(raw["depth"][common] - ref)
    delta_opacity = {}
    for mm in (10, 20, 40):
        key = f"premature_{mm / 1000:.2f}"
        delta = local[key][common].astype(float) - raw[key][common]
        delta_opacity[f"opacity_delta_{mm}mm"] = float(delta.mean())
        if mm == 20:
            foreground = delta
    better_depth = delta_error < 0
    higher_opacity = foreground > 0
    return {
        "scan_supported": supported,
        "common_rays": len(ref),
        "fraction_better_depth": float(better_depth.mean()),
        "fraction_both_all": float((better_depth & higher_opacity).mean()),
        "fraction_higher_opacity_given_better_depth": float(higher_opacity[better_depth].mean()),
        "fraction_over_1mm_and_0.01_all": float(((delta_error < -0.001) & (foreground > 0.01)).mean()),
        **delta_opacity,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare archived raw and global + local geometry maps on identical rays.")
    parser.add_argument("archive", type=Path, help="Path to the seed-replication run directory")
    args = parser.parse_args()
    rows = []
    for seed in (0, 1, 2):
        folder = args.archive / ("seed_0_recheck" if seed == 0 else f"seed_{seed}")
        for camera in (12, 19, 28):
            filename = Path(f"geometry_{camera:03}.npz")
            if seed:
                filename = Path("evaluation") / filename
            with np.load(folder / "mixed_raw" / filename) as raw, np.load(folder / "global_local" / filename) as local:
                rows.append({"seed": seed, "camera": camera, **compare_pair(raw, local)})
    metrics = [key for key in rows[0] if key.startswith(("fraction_", "opacity_delta_"))]
    def average(group):
        return {k: round(float(np.mean([row[k] for row in group])), 8) for k in metrics}
    result = {
        "per_seed": {str(seed): average([row for row in rows if row["seed"] == seed]) for seed in (0, 1, 2)},
        "equal_camera_seed_mean": average(rows),
        "per_camera_seed": rows,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

