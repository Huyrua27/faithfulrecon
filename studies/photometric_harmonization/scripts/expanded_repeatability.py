"""Quantify residual 3DGS variability using the two identical-input ablation scenes."""

import argparse
from pathlib import Path

import pandas as pd

from expanded_geometry import location, SCENES
from replicate_training_seeds import read_json


def main(root):
    dest = root / "outputs/expanded_preprocessing"
    all_seeds = pd.read_csv(dest / "geometry_by_seed.csv")
    runs = pd.read_csv(dest / "reconstructions.csv")
    results = []
    for scene in SCENES[:2]:
        manifest = read_json(root / f"work/tone-exports/scan{scene}/manifest.json")
        assert manifest["images"]["tone_no_color"] == manifest["images"]["selective"]
        first, second = ["selective", "tone_no_color"]
        training = {}
        for arm in (first, second):
            training[arm] = read_json(location(root, scene, arm) / "manifest.json")["input_hashes"][arm]
        assert training[first] == training[second]
        base = runs[(runs.scene == scene) & (runs.arm == first)].set_index("seed")
        repeat = runs[(runs.scene == scene) & (runs.arm == second)].set_index("seed")
        for region in ("full scan", "object"):
            group = all_seeds.query("scene==@scene and region==@region")
            a, b = [group[group.arm == arm].set_index("seed") for arm in (first, second)]
            for seed in (0, 1, 2):
                results.append(
                    dict(
                        scene=scene,
                        region=region,
                        seed=seed,
                        same_checkpoint=base.loc[seed, "checkpoint"] == repeat.loc[seed, "checkpoint"],
                        depth_delta_mm=b.loc[seed, "mae_mm"] - a.loc[seed, "mae_mm"],
                        opacity_delta=b.loc[seed, "opacity20"] - a.loc[seed, "opacity20"],
                        coverage_delta_pp=100 * (b.loc[seed, "coverage"] - a.loc[seed, "coverage"]),
                    )
                )
    frame = pd.DataFrame(results)
    assert len(frame) == 12
    frame.to_csv(dest / "identical_input_repeatability.csv", index=False)
    print(frame.groupby("region").depth_delta_mm.agg(["min", "max", lambda x: x.abs().mean()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
