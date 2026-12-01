"""Repeat every fit in a fresh directory using only the frozen observation archives."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import numpy as np
import torch
from replicate_training_seeds import read_json, write_json
from target_grid import fit_one, SIZES


def copy_inputs(root, scratch, scene):
    for part, names in (
        ("field-observations", ("targets.npz", "manifest.json")),
        ("selective-inputs", ("inputs.npz", "provenance.json")),
    ):
        rel = Path(f"work/{part}/scan{scene}/mixed")
        (scratch / rel).mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copy2(root / rel / name, scratch / rel / name)


def replay(root):
    results = []
    with TemporaryDirectory(dir=root / "work", prefix="grid-refit-") as temporary:
        scratch = Path(temporary)
        out = scratch / "outputs/target_grid"
        out.mkdir(parents=True)
        shutil.copy2(root / "outputs/target_grid/protocol.md", out)
        for scene in (63, 83):
            copy_inputs(root, scratch, scene)
            for size in SIZES:
                fit_one(scratch, scene, size)
                p = Path(f"work/target-grid-exports/scan{scene}/oracle_{size}/predicted")
                old, new = [read_json(base / p / "fit.json") for base in (root, scratch)]
                images = [f"{v:03}.png" for v in old["views"]]
                assert all(old["files"][name] == new["files"][name] for name in images)
                assert old["history"] == new["history"] and old["sources"] == new["sources"]
                with np.load(root / p / "multipliers.npz") as a, np.load(
                    scratch / p / "multipliers.npz"
                ) as b:
                    for k in a.files:
                        np.testing.assert_array_equal(a[k], b[k])
                results.append(
                    dict(
                        scene=scene,
                        size=size,
                        identical_pngs=len(images),
                        exact_multiplier_tensors=True,
                        exact_loss_history=True,
                    )
                )
    write_json(root / "outputs/target_grid/fit_replay.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    torch.set_num_threads(2)
    replay(p.parse_args().root)
