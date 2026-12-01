"""Package the new inputs, source and frozen reconstructions as an extension of the grid release."""

import argparse
from pathlib import Path
from grid_replication import verify_inputs
from replicate_training_seeds import write_json
from selective_release import archive


def package(root):
    out = root / "outputs/grid_replication"
    work = root / "work"
    scripts = Path(__file__).resolve().parent
    release = [
        (p, Path("scripts") / p.name)
        for p in [
            *scripts.glob("grid_replication*.py"),
            scripts / "target_grid_score.py",
            scripts / "selective_release.py",
        ]
    ]
    trajectories = []

    def add(path, entries):
        entries.append((path, path.relative_to(root)))

    for path in out.iterdir():
        if path.suffix in (".csv", ".md", ".json", ".png") and path.name != "release.json":
            add(path, release)
    add(root / "outputs/target_grid/release.json", release)
    for scene in (63, 83):
        inputs, _, _ = verify_inputs(root, scene)
        add(work / f"target-grid-runs-{scene}/manifest.json", release)
        for folder in map(Path, inputs.values()):
            for path in folder.rglob("*"):
                if path.is_file():
                    add(path, release)
        add(work / f"grid-replication-arms-{scene}.json", trajectories)
        for path in (work / f"grid-replication-runs-{scene}").rglob("*"):
            if path.is_file():
                add(path, trajectories)
    meta = {
        "replication.zip": archive(out / "replication.zip", release),
        "fresh_runs.zip": archive(out / "fresh_runs.zip", trajectories),
    }
    write_json(out / "release.json", meta)
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    package(p.parse_args().root.resolve())
