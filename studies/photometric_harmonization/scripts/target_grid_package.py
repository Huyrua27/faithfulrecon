"""Collect the frozen inputs, executable experiment and independently verifiable outputs."""

import argparse
from pathlib import Path
from replicate_training_seeds import write_json
from selective_release import archive


def package(root):
    out = root / "outputs/target_grid"
    work = root / "work"
    src = Path(__file__).resolve().parent
    sources = [
        *src.glob("target_grid*.py"),
        *(
            src / name
            for name in (
                "field_predictor.py",
                "selective_data.py",
                "selective_geometry.py",
                "geometry_trajectories.py",
                "replicate_training_seeds.py",
                "rescore_teammate.py",
                "summarize_gate.py",
                "selective_release.py",
            )
        ),
    ]
    reproduce = [(p, Path("scripts") / p.name) for p in sources]
    evidence = []

    def add(p):
        reproduce.append((p, p.relative_to(root)))

    def observed(p):
        evidence.append((p, p.relative_to(root)))

    for p in out.glob("*"):
        if p.suffix in (".md", ".csv", ".json", ".png") and p.name != "release.json":
            add(p)
    old = root / "outputs/selective_model"
    for name in ("release.json", "model.zip", "geometry_audit.json"):
        add(old / name)
    research = root / "outputs/research"
    for p in [
        *research.glob("*.py"),
        research / "requirements.txt",
        research / "README.md",
        research / "pilot_12_views.json",
    ]:
        add(p)
    for scene in (63, 83):
        staged = work / f"extension-input-{scene}/scan{scene}"
        add(staged / "E3/manifest.json")
        add(staged / "shared_initialization_xyz_m.npy")
        add(work / f"extension-runs-{scene}/manifest.json")
        for p in (staged / "references").glob("*"):
            add(p)
        from replicate_training_seeds import read_json

        cfg = read_json(staged / "E3/manifest.json")["config"]
        mask = work / f"teammate-scout/data/dtu/scan{scene}"
        add(mask / "cameras_sphere.npz")
        for v in cfg["heldout_views"]:
            add(mask / f"mask/{v-1:03}.png")
        for v in cfg["training_views"] + cfg["heldout_views"]:
            add(work / f"data/Calibration/cal18/pos_{v:03}.txt")
            for light in {3, cfg["mixed_lighting"].get(str(v), 3)}:
                add(work / f"data/Rectified/scan{scene}/rect_{v:03}_{light}_r5000.png")
        for part, names in (
            ("field-observations", ("targets.npz", "manifest.json")),
            ("selective-inputs", ("inputs.npz", "provenance.json")),
        ):
            for name in names:
                add(work / f"{part}/scan{scene}/mixed" / name)
        observed(work / f"target-grid-arms-{scene}.json")
        for directory in (
            work / f"target-grid-exports/scan{scene}",
            work / f"target-grid-runs-{scene}",
        ):
            for p in directory.rglob("*"):
                if p.is_file():
                    observed(p)
    release = {
        "reproduction.zip": archive(out / "reproduction.zip", reproduce),
        "runs.zip": archive(out / "runs.zip", evidence),
    }
    write_json(out / "release.json", release)
    print(release)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    package(p.parse_args().root)
