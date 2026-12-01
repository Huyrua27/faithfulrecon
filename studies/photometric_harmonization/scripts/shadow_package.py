"""Archive the correction weights, inference inputs, published images and geometry evidence."""

import argparse
from pathlib import Path

from replicate_training_seeds import read_json, write_json
from selective_release import archive
from shadow_geometry import SCENES, ARMS, location


def main(root):
    out = root / "outputs/shadow_brightening"
    assert read_json(out / "geometry_verdict.json")["reconstructions"] == 72
    entries = []

    def include(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        entries.append((path, path.relative_to(root)))

    for path in sorted(out.rglob("*")):
        if (
            path.is_file()
            and path.suffix.lower() in {".md", ".png", ".jpg", ".csv", ".json", ".py", ".pt", ".log", ".npz"}
            and path.name != "release.json"
        ):
            include(path)
    for folder in (root / "outputs/fresh_scene_staging", root / "outputs/research"):
        for path in sorted(folder.iterdir()):
            if path.suffix in (".md", ".json", ".csv", ".py", ".txt", ".jpg"):
                include(path)
    for p in (
        "outputs/selective_model/selective.pt",
        "outputs/tone_residual/tone_residual.pt",
        "outputs/tone_residual/validation.csv",
        "outputs/tone_residual/training.json",
        "outputs/tone_residual/protocol.md",
        "outputs/expanded_preprocessing/release.json",
    ):
        include(root / p)
    scripts = Path(__file__).resolve().parent
    deps = (
        "stage_scene_split",
        "stage_survey_masks",
        "prepare_survey_scene",
        "audit_survey_scene",
        "survey_reference_calibration",
        "gate_baselines",
        "field_observations",
        "field_predictor",
        "selective_inputs",
        "selective_data",
        "selective_model",
        "selective_geometry",
        "selective_release",
        "tone_residual",
        "geometry_trajectories",
        "replicate_training_seeds",
        "rescore_teammate",
        "target_grid_score",
        "target_grid",
        "summarize_gate",
    )
    for path in sorted([*scripts.glob("shadow_*.py"), *(scripts / (dep + ".py") for dep in deps)]):
        if not path.is_file():
            raise FileNotFoundError(path)
        entries.append((path, Path("scripts") / path.name))

    for scene in SCENES:
        s = f"scan{scene}"
        w = root / "work"
        src = w / f"extension-input-{scene}" / s
        for path in (
            src / "E3/manifest.json",
            src / "shared_initialization_xyz_m.npy",
            w / f"field-observations/{s}/mixed/manifest.json",
            w / f"field-observations/{s}/mixed/targets.npz",
            w / f"selective-inputs/{s}/mixed/inputs.npz",
            w / f"selective-inputs/{s}/mixed/provenance.json",
            w / f"shadow-exports/{s}/manifest.json",
            w / f"shadow-exports/{s}/nodes.npz",
        ):
            include(path)
        for folder in (src / "references", w / f"object-masks/{s}"):
            for path in folder.rglob("*"):
                if path.is_file():
                    include(path)
        for arm in ARMS:
            run = location(root, scene, arm)
            for name in ("manifest.json", "inputs.json", "complete.json"):
                include(run / name)
            for file in (w / f"shadow-exports/{s}" / arm / "predicted").glob("*.png"):
                include(file)
            for seed in (0, 1, 2):
                train = run / f"seed_{seed}" / arm
                include(train / "training.json")
                include(train / "evaluation_6000/metrics.json")
    name = "shadow_evidence.zip"
    result = archive(out / name, entries)
    write_json(out / "release.json", {name: result})
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root.resolve())
