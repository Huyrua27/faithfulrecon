"""Bundle the data manifests, fitted preprocessing weights, per-run metadata, code and tables."""

import argparse
from pathlib import Path

from expanded_geometry import SCENES, arms, location
from replicate_training_seeds import read_json, write_json
from selective_release import archive


def build(root):
    out = root / "outputs/expanded_preprocessing"
    assert read_json(out / "verdict.json")["models"] == 60
    entries = []

    def include(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        entries.append((path, path.relative_to(root)))

    for dirname in (
        "expanded_preprocessing",
        "scene_expansion",
        "tone_residual",
        "tone_guides",
        "research",
    ):
        folder = root / "outputs" / dirname
        for path in folder.iterdir():
            if (
                path.suffix in (".md", ".csv", ".json", ".png", ".pt", ".py", ".txt", ".ipynb")
                and path.name != "release.json"
            ):
                include(path)
    include(root / "outputs/selective_model/selective.pt")
    include(root / "outputs/selective_model/release.json")
    for path in (root / "outputs/tone_residual/source").glob("*.py"):
        include(path)
    for family in ("tone-replay", "tone-guide-replay"):
        include(root / "work" / family / "training.json")
    scripts = Path(__file__).resolve().parent
    files = [*scripts.glob("expanded_*.py"), *scripts.glob("tone_*.py")]
    dependencies = (
        "stage_scene_split",
        "stage_survey_masks",
        "prepare_survey_scene",
        "audit_survey_scene",
        "survey_reference_calibration",
        "gate_baselines",
        "field_predictor",
        "field_observations",
        "selective_inputs",
        "selective_geometry",
        "selective_data",
        "selective_model",
        "geometry_trajectories",
        "replicate_training_seeds",
        "rescore_teammate",
        "target_grid",
        "target_grid_score",
        "summarize_gate",
        "selective_release",
    )
    for p in [*files, *(scripts / (n + ".py") for n in dependencies)]:
        assert p.is_file()
        entries.append((p, Path("scripts") / p.name))
    for scene in SCENES:
        work = root / "work"
        s = f"scan{scene}"
        src = work / f"extension-input-{scene}" / s
        for p in (
            src / "E3/manifest.json",
            src / "references/reference_metrics.json",
            work / f"object-masks/{s}/provenance.json",
            work / f"tone-exports/{s}/manifest.json",
            work / f"tone-guide-exports/{s}/manifest.json",
            work / f"selective-inputs/{s}/mixed/provenance.json",
            work / f"field-observations/{s}/mixed/manifest.json",
            work / f"extension-base/{s}/photos.json",
        ):
            include(p)
        for name in (*arms(scene), "canonical"):
            run = location(root, scene, name)
            include(run / "manifest.json")
            include(run / "complete.json")
            for seed in (0, 1, 2):
                model = run / f"seed_{seed}" / name
                include(model / "training.json")
                include(model / "evaluation_6000/metrics.json")
    name = "six_scene_evidence.zip"
    result = archive(out / name, entries)
    write_json(out / "release.json", {name: result})
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root.resolve())
