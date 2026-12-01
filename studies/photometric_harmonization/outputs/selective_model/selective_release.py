"""Package inference, prepared training cases and independent geometry evidence separately."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
import zipfile

from field_predictor import digest


def archive(path, entries):
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as tmp:
        partial=Path(tmp.name)
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            seen = set()
            for f, name in entries:
                name = Path(name).as_posix()
                if name not in seen:
                    z.write(f, name)
                    seen.add(name)
        with zipfile.ZipFile(partial) as z:
            assert z.testzip() is None
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return dict(entries=len(seen), bytes=path.stat().st_size, sha256=digest(path))


def build(root):
    out = root / "outputs/selective_model"
    research = root / "outputs/research"
    work = root / "work"
    scripts = Path(__file__).resolve().parent
    names = [
        "field_predictor.py",
        "field_observations.py",
        "replicate_training_seeds.py",
        "geometry_trajectories.py",
        "rescore_teammate.py",
        "summarize_gate.py",
        "verify_selective.py",
    ]
    names += [p.name for p in scripts.glob("selective_*.py")]
    for name in names:
        if (scripts/name).resolve()!=(out/name).resolve():
            shutil.copy2(scripts / name, out / name)
    sample = work / "selective-inputs/scan63/mixed/inputs.npz"
    shutil.copy2(sample, out / "example_inputs.npz")
    public = [
        p
        for p in out.iterdir()
        if p.is_file() and p.suffix not in (".zip",".partial") and p.name != "release.json"
    ]
    model = [(p, p.name) for p in public] + [
        (p, p.relative_to(out)) for p in (out / "training_source").glob("*.py")
    ]
    research_files = list(research.glob("*.py")) + [
        research / "pilot_12_views.json",
        research / "requirements.txt",
        research / "README.md",
    ]
    model += [(p, Path("research") / p.name) for p in research_files]
    example = work / "selective-example-photos"
    model += [
        (p, Path("example_photos") / p.name)
        for p in (*example.glob("*.png"), example / "cameras.json", example / "matcher.json")
    ]
    model += [(p, Path("example_output") / p.name) for p in (example / "checked-frozen").iterdir()]
    model_info = archive(out / "model.zip", model)

    artifacts = []

    def add(p, new=None):
        artifacts.append((p, new if new else p.relative_to(root)))

    for name in ("release.json", "reproduction.zip", "by_seed.csv"):
        add(root / "outputs/gc_ila" / name)
    for p in research_files:
        add(p)
    for s in (63, 83):
        run = work / f"selective-runs-{s}"
        staged = work / f"extension-input-{s}/scan{s}"
        old = work / f"extension-runs-{s}"
        cfg = json.loads((staged / "E3/manifest.json").read_text())["config"]
        add(staged / "E3/manifest.json")
        add(staged / "shared_initialization_xyz_m.npy")
        add(old / "manifest.json")
        for p in (staged / "references").iterdir():
            add(p)
        for v in cfg["training_views"] + cfg["heldout_views"]:
            add(work / f"data/Calibration/cal18/pos_{v:03}.txt")
            for light in set([3, cfg["mixed_lighting"].get(str(v), 3)]):
                add(work / f"data/Rectified/scan{s}/rect_{v:03}_{light}_r5000.png")
        masks = work / f"teammate-scout/data/dtu/scan{s}"
        add(masks / "cameras_sphere.npz")
        for v in cfg["heldout_views"]:
            add(masks / f"mask/{v-1:03}.png")
        for p in (work / f"selective-exports/scan{s}").rglob("*"):
            if p.is_file():
                add(p)
        for p in run.rglob("*"):
            if p.is_file() and (p.suffix in (".npz", ".json", ".ply", ".png")):
                add(p, Path("original_runs") / run.name / p.relative_to(run))
        for k in (0, 1, 2):
            for p in (old / f"seed_{k}/mixed_raw/evaluation_6000").iterdir():
                add(p)
    geo_info = archive(out / "geometry_evidence.zip", artifacts)
    with zipfile.ZipFile(out / "prepared_data.zip") as z:
        pdata = dict(
            entries=len(z.namelist()),
            bytes=(out / "prepared_data.zip").stat().st_size,
            sha256=digest(out / "prepared_data.zip"),
        )
    assert pdata["sha256"] == json.loads((out / "training_replay.json").read_text())["dataset_sha256"]
    (out / "release.json").write_text(
        json.dumps(
            {"model.zip": model_info, "prepared_data.zip": pdata, "geometry_evidence.zip": geo_info},
            indent=2,
        )
    )
    print(model_info, geo_info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
