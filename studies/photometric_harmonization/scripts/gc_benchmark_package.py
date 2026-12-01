"""Ship only new or changed members over the verified shadow-cap evidence archive, then replay."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from gc_benchmark_check import BASELINES, SCENES, hash_file

PARENT = "outputs/shadow_cap/shadow_cap_evidence.zip"
PARENT_HASH = "9aed1a2aa880a1cbd88d4df34d93ecbfc13098feaacc5a3b495441d29c2c3581"
DELTA = "gc_benchmark_delta.zip"
INDEX = "GC_DELTA_MANIFEST.json"
EXCLUDED = {DELTA, "release.json", "release_replay.json"}


def sources(folder):
    pending = {p.stem for p in folder.glob("gc_benchmark_*.py")}
    pending.update(("gc_ila", "run_gc_ila", "validate_gc_ila"))
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = folder / (name + ".py")
        seen.add(name)
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            mods = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            )
            for module in mods:
                item = module.split(".")[0]
                if (folder / (item + ".py")).is_file() and item not in seen:
                    pending.add(item)
    return sorted(folder / (name + ".py") for name in seen)


def candidates(root):
    out = root / "outputs/gc_benchmark"
    paths = {}

    def add(p):
        if not p.is_file():
            raise FileNotFoundError(p)
        paths[p.relative_to(root).as_posix()] = p

    for p in out.iterdir():
        if (
            p.is_file()
            and p.name not in EXCLUDED
            and p.suffix.lower() in (".csv", ".json", ".md", ".png", ".pdf", ".txt", ".svg")
        ):
            add(p)
    for p in (out / "retries").rglob("*.log"):
        add(p)
    for p in sources(Path(__file__).resolve().parent):
        paths["scripts/" + p.name] = p
    # Include the verified image-input release member-by-member. Overlapping
    # original photos/calibration are inherited from the parent exactly once.
    input_release = json.loads((out / "input_release.json").read_text())
    source_zip = out / input_release["file"]
    assert hash_file(source_zip) == input_release["sha256"]
    with ZipFile(source_zip) as z:
        input_index = json.loads(z.read("input_sha256.json"))
    for name, digest in input_index.items():
        path = paths.get(name, root / name)
        assert hash_file(path) == digest, name
        paths[name] = path
    for rel in (
        "work/gc-ila-scan63/manifest.json",
        "work/gaussian-splatting/train.py",
        "work/gaussian-splatting/LICENSE.md",
        "outputs/shadow_cap/release.json",
        "outputs/gc_ila/report.md",
        "outputs/gc_ila/protocol.md",
        "outputs/gc_ila/implementation_checks.json",
        "outputs/gc_ila/paired_comparisons.csv",
        "outputs/teammate_extension/archive_review.md",
        "outputs/teammate_extension/drive_sources.json",
        "work/teammate-scout/colab_v3_causal.ipynb",
        "work/teammate-scout/results/v3/v3_final.csv",
        "work/teammate-scout/results/v5/v5_final.csv",
    ):
        add(root / rel)
    for scene in SCENES:
        add(root / f"work/shadow-runs/scan{scene}/raw/manifest.json")
        for p in (root / f"work/gc-benchmark-inputs/scan{scene}").rglob("*"):
            if p.is_file() and p.suffix not in (".part", ".tmp"):
                add(p)
        for variant in BASELINES:
            for group, start in (("original", 0), ("fresh", 3)):
                run = root / f"work/gc-benchmark-runs/scan{scene}/{variant}/{group}"
                for name in ("manifest.json", "train_gc.py", "complete.json"):
                    add(run / name)
                for seed in range(start, start + 3):
                    job = run / f"seed_{seed}/{variant}"
                    for name in (
                        "training.json",
                        "train.log",
                        "model/alignment.json",
                        "model/cameras.json",
                        "model/exposure.json",
                        "model/input.ply",
                        "model/cfg_args",
                        "model/point_cloud/iteration_6000/point_cloud.ply",
                        "evaluation_6000/metrics.json",
                    ):
                        add(job / name)
                    for view in (12, 19, 28):
                        for template in ("geometry_{:03}.npz", "render_{:03}.png"):
                            add(job / "evaluation_6000" / template.format(view))
    logs = root / "work/gc-benchmark-runs/logs"
    for p in logs.rglob("*"):
        if p.is_file():
            add(p)
    return paths


def store_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def package(root):
    out = root / "outputs/gc_benchmark"
    for name in (
        "geometry_verdict.json",
        "independent_check.json",
        "geometry_audit.json",
        "reproduce.md",
        "historical_context.md",
        "report.md",
        "paired_depth.png",
    ):
        if not (out / name).is_file():
            raise FileNotFoundError(out / name)
    base = root / PARENT
    assert hash_file(base) == PARENT_HASH
    with ZipFile(base) as z:
        parent_index = json.loads(z.read("ARCHIVE_MANIFEST.json"))["members"]
    files = candidates(root)
    added, reused = {}, {}
    tmp = out / (DELTA + ".partial")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=3, allowZip64=True) as bundle:
        for key, path in sorted(files.items()):
            item = dict(bytes=path.stat().st_size, sha256=hash_file(path))
            if key in parent_index and parent_index[key]["sha256"] == item["sha256"]:
                reused[key] = item
            else:
                added[key] = item
                method = ZIP_STORED if path.suffix in (".npz", ".png", ".zip", ".jpg") else ZIP_DEFLATED
                bundle.write(path, key, compress_type=method, compresslevel=3)
        inventory = dict(
            format=1,
            parent=dict(path=PARENT, sha256=PARENT_HASH, bytes=base.stat().st_size),
            cohort=dict(new_gc=72, reused_capped=36),
            included=added,
            explicit_unchanged_parent_sources=reused,
        )
        bundle.writestr(INDEX, json.dumps(inventory, sort_keys=True, separators=(",", ":")))
    with ZipFile(tmp) as z:
        assert len(z.namelist()) == len(added) + 1 and set(z.namelist()) == set(added) | {INDEX}
        for name, item in added.items():
            with z.open(name) as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"], name
    tmp.replace(out / DELTA)
    release = dict(
        delta=dict(
            filename=DELTA,
            sha256=hash_file(out / DELTA),
            bytes=(out / DELTA).stat().st_size,
            new_members=len(added),
            indexed_parent_source_members=len(reused),
        ),
        parent=inventory["parent"],
        new_gc_checkpoints=72,
        reused_capped_checkpoints=36,
    )
    store_json(out / "release.json", release)
    return release


def extract(z, folder, exclude=(), skip=None):
    for member in z.infolist():
        name = PurePosixPath(member.filename)
        if name.is_absolute() or ".." in name.parts or "\\" in member.filename or ":" in member.filename:
            raise ValueError(f"Invalid member {member.filename}")
        if member.filename in exclude or (skip is not None and skip(member.filename)):
            continue
        path = folder.joinpath(*name.parts)
        if member.is_dir():
            path.mkdir(parents=True, exist_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with z.open(member) as inp, path.open("wb") as dst:
            shutil.copyfileobj(inp, dst)


def restore(root, stage, for_training=False):
    out = root / "outputs/gc_benchmark"
    base = root / PARENT
    release = json.loads((out / "release.json").read_text())
    assert hash_file(out / DELTA) == release["delta"]["sha256"] and hash_file(base) == PARENT_HASH
    if stage.exists() and any(stage.iterdir()):
        raise FileExistsError(f"Use a new, empty restoration directory: {stage}")
    stage.mkdir(parents=True, exist_ok=True)
    with ZipFile(base) as parent:
        extract(
            parent,
            stage,
            ("ARCHIVE_MANIFEST.json",),
            (lambda name: name.startswith("work/gaussian-splatting/")) if for_training else None,
        )
    archived_base = stage / PARENT
    try:
        os.link(base, archived_base)
    except OSError:
        shutil.copyfile(base, archived_base)

    def skip_trained_outputs(name):
        # Keep locked design, provenance and underlying raw mask sources.
        return name.startswith(("work/gc-benchmark-runs/", "work/gaussian-splatting/")) or (
            name.startswith("outputs/gc_benchmark/")
            and PurePosixPath(name).name
            not in (
                "protocol.md",
                "historical_context.md",
                "teammate_v3_context.csv",
                "historical_source_hashes.json",
                "input_methods.md",
                "reproduce.md",
            )
        )

    with ZipFile(out / DELTA) as overlay:
        extract(overlay, stage, (INDEX,), skip_trained_outputs if for_training else None)
    return release


def replay(root):
    out = root / "outputs/gc_benchmark"
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_THREADING_LAYER="SEQUENTIAL",
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
    )
    with TemporaryDirectory(prefix="gcb-") as tmp:
        stage = Path(tmp)
        release = restore(root, stage)
        relocated = stage / "outputs/gc_benchmark"
        expected = json.loads((out / "geometry_verdict.json").read_text())
        figure_tables = ("runtime.csv", "leave_one_object_out.csv")
        numeric_files = sorted(
            [name for name in expected["file_sha256"] if name.endswith(".csv")] + list(figure_tables)
        )
        for name in (
            *expected["file_sha256"],
            *figure_tables,
            "geometry_verdict.json",
            "independent_check.json",
            "paired_depth.png",
        ):
            path = relocated / name
            assert path.parent == relocated
            path.unlink()
        for script, args in [
            ("gc_benchmark_history.py", ()),
            ("gc_benchmark_score.py", ()),
            ("gc_benchmark_check.py", ("--crosscheck",)),
            ("gc_benchmark_figure.py", ()),
        ]:
            subprocess.run(
                [sys.executable, stage / "scripts" / script, str(stage), *args],
                cwd=stage,
                env=env,
                check=True,
            )
        actual = json.loads((relocated / "geometry_verdict.json").read_text())
        assert actual == expected
        for name in numeric_files:
            assert hash_file(relocated / name) == hash_file(out / name), name
        assert json.loads((out / "independent_check.json").read_text()) == json.loads(
            (relocated / "independent_check.json").read_text()
        )
        assert hash_file(relocated / "paired_depth.png") == hash_file(out / "paired_depth.png")
    evidence = dict(
        replayed_from_fresh_directory=True,
        parent_sha256=PARENT_HASH,
        delta_sha256=release["delta"]["sha256"],
        reused_36_and_new_72_models_verified=True,
        official_verdict_equal=True,
        independent_check_equal=True,
        byte_identical_csv_files=numeric_files,
        paired_depth_figure_byte_identical=True,
        historical_teammate_pairs_recomputed=36,
    )
    store_json(out / "release_replay.json", evidence)
    return evidence


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("package", "replay", "both", "restore", "restore-inputs"))
    p.add_argument("--destination", type=Path)
    a = p.parse_args()
    if a.action.startswith("restore"):
        if a.destination is None:
            p.error("--destination must name a new empty directory")
        restore(a.root.resolve(), a.destination.resolve(), a.action == "restore-inputs")
    if a.action in ("package", "both"):
        print(package(a.root.resolve()), flush=True)
    if a.action in ("replay", "both"):
        print(replay(a.root.resolve()), flush=True)
