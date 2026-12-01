"""Replay the official CHROMA forward pass, or archive and verify matched reconstruction evidence."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from published_chroma_runs import (
    EXPORTER,
    REVISION,
    SCENES,
    SEEDS,
    WEIGHTS,
    require,
    SCRIPTS,
)
from replicate_training_seeds import read_json, sha256, write_json

OUT = Path("outputs/published_comparison")
ZIP = "chroma_reconstructions.zip"
INDEX = "CHROMA_CONTENTS.json"
PARENT = "9aed1a2aa880a1cbd88d4df34d93ecbfc13098feaacc5a3b495441d29c2c3581"
GC_PARENT = "84f4c832d769ffac489e4da131d13978c0e17a36065689119233350098e1cd7c"


def copy_input(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)


def replay(root):
    work = root / "work"
    require(
        sha256(work / "chroma-final.pth") == WEIGHTS
        and sha256(SCRIPTS / "chroma_comparator.py") == EXPORTER,
        "Wrong selected checkpoint/exporter",
    )
    # The clone starts clean, without local source/untracked changes, and the new
    # export directory never contains any previous predictions or corrections.
    with TemporaryDirectory(dir=work, prefix="independent-chroma-forward-") as name:
        stage = Path(name)
        new = stage / "work"
        new.mkdir()
        repo = new / "chroma-reference"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--local",
                "--no-checkout",
                str(work / "chroma-reference"),
                str(repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "checkout", "--quiet", "--detach", REVISION],
            check=True,
        )
        copy_input(work / "chroma-final.pth", new / "chroma-final.pth")
        for path in (root / "outputs/research").glob("*.py"):
            copy_input(path, stage / "outputs/research" / path.name)
        script = stage / "scripts/chroma_comparator.py"
        copy_input(SCRIPTS / "chroma_comparator.py", script)
        inputs, support = [], {}
        for scene in (*SCENES, 63):
            local = Path(f"extension-input-{scene}/scan{scene}")
            src = work / local
            cfg = read_json(src / "E3/manifest.json")["config"]
            inputs.append(new / local)
            for item in ("E3/manifest.json", "shared_initialization_xyz_m.npy"):
                copy_input(src / item, new / local / item)
            for v in cfg["training_views"]:
                copy_input(
                    src / f"E3/raw/{v:03}.png", new / local / f"E3/raw/{v:03}.png"
                )
                for entry in (
                    f"Calibration/cal18/pos_{v:03}.txt",
                    f"Rectified/scan{scene}/rect_{v:03}_{cfg['canonical_light']}_r5000.png",
                ):
                    copy_input(work / "data" / entry, new / "data" / entry)
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                [str(work / "chroma-vendor"), str(work / "vendor")]
            ),
            OMP_NUM_THREADS="1",
            MKL_THREADING_LAYER="SEQUENTIAL",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        subprocess.run(
            [sys.executable, "-u", str(script), str(stage), *map(str, inputs)],
            cwd=stage,
            env=env,
            check=True,
        )
        for s in (*SCENES, 63):
            rel = Path(f"chroma-exports/scan{s}")
            compared = {}
            for item in sorted((new / rel).rglob("*")):
                if not item.is_file():
                    continue
                key = item.relative_to(new / rel).as_posix()
                actual = sha256(item)
                expected = sha256(work / rel / key)
                require(actual == expected, f"Forward replay differs: {s}/{key}")
                compared[key] = actual
            require(
                len([k for k in compared if k.startswith("input/images/")]) == 12
                and "metrics.json" in compared,
                "Incomplete replay",
            )
            support[str(s)] = compared
        result = dict(
            official_revision=REVISION,
            checkpoint_sha256=WEIGHTS,
            adapter_sha256=EXPORTER,
            current_scans=list(SCENES),
            historical_control=63,
            equal_training_pngs=12 * len(support),
            exact_all_files=True,
            verified=support,
        )
        write_json(root / OUT / "inference_replay.json", result)
        print(
            "Reproduced 84 exact trainer PNGs, per-photo diagnostics, COLMAP parameters and initialization for six scans plus historic scan 63."
        )


def verify(path):
    with ZipFile(path) as z:
        entries = z.namelist()
        payload = json.loads(z.read(INDEX))["files"]
        require(
            len(entries) == len(set(entries)) and set(entries) == {*payload, INDEX},
            "ZIP missing/untracked files",
        )
        for name, target in payload.items():
            require(
                z.getinfo(name).file_size == target["bytes"], f"Wrong size for {name}"
            )
            with z.open(name) as stream:
                require(
                    file_digest(stream, "sha256").hexdigest() == target["sha256"],
                    f"Wrong bytes for {name}",
                )
    return len(payload)


def package(root):
    out = root / OUT
    records = {}

    def add(path, name=None):
        require(path.is_file(), str(path))
        name = name or path.relative_to(root).as_posix()
        records[name] = (path, dict(bytes=path.stat().st_size, sha256=sha256(path)))

    for name in (
        "published_chroma_runs.py",
        "published_chroma_release.py",
        "chroma_comparator.py",
        "geometry_trajectories.py",
        "replicate_training_seeds.py",
        "gc_benchmark_check.py",
    ):
        add(SCRIPTS / name, "scripts/" + name)
    for path in sorted(SCRIPTS.glob("published_*.py")):
        add(path, "scripts/" + path.name)
    for required in (
        "protocol.md",
        "inference_replay.json",
        "chroma_reproduction.md",
        "report.md",
        "literature.md",
        "published_method_comparison.pdf",
        "paired_chroma.png",
        "input_example.png",
    ):
        require(
            (out / required).is_file(), f"Missing final benchmark artifact {required}"
        )
    for path in sorted(out.iterdir()):
        if (
            path.is_file()
            and path.suffix in {".md", ".json", ".png", ".pdf", ".csv"}
            and path.name not in ("chroma_release.json", "chroma_extracted_replay.json")
        ):
            add(path)
    prior = root / "outputs/shadow_cap/release.json"
    require(
        read_json(prior)["shadow_cap_evidence.zip"]["sha256"] == PARENT,
        "Capped release differs",
    )
    add(prior)
    add(root / "outputs/gc_benchmark/release.json")
    add(root / "work/extension-base/scan105/canonical/images/007.png")
    require(
        sha256(root / "work/chroma-final.pth") == WEIGHTS, "Official weight mismatch"
    )
    for scene in SCENES:
        data = root / f"work/extension-input-{scene}/scan{scene}"
        run = root / f"work/published-chroma-runs/scan{scene}"
        require(
            read_json(run / "complete.json")
            == dict(runs=6, evaluations=6, inputs_and_reference_verified=True),
            "Incomplete reconstruction group",
        )
        for path in [
            *sorted((data / "E3/raw").glob("*.png")),
            data / "E3/manifest.json",
            data / "shared_initialization_xyz_m.npy",
        ]:
            add(path)
        for name in (
            "complete.json",
            "launcher.log",
            "manifest.json",
            "input_audit.json",
            "inputs.json",
        ):
            add(run / name)
        for path in (root / f"work/chroma-exports/scan{scene}").rglob("*"):
            if path.is_file():
                add(path)
        for seed in SEEDS:
            fit = run / f"seed_{seed}/chroma"
            training = read_json(fit / "training.json")
            ev = fit / "evaluation_6000"
            row = read_json(ev / "metrics.json")
            checkpoint = fit / "model/point_cloud/iteration_6000/point_cloud.ply"
            require(
                row["checkpoint_sha256"]
                == training["checkpoints"]["6000"]
                == sha256(checkpoint),
                "Checkpoint identity differs",
            )
            require(
                (row["scene"], row["arm"], row["seed"], row["step"])
                == (scene, "chroma", seed, 6000),
                "Unexpected evaluation ID",
            )
            for file in (
                "training.json",
                "train.log",
                "model/cfg_args",
                "model/cameras.json",
                "model/exposure.json",
                "model/input.ply",
                "evaluation_6000/metrics.json",
            ):
                add(fit / file)
            add(checkpoint)
            for v in (12, 19, 28):
                add(ev / f"geometry_{v:03}.npz")
                add(ev / f"render_{v:03}.png")
    for path in (out / "retries").glob("*.log"):
        add(path)
    # Historical reference for the forward parity check is outside the six-scan parent archive.
    control = root / "work/extension-input-63/scan63"
    cfg = read_json(control / "E3/manifest.json")["config"]
    add(control / "E3/manifest.json")
    add(control / "shared_initialization_xyz_m.npy")
    for view in cfg["training_views"]:
        add(
            root
            / f"work/data/Rectified/scan63/rect_{view:03}_{cfg['canonical_light']}_r5000.png"
        )
        add(control / f"E3/raw/{view:03}.png")
    for path in (root / "work/chroma-exports/scan63").rglob("*"):
        if path.is_file():
            add(path)
    archive = out / ZIP
    partial = out / (ZIP + ".partial")
    index = dict(
        official_revision=REVISION,
        official_weight_sha256=WEIGHTS,
        study_parent_sha256=PARENT,
        gc_benchmark_sha256=GC_PARENT,
        files={name: info for name, (_, info) in records.items()},
    )
    with ZipFile(partial, "w", allowZip64=True) as z:
        for name, (path, _) in sorted(records.items()):
            z.write(
                path,
                name,
                compress_type=(
                    ZIP_STORED
                    if path.suffix in {".png", ".npz", ".zip"}
                    else ZIP_DEFLATED
                ),
                compresslevel=1,
            )
        z.writestr(
            INDEX,
            json.dumps(index, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
            compress_type=ZIP_DEFLATED,
            compresslevel=1,
        )
    count = verify(partial)
    partial.replace(archive)
    release = dict(
        file=ZIP,
        sha256=sha256(archive),
        bytes=archive.stat().st_size,
        verified_payloads=count,
        fits=36,
        reconstructed_heldout_views=108,
        shadow_cap_parent_sha256=PARENT,
        gc_benchmark_parent_sha256=GC_PARENT,
    )
    write_json(out / "chroma_release.json", release)
    print(json.dumps(release))


def verify_extracted(root):
    """Recompute published scene effects from the verified ZIPs in an isolated directory."""
    out = root / OUT
    release = read_json(out / "chroma_release.json")
    archives = [
        (root / "outputs/shadow_cap/shadow_cap_evidence.zip", PARENT),
        (root / "outputs/gc_benchmark/gc_benchmark_delta.zip", GC_PARENT),
        (out / ZIP, release["sha256"]),
    ]
    with TemporaryDirectory(
        dir=root / "work", prefix="published-chroma-verified-"
    ) as tmp:
        target = Path(tmp)
        for file, checksum in archives:
            require(sha256(file) == checksum, f"Wrong archive: {file}")
            with ZipFile(file) as z:
                if file.name == "gc_benchmark_delta.zip":
                    for name in (
                        "outputs/gc_benchmark/geometry_by_camera.csv",
                        "outputs/gc_benchmark/rgb_by_camera.csv",
                    ):
                        z.extract(name, target)
                    copy_input(file, target / file.relative_to(root))
                else:
                    z.extractall(target)
        dest = target / OUT
        tables = read_json(dest / "result_hashes.json")["files"]
        items = [
            *tables,
            "geometry_audit.json",
            "result_hashes.json",
            "independent_check.json",
            "paired_chroma.png",
            "input_example.png",
        ]
        frozen = {name: sha256(dest / name) for name in items}
        for name in items:
            (dest / name).unlink()
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="-1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_THREADING_LAYER="SEQUENTIAL",
        )
        for script, args in (
            ("published_chroma_score.py", []),
            ("published_chroma_check.py", []),
            ("published_comparison_layout.py", ["--stage", "chart"]),
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(target / "scripts" / script),
                    str(target),
                    *args,
                ],
                cwd=target,
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        for name in items:
            require(
                sha256(dest / name) == frozen[name], f"Extracted replay failed: {name}"
            )
        receipt = dict(
            archive_sha256=release["sha256"],
            comparison_checkpoints=72,
            freshly_regenerated={name: frozen[name] for name in items},
            all_equal=True,
        )
        write_json(out / "chroma_extracted_replay.json", receipt)
        print(
            f"Restored all archives; independently reproduced {len(tables)} official tables, both audits and chart."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "action", choices=("replay", "package", "verify", "verify-extracted")
    )
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "replay":
        replay(root)
    elif args.action == "package":
        package(root)
    elif args.action == "verify-extracted":
        verify_extracted(root)
    else:
        file = root / OUT / ZIP
        release = read_json(root / OUT / "chroma_release.json")
        require(
            sha256(file) == release["sha256"]
            and verify(file) == release["verified_payloads"],
            "Evidence ZIP does not match release",
        )
        print("Verified archive fingerprint and all members")
