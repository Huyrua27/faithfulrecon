"""Validate pretrained CHROMA inputs and run vanilla 3DGS with the matched seed schedule."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

from replicate_training_seeds import read_json, sha256, write_json


SCENES = (105, 106, 110, 114, 118, 122)
SEEDS = tuple(range(6))
REVISION = "8e0e6a33ab2ef7c28c7dbfe539eb24770a6406d3"
WEIGHTS = "fa360f7c173f5c46e5a0398159820eacd0b3aa1b7027d8d7e76d048ec475f202"
EXPORTER = "b1fe624f188a6f537111d481eeb964ee69142b63bd5dd323649a8558eeb4ab2c"
SCRIPTS = Path(__file__).resolve().parent


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def run_scene(root, scene, protocol, retries):
    from PIL import Image
    import numpy as np
    from data import DTU

    work = root / "work"
    data = work / f"extension-input-{scene}/scan{scene}"
    raw = work / f"extension-base/scan{scene}/mixed_raw"
    export = work / f"chroma-exports/scan{scene}"
    destination = work / f"published-chroma-runs/scan{scene}"
    destination.mkdir(parents=True, exist_ok=True)
    capability = read_json(data / "E3/manifest.json")["config"]
    photos = read_json(export / "metrics.json")
    current = read_json(
        work / f"shadow-cap-runs/scan{scene}/capped/fresh/manifest.json"
    )
    required_hashes = current["input_hashes"]["capped"]
    require(
        set(photos["paired"]) == set(map(str, capability["training_views"])),
        "Missing input photo diagnostics",
    )
    require(
        capability["width"] == 320
        and capability["canonical_light"] == 3
        and sorted(capability["heldout_views"]) == [12, 19, 28]
        and len(capability["training_views"]) == 12,
        "Unmatched photo cohort",
    )
    anchor = capability["anchor"]
    require(
        anchor == 18
        and capability["mixed_lighting"][str(anchor)] == capability["canonical_light"],
        "Unexpected reference camera or physical lighting",
    )
    require(
        photos["weights_sha256"] == WEIGHTS
        and photos["script_sha256"] == EXPORTER
        and photos["revision"] == REVISION
        and photos["reference"] == anchor
        and photos["chunk_length"] == 11,
        "Pretrained CHROMA provenance differs",
    )
    ids = [anchor] + sorted(v for v in capability["training_views"] if v != anchor)
    require(
        photos["view_order"] == ids and not set(ids).intersection(current["heldout"]),
        "Wrong network input order",
    )
    inputs = export / "input"
    dataset = DTU(work / "data", scene, 320)
    source_hashes = {}
    for view in ids:
        observed, _ = dataset.image(view, capability["mixed_lighting"][str(view)])
        acquired = data / f"E3/raw/{view:03}.png"
        with Image.open(acquired) as image:
            np.testing.assert_array_equal(np.asarray(image.convert("RGB")), observed)
        source_hashes[acquired.name] = sha256(acquired)
    hashes = {file: sha256(inputs / file) for file in required_hashes}
    for name in (
        f"images/{anchor:03}.png",
        "sparse/0/cameras.txt",
        "sparse/0/images.txt",
        "sparse/0/points3D.ply",
    ):
        require(
            hashes[name] == required_hashes[name] == sha256(raw / name),
            f"Anchor/pose/initializer mismatch {name}",
        )
    require(
        sha256(data / "references/fixed_reference.npz")
        == current["fixed_reference_sha256"],
        "Physical reference mismatch",
    )
    require(
        sha256(data / "E3/manifest.json") == current["source_manifest_sha256"],
        "Source cohort mismatch",
    )
    for script in ("geometry_trajectories.py", "replicate_training_seeds.py"):
        require(
            sha256(SCRIPTS / script) == current["source_sha256"][script],
            "Frozen trajectory launcher differs",
        )

    inputs_path = destination / "inputs.json"
    write_json(inputs_path, {"chroma": str(inputs)})
    provenance = dict(
        scene=scene,
        pretrained_checkpoint_sha256=WEIGHTS,
        official_git_revision=REVISION,
        adapter_sha256=EXPORTER,
        fixed_input_anchor=anchor,
        view_order=ids,
        training_lights=capability["mixed_lighting"],
        protocol_sha256=sha256(protocol),
        network_source_image_sha256=source_hashes,
        physical_reference_sha256=current["fixed_reference_sha256"],
        source_manifest_sha256=current["source_manifest_sha256"],
        trainer_input_sha256=hashes,
        export_metrics_sha256=sha256(export / "metrics.json"),
        capped_match_manifest_sha256=sha256(
            work / f"shadow-cap-runs/scan{scene}/capped/fresh/manifest.json"
        ),
    )
    record = destination / "input_audit.json"
    if record.exists():
        require(read_json(record) == provenance, "Existing training provenance differs")
    else:
        write_json(record, provenance)
    cmd = [
        sys.executable,
        "-u",
        str(SCRIPTS / "geometry_trajectories.py"),
        str(root),
        str(data),
        str(inputs_path),
        str(destination),
        "--seeds",
        *map(str, SEEDS),
        "--steps",
        "6000",
    ]
    print(f"Training scan {scene} at seeds 0-5", flush=True)
    log = destination / "launcher.log"
    for attempt in range(2):
        with log.open("a", encoding="utf-8") as fd:
            outcome = subprocess.run(cmd, stdout=fd, stderr=subprocess.STDOUT)
        if outcome.returncode == 0:
            break
        retries.mkdir(parents=True, exist_ok=True)
        tag = int(time.time())
        shutil.copyfile(log, retries / f"scan{scene}_{tag}_launcher.log")
        for path in destination.glob("seed_*/chroma/train.log"):
            if not (path.parent / "training.json").is_file():
                shutil.copyfile(
                    path,
                    retries / f"scan{scene}_{path.parent.parent.name}_{tag}_train.log",
                )
        if attempt == 1:
            raise RuntimeError(f"Scan {scene} failed twice. See {log}")
        print(
            f"Retry after failure on scan {scene}, original settings retained",
            flush=True,
        )
    manifest = read_json(destination / "manifest.json")
    for key in (
        "renderer",
        "gpu",
        "python",
        "torch",
        "cuda",
        "settings",
        "heldout",
        "fixed_reference_sha256",
        "source_sha256",
        "source_manifest_sha256",
        "steps",
    ):
        require(manifest[key] == current[key], f"{scene}/{key} differs from candidate")
    require(
        manifest["seeds"] == list(SEEDS)
        and manifest["input_hashes"]["chroma"] == hashes,
        "Training inputs changed",
    )
    require(
        read_json(destination / "complete.json")
        == dict(runs=6, evaluations=6, inputs_and_reference_verified=True),
        "Incomplete CHROMA reconstruction",
    )
    print(f"Verified six fits on scan {scene}", flush=True)


def main(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    repo = root / "work/chroma-reference"
    require(
        subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        == REVISION,
        "Upstream revision mismatch",
    )
    require(
        not subprocess.check_output(
            ["git", "-C", str(repo), "status", "--short", "--untracked-files=no"],
            text=True,
        ).strip(),
        "Modified upstream source",
    )
    require(
        sha256(root / "work/chroma-final.pth") == WEIGHTS
        and sha256(SCRIPTS / "chroma_comparator.py") == EXPORTER,
        "Published checkpoint or adapter mismatch",
    )
    out = root / "outputs/published_comparison"
    protocol = out / "protocol.md"
    require(protocol.exists(), "Missing locked protocol")
    histories = [root / f"work/chroma-exports/scan{s}/metrics.json" for s in SCENES]
    require(
        all(p.exists() for p in histories), "Run pretrained CHROMA preprocessing first"
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(run_scene, root, s, protocol, out / "retries") for s in SCENES
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_THREADING_LAYER="SEQUENTIAL"
    )
    main(args.root.resolve())
