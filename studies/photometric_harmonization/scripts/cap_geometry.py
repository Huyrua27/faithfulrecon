"""Run the fixed-weight cap and its controls with pinned 3DGS settings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from replicate_training_seeds import read_json, sha256, write_json
from shadow_geometry import SCENES
from cap_paths import artifact_path


GROUPS = {"fresh": (3, 4, 5), "original": (0, 1, 2)}
JOBS = (
    [(s, a, "fresh") for s in SCENES for a in ("full", "capped")]
    + [(s, "capped", "original") for s in SCENES]
    + [(s, "current", "fresh") for s in SCENES]
    + [(s, "repeat", "fresh") for s in (105, 122)]
)


def location(root, scene, arm, group):
    return root / f"work/shadow-cap-runs/scan{scene}/{arm}/{group}"


def source_for(root, scene, arm, run):
    import numpy as np
    from PIL import Image

    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from backend import center_image, export_colmap
    from data import DTU

    work = root / "work"
    src = work / f"extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    ds = DTU(work / "data", scene, cfg["width"])
    cams = {v: ds.image(v, cfg["mixed_lighting"][str(v)])[1] for v in cfg["training_views"]}
    raw = work / f"extension-base/scan{scene}/mixed_raw"
    family = "shadow-exports" if arm == "current" else "shadow-cap-exports"
    folder = work / f"{family}/scan{scene}"
    key = "full" if arm == "repeat" else arm
    files = read_json(folder / "manifest.json")["images"][key]
    assert set(files) == {f"{v:03}.png" for v in cams}
    images = {}
    for v in cams:
        path = folder / key / f"predicted/{v:03}.png"
        assert sha256(path) == files[path.name]
        with Image.open(path) as im:
            images[v] = np.array(im.convert("RGB"))
    if arm == "capped":
        source = run / "input"
        if not source.exists():
            with TemporaryDirectory(dir=run) as tmp:
                stage = Path(tmp) / "input"
                export_colmap(stage, images, cams, np.load(src / "shared_initialization_xyz_m.npy"))
                stage.rename(source)
    else:
        archived = "current" if arm == "current" else "direct_two"
        prior = read_json(work / f"shadow-runs/scan{scene}/{archived}/manifest.json")
        source = artifact_path(root,prior["inputs"][archived])
        for name, checksum in prior["input_hashes"][archived].items():
            assert sha256(source / name) == checksum
    for v, frame in images.items():
        with Image.open(source / f"images/{v:03}.png") as im:
            np.testing.assert_array_equal(np.array(im), center_image(frame, cams[v])[0])
    for name in (
        "sparse/0/cameras.txt",
        "sparse/0/images.txt",
        "sparse/0/points3D.ply",
        f"images/{cfg['anchor']:03}.png",
    ):
        assert sha256(source / name) == sha256(raw / name)
    return src, source


def train(root, scene, arm, group):
    run = location(root, scene, arm, group)
    run.mkdir(exist_ok=True, parents=True)
    src, source = source_for(root, scene, arm, run)
    spec = run / "inputs.json"
    write_json(spec, {arm: str(source)})
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("geometry_trajectories.py")),
            str(root),
            str(src),
            str(spec),
            str(run),
            "--steps",
            "6000",
            "--seeds",
            *map(str, GROUPS[group]),
        ],
        check=True,
    )


def queue(root, workers):
    pending = [job for job in JOBS if not (location(root, *job) / "complete.json").is_file()]
    logs = root / "work/shadow-cap-runs/logs"
    logs.mkdir(parents=True, exist_ok=True)

    def launch(job):
        scene, arm, group = job
        with (logs / f"{scene}_{arm}_{group}.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    __file__,
                    str(root),
                    "--scene",
                    str(scene),
                    "--arm",
                    arm,
                    "--group",
                    group,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    active = {}
    retried = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while active or pending:
            for job, future in list(active.items()):
                if future.done():
                    del active[job]
                    try:
                        future.result()
                    except subprocess.CalledProcessError:
                        if job in retried:
                            raise
                        scene, arm, group = job
                        failure = root / "outputs/shadow_cap/retries"
                        failure.mkdir(exist_ok=True, parents=True)
                        for p in location(root, *job).glob(f"seed_*/{arm}/train.log"):
                            if not (p.parent / "training.json").exists():
                                shutil.copyfile(
                                    p,
                                    failure
                                    / f"{scene}_{arm}_{group}_{p.parent.parent.name}_{time.time_ns()}.log",
                                )
                        pending.append(job)
                        retried.add(job)
                        print("Retrying identical settings", *job, flush=True)
                    else:
                        print("Complete", *job, flush=True)
            for job in pending.copy():
                if len(active) >= workers:
                    break
                if (root / f"work/shadow-cap-exports/scan{job[0]}/manifest.json").is_file():
                    active[job] = pool.submit(launch, job)
                    pending.remove(job)
                    print("Started", *job, flush=True)
            if pending or active:
                time.sleep(4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--scene", type=int, choices=SCENES)
    p.add_argument("--arm", choices=("full", "capped", "current", "repeat"))
    p.add_argument("--group", choices=GROUPS)
    args = p.parse_args()
    os.environ.update(MKL_THREADING_LAYER="SEQUENTIAL", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.scene is None and args.arm is None and args.group is None and args.workers > 0:
        queue(args.root.resolve(), args.workers)
    elif (args.scene, args.arm, args.group) in JOBS:
        train(args.root.resolve(), args.scene, args.arm, args.group)
    else:
        p.error("Choose one registered scene/arm/seed group or run the queue.")
