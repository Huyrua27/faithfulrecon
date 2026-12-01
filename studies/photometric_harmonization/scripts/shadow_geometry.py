"""Verify the frozen shadow-correction input exports and run the paired 3DGS reconstructions."""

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


SCENES = (105, 106, 110, 114, 118, 122)
ARMS = ("raw", "current", "direct_one", "direct_two")


def location(root, scene, arm):
    return root / f"work/shadow-runs/scan{scene}/{arm}"


def ready(root, scene, arm):
    source = root / f"work/extension-input-{scene}/scan{scene}"
    raw = root / f"work/extension-base/scan{scene}/mixed_raw"
    predictions = root / f"work/shadow-exports/scan{scene}/manifest.json"
    return (
        (source / "E3/manifest.json").is_file()
        and (source / "references/fixed_reference.npz").is_file()
        and (raw / "sparse/0/points3D.ply").is_file()
        and (arm == "raw" or predictions.is_file())
    )


def train(root, scene, arm):
    import numpy as np
    from PIL import Image

    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from backend import center_image, export_colmap
    from data import DTU

    src = root / f"work/extension-input-{scene}/scan{scene}"
    raw = root / f"work/extension-base/scan{scene}/mixed_raw"
    predictions = root / f"work/shadow-exports/scan{scene}"
    out = location(root, scene, arm)
    out.mkdir(exist_ok=True, parents=True)
    cfg = read_json(src / "E3/manifest.json")["config"]
    dataset = DTU(root / "work/data", scene, cfg["width"])
    observed = {v: dataset.image(v, cfg["mixed_lighting"][str(v)]) for v in cfg["training_views"]}
    cams = {v: pair[1] for v, pair in observed.items()}
    anchor = cfg["anchor"]
    if arm == "raw":
        source = raw
        rgb = {v: pair[0] for v, pair in observed.items()}
    else:
        source = out / "input"
        files = read_json(predictions / "manifest.json")["images"][arm]
        assert set(files) == {f"{v:03}.png" for v in cams}
        rgb = {}
        for v in cams:
            p = predictions / arm / f"predicted/{v:03}.png"
            assert sha256(p) == files[p.name]
            with Image.open(p) as image:
                rgb[v] = np.array(image.convert("RGB"))
        np.testing.assert_equal(rgb[anchor], observed[anchor][0])
        if not source.exists():
            with TemporaryDirectory(dir=out) as tmp:
                stage = Path(tmp) / "input"
                export_colmap(stage, rgb, cams, np.load(src / "shared_initialization_xyz_m.npy"))
                stage.rename(source)
    for v, im in rgb.items():
        with Image.open(source / f"images/{v:03}.png") as centered:
            np.testing.assert_array_equal(np.array(centered), center_image(im, cams[v])[0])
    for name in (
        "sparse/0/cameras.txt",
        "sparse/0/images.txt",
        "sparse/0/points3D.ply",
        f"images/{anchor:03}.png",
    ):
        assert sha256(source / name) == sha256(raw / name), name
    spec = out / "inputs.json"
    write_json(spec, {arm: str(source)})
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("geometry_trajectories.py")),
            str(root),
            str(src),
            str(spec),
            str(out),
            "--steps",
            "6000",
            "--seeds",
            "0",
            "1",
            "2",
        ],
        check=True,
    )


def queue(root, workers):
    pending = [
        (s, a) for s in SCENES for a in ARMS if not (location(root, s, a) / "complete.json").is_file()
    ]
    logs = root / "work/shadow-runs/logs"
    logs.mkdir(exist_ok=True, parents=True)

    def launch(scene, arm):
        with (logs / f"{scene}_{arm}.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-u", __file__, str(root), "--scene", str(scene), "--arm", arm],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    active = {}
    retried = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            for key, future in list(active.items()):
                if future.done():
                    del active[key]
                    try:
                        future.result()
                    except subprocess.CalledProcessError:
                        if key in retried:
                            raise
                        scene, arm = key
                        folder = location(root, scene, arm)
                        failures = root / "outputs/shadow_brightening/retries"
                        failures.mkdir(parents=True, exist_ok=True)
                        for path in folder.glob(f"seed_*/{arm}/train.log"):
                            if not (path.parent / "training.json").exists():
                                dst = (
                                    failures
                                    / f"scan{scene}_{arm}_{path.parent.parent.name}_{time.time_ns()}.log"
                                )
                                shutil.copyfile(path, dst)
                        retried.add(key)
                        pending.append(key)
                        print("Retrying the same scene, arm and seeds", *key, flush=True)
                    else:
                        print("Complete", *key, flush=True)
            for scene, arm in pending.copy():
                if len(active) >= workers:
                    break
                if ready(root, scene, arm):
                    active[scene, arm] = pool.submit(launch, scene, arm)
                    pending.remove((scene, arm))
                    print("Started", scene, arm, flush=True)
            if pending or active:
                time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--scene", type=int, choices=SCENES)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    os.environ.update(MKL_THREADING_LAYER="SEQUENTIAL", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if args.scene is None and args.arm is None and args.workers > 0:
        queue(args.root.resolve(), args.workers)
    elif args.scene and args.arm:
        train(args.root.resolve(), args.scene, args.arm)
    else:
        p.error("Specify an individual scene and arm together, or run the queue.")
