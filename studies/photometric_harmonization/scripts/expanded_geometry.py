"""Run the preregistered six-scene input intervention on the fixed geometry backend."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from replicate_training_seeds import read_json, sha256, write_json

SCENES = (37, 40, 55, 65, 69, 97)
MAIN = ("raw", "selective", "tone_residual")


def arms(scene):
    return MAIN + (("tone_no_color",) if scene in SCENES[:2] else ())


def location(root, scene, arm):
    return root / f"work/expanded-runs/scan{scene}/{arm}"


def ready(root, scene, arm):
    work = root / "work"
    raw = work / f"extension-base/scan{scene}/mixed_raw"
    return (
        (work / f"extension-input-{scene}/scan{scene}/E3/manifest.json").is_file()
        and (raw / "sparse/0/points3D.ply").is_file()
        and (arm != "canonical" or (raw.parent / "canonical/sparse/0/points3D.ply").is_file())
        and (arm in ("canonical", "raw") or (work / f"tone-exports/scan{scene}/manifest.json").is_file())
    )


def run(root, scene, arm):
    import numpy as np
    from PIL import Image

    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from backend import center_image, export_colmap
    from data import DTU

    work = root / "work"
    src = work / f"extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    raw = work / f"extension-base/scan{scene}/mixed_raw"
    photo = work / f"tone-exports/scan{scene}"
    dest = location(root, scene, arm)
    dest.mkdir(parents=True, exist_ok=True)
    dataset = DTU(work / "data", scene, cfg["width"])
    original = {v: dataset.image(v, cfg["mixed_lighting"][str(v)]) for v in cfg["training_views"]}
    cams = {v: pair[1] for v, pair in original.items()}
    if arm in ("raw", "canonical"):
        source = raw if arm == "raw" else raw.parent / "canonical"
        rgb = (
            {v: pair[0] for v, pair in original.items()}
            if arm == "raw"
            else {v: dataset.image(v, cfg["canonical_light"])[0] for v in cams}
        )
    else:
        table = read_json(photo / "manifest.json")["images"][arm]
        names = {f"{v:03}.png" for v in cams}
        assert set(table) == names
        rgb = {}
        for v in cams:
            name = f"{v:03}.png"
            p = photo / arm / "predicted" / name
            assert sha256(p) == table[name]
            rgb[v] = np.array(Image.open(p).convert("RGB"))
        np.testing.assert_array_equal(rgb[18], original[18][0])
        source = dest / "input"
        if not source.exists():
            xyz = np.load(src / "shared_initialization_xyz_m.npy")
            with TemporaryDirectory(dir=dest) as tmp:
                stage = Path(tmp) / "input"
                export_colmap(stage, rgb, cams, xyz)
                stage.rename(source)
    for v in cams:
        frame = np.array(Image.open(source / f"images/{v:03}.png").convert("RGB"))
        np.testing.assert_array_equal(center_image(rgb[v], cams[v])[0], frame)
    for name in ("sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.ply", "images/018.png"):
        assert sha256(source / name) == sha256(raw / name), name
    spec = dest / "inputs.json"
    write_json(spec, {arm: str(source)})
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("geometry_trajectories.py")),
            str(root),
            str(src),
            str(spec),
            str(dest),
            "--steps",
            "6000",
            "--seeds",
            "0",
            "1",
            "2",
        ],
        check=True,
    )


def queue(root, workers, canonical=False):
    tasks = [(s, a) for s in SCENES for a in (("canonical",) if canonical else arms(s))]
    logs = root / "work/expanded-runs/logs"
    logs.mkdir(parents=True, exist_ok=True)

    def launch(scene, arm):
        with (logs / f"{scene}_{arm}.log").open("a", encoding="utf-8") as stream:
            subprocess.run(
                [sys.executable, "-u", __file__, str(root), "--scene", str(scene), "--arm", arm],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        while tasks or active:
            for key, future in list(active.items()):
                if future.done():
                    future.result()
                    del active[key]
                    print("Complete", *key, flush=True)
            for s, a in tasks.copy():
                if (location(root, s, a) / "complete.json").is_file():
                    tasks.remove((s, a))
                elif len(active) < workers and ready(root, s, a):
                    active[s, a] = pool.submit(launch, s, a)
                    tasks.remove((s, a))
                    print("Started", s, a, flush=True)
            if tasks or active:
                time.sleep(4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scene", type=int, choices=SCENES)
    parser.add_argument("--arm", choices=MAIN + ("tone_no_color", "canonical"))
    parser.add_argument(
        "--canonical", action="store_true", help="Queue only the secondary restoration control"
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for key, val in {
        "MKL_THREADING_LAYER": "SEQUENTIAL",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }.items():
        os.environ[key] = val
    if args.scene is None and args.arm is None and args.workers > 0:
        queue(args.root.resolve(), args.workers, args.canonical)
    elif args.scene and args.arm in (*arms(args.scene), "canonical"):
        run(args.root.resolve(), args.scene, args.arm)
    else:
        parser.error("Choose a valid scene and arm or run the queue.")
