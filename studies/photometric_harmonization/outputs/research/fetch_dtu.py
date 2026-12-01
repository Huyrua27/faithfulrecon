"""Select members from the official DTU SampleSet ZIP using HTTP range requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from zipfile import ZipFile

URL = "https://roboimagedata2.compute.dtu.dk/data/MVS/SampleSet.zip"
PREFIX = "SampleSet/MVS Data/"


def members(scene, training, heldout):
    for view in training + heldout:
        yield f"Calibration/cal18/pos_{view:03d}.txt"
        for light in ([0, 3, 6] if view in training else [3]):
            yield f"Rectified/scan{scene}/rect_{view:03d}_{light}_r5000.png"
    yield f"ObsMask/ObsMask{scene}_10.mat"
    yield f"Points/stl/stl{scene:03d}_total.ply"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--zip", type=Path, help="Local official SampleSet.zip")
    parser.add_argument("--scenes", nargs="+", type=int, default=[1, 6], choices=[1, 6])
    parser.add_argument("--training", nargs="+", type=int, default=[8, 13, 18, 23, 27, 32])
    parser.add_argument("--heldout", nargs="+", type=int, default=[12, 19, 28])
    args = parser.parse_args()
    if len(set(args.training + args.heldout)) != len(args.training + args.heldout):
        parser.error("view IDs must be unique, and training and held-out views must be disjoint")

    def open_zip():
        if args.zip:
            return ZipFile(args.zip)
        from remotezip import RemoteZip
        return RemoteZip(URL, timeout=60, headers={"Accept-Encoding": "identity"})

    files = sorted({name for scene in args.scenes for name in members(scene, args.training, args.heldout)})

    def fetch_group(group):
        pending = [name for name in group if not (args.destination / name).is_file()]
        if not pending:
            return
        with open_zip() as archive:
            for name in pending:
                destination = args.destination / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                partial = destination.with_suffix(destination.suffix + ".part")
                for attempt in range(3):
                    try:
                        with archive.open(PREFIX + name) as source, partial.open("wb") as output:
                            shutil.copyfileobj(source, output)
                        partial.replace(destination)
                        break
                    except (OSError, EOFError):
                        partial.unlink(missing_ok=True)
                        if attempt == 2:
                            raise
                print(name, flush=True)

    with ThreadPoolExecutor(max_workers=5) as executor:
        list(executor.map(fetch_group, (files[i::5] for i in range(5))))


if __name__ == "__main__":
    main()
