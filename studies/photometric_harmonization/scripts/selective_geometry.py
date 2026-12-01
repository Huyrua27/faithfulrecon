"""Export selected mixed-light predictions into the same 3DGS experiment as raw."""

import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image


def run(root, scene, arm_names=("selective", "no_neighbors", "constant"), family="selective"):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from backend import export_colmap, center_image
    from data import DTU, digest

    w = root / "work"
    src = w / f"extension-input-{scene}/scan{scene}"
    config = json.loads((src / "E3/manifest.json").read_text())["config"]
    xyz = np.load(src / "shared_initialization_xyz_m.npy")
    dataset = DTU(w / "data", scene, 320)
    cams = {i: dataset.image(i, config["mixed_lighting"][str(i)])[1] for i in config["training_views"]}
    manifest = json.loads((w / f"extension-runs-{scene}/manifest.json").read_text())
    arms = {}
    for arm in arm_names:
        dest = w / f"{family}-exports/scan{scene}/{arm}"
        rgb = {i: np.array(Image.open(dest / f"predicted/{i:03d}.png")) for i in cams}
        if not (dest / "input").exists():
            export_colmap(dest / "input", rgb, cams, xyz)
        for i, frame in rgb.items():
            np.testing.assert_equal(
                center_image(frame, cams[i])[0], np.array(Image.open(dest / f"input/images/{i:03d}.png"))
            )
        for name, h in manifest["input_hashes"]["mixed_raw"].items():
            if name.startswith("sparse/") or name == "images/018.png":
                assert digest(dest / "input" / name) == h
        arms[arm] = str(dest / "input")
    spec = w / f"{family}-arms-{scene}.json"
    spec.write_text(json.dumps(arms))
    runner = Path(__file__).with_name("geometry_trajectories.py")
    subprocess.run(
        [
            sys.executable,
            str(runner),
            str(root),
            str(src),
            str(spec),
            str(w / f"{family}-runs-{scene}"),
            "--steps",
            "6000",
        ],
        check=True,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
