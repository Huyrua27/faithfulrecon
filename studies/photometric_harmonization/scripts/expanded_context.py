"""Compare original-coordinate exported photo errors to the staged classical controls."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from expanded_geometry import SCENES
from expanded_score import score_images
from replicate_training_seeds import read_json, sha256


def main(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    out = root / "outputs/expanded_preprocessing"
    work = root / "work"
    rows = []
    for scene in SCENES:
        src = work / f"extension-input-{scene}/scan{scene}/E3/manifest.json"
        photo = read_json(work / f"extension-base/scan{scene}/photos.json")
        assert photo["source_manifest_sha256"] == sha256(src)
        cfg = read_json(src)["config"]
        primary = (
            pd.DataFrame(score_images(root, scene, cfg)).query("view!=18").groupby("arm").mse.mean() ** 0.5
        )
        for arm, x in primary.items():
            rows.append(dict(scene=scene, arm=arm, type="input only", rmse=x))
        for arm, values in photo["metrics"].items():
            obs = [r for view, r in values["paired"].items() if int(view) != 18]
            assert len(obs) == 11
            rmse = np.sqrt(np.mean([0.0 if r["exact"] else 10 ** (-r["psnr_db"] / 10) for r in obs]))
            if arm == "mixed_raw":
                np.testing.assert_allclose(rmse, primary.loc["raw"], atol=1e-7)
                continue
            kind = "target assisted" if arm in ("canonical", "oracle_luma") else "input only"
            rows.append(dict(scene=scene, arm=arm, type=kind, rmse=rmse))
    table = pd.DataFrame(rows)
    table.to_csv(out / "classical_and_learned_photometry.csv", index=False)
    print(table.groupby(["type", "arm"]).rmse.mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
