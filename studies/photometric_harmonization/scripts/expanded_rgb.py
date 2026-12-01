"""Measure novel-view RGB from all 78 reconstructions with the existing VGG evaluator."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd

from expanded_geometry import arms, location, SCENES
from replicate_training_seeds import read_json, write_json


def main(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from perceptual_metrics import evaluate

    work = root / "work"
    out = root / "outputs/expanded_preprocessing"
    cfg = read_json(root / "outputs/research/pilot_12_views.json")
    cfg.update(schedule={"mixed": None}, exposure_mode="physical lighting")
    other = {}
    with TemporaryDirectory(dir=work, prefix="expanded-rgb-") as tmp:
        stage = Path(tmp)
        write_json(stage / "run.json", dict(config=cfg))
        for scene in SCENES:
            base = stage / f"scan{scene}/mixed"
            for arm in (*arms(scene), "canonical"):
                for seed in (0, 1, 2):
                    model = f"{arm}_seed{seed}"
                    path = base / model / "evaluation"
                    path.mkdir(parents=True)
                    ev = location(root, scene, arm) / f"seed_{seed}" / arm / "evaluation_6000"
                    record = read_json(ev / "metrics.json")
                    for v in cfg["heldout_views"]:
                        name = f"render_{v:03}.png"
                        os.link(ev / name, path / name)
                        other[scene, model, v] = record["views"][str(v)]["heldout_rgb"]
        rows, metadata = evaluate([stage], work / "data", "cpu")
    assert len(rows) == len(other) == 234
    for row in rows:
        model = row["method"]
        key = row["scene"], model, row["view"]
        row.pop("run")
        row.update({k: other[key][k] for k in ("ssim", "psnr_db", "gradient_mae")})
        arm, seed = model.rsplit("_seed", 1)
        row.update(arm=arm, seed=int(seed))
    pd.DataFrame(rows).to_csv(out / "rgb_heldout.csv", index=False)
    write_json(out / "lpips_heldout.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    main(args.root.resolve())
