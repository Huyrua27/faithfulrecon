"""Evaluate held-out RGB from the fresh reconstructions with the frozen pilot metric."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd
from grid_replication import ARMS, SEEDS
from replicate_training_seeds import read_json, write_json


def evaluate_rgb(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from perceptual_metrics import evaluate

    out = root / "outputs/grid_replication"
    config = read_json(root / "outputs/research/pilot_12_views.json")
    config.update(schedule={"mixed": None}, exposure_mode="physical lighting only")
    stored = {}
    with TemporaryDirectory(dir=root / "work", prefix="grid-replication-rgb-") as temp:
        stage = Path(temp)
        write_json(stage / "run.json", dict(config=config))
        for scene in (63, 83):
            for arm in ARMS:
                for seed in SEEDS:
                    name = f"{arm}_seed{seed}"
                    dst = stage / f"scan{scene}/mixed" / name / "evaluation"
                    dst.mkdir(parents=True)
                    ev = root / f"work/grid-replication-runs-{scene}/seed_{seed}/{arm}/evaluation_6000"
                    info = read_json(ev / "metrics.json")
                    for view in config["heldout_views"]:
                        file = f"render_{view:03}.png"
                        os.link(ev / file, dst / file)
                        stored[scene, name, view] = info["views"][str(view)]["heldout_rgb"]
        rows, meta = evaluate([stage], root / "work/data", "cuda")
    assert len(rows) == len(stored) == 54
    results = []
    for row in rows:
        name = row["method"]
        arm, seed = name.rsplit("_seed", 1)
        rgb = stored[row["scene"], name, row["view"]]
        results.append(
            dict(
                scene=row["scene"],
                arm=arm,
                seed=int(seed),
                view=row["view"],
                psnr_db=rgb["psnr_db"],
                ssim=rgb["ssim"],
                lpips=row["lpips"],
            )
        )
    pd.DataFrame(results).to_csv(out / "heldout_rgb.csv", index=False)
    write_json(out / "lpips_metadata.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    evaluate_rgb(p.parse_args().root.resolve())
