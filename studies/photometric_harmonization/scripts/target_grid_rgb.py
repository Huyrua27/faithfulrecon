"""Score corrected inputs and held-out renders with the pilot's frozen RGB metrics."""

import argparse
import json
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from replicate_training_seeds import read_json, write_json
from target_grid import SIZES


def main(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from pilot import photo_metrics
    from perceptual_metrics import evaluate, read

    cfg = read_json(root / "outputs/research/pilot_12_views.json")
    cfg.update(schedule={"mixed": None}, exposure_mode="physical lighting only")
    rows = []
    with TemporaryDirectory(dir=root / "work", prefix="grid-rgb-") as temp:
        stage = Path(temp)
        (stage / "run.json").write_text(json.dumps(dict(config=cfg)))
        metrics = {}
        for scene in (63, 83):
            with np.load(root / f"work/field-observations/scan{scene}/mixed/targets.npz") as z:
                targets = z["canonical"]
            for size in SIZES:
                arm = f"oracle_{size}"
                src = root / f"work/target-grid-exports/scan{scene}/{arm}/predicted"
                sub = stage / f"scan{scene}/mixed" / arm
                sub.mkdir(parents=True)
                for v, y in zip(cfg["training_views"], targets, strict=True):
                    path = src / f"{v:03}.png"
                    os.link(path, sub / path.name)
                    metrics[scene, arm, v] = photo_metrics(read(path), y)
                for seed in (0, 1, 2):
                    ev = root / f"work/target-grid-runs-{scene}/seed_{seed}/{arm}/evaluation_6000"
                    info = read_json(ev / "metrics.json")
                    name = f"{arm}_seed{seed}"
                    dst = sub.parent / name / "evaluation"
                    dst.mkdir(parents=True)
                    for v in cfg["heldout_views"]:
                        file = f"render_{v:03}.png"
                        os.link(ev / file, dst / file)
                        metrics[scene, name, v] = info["views"][str(v)]["heldout_rgb"]
        scores, meta = evaluate([stage], root / "work/data", "cuda")
        assert len(scores) == len(metrics) == 126
        for score in scores:
            name = score["method"]
            method, _, seed = name.partition("_seed")
            q = metrics[score["scene"], name, score["view"]]
            rows.append(
                dict(
                    scene=score["scene"],
                    arm=method,
                    seed=seed,
                    view=score["view"],
                    kind=score["image_kind"],
                    lpips=score["lpips"],
                    psnr_db=q["psnr_db"],
                    ssim=q["ssim"],
                    gradient_mae=q["gradient_mae"],
                )
            )
    out = root / "outputs/target_grid"
    pd.DataFrame(rows).to_csv(out / "rgb.csv", index=False)
    write_json(out / "lpips_metadata.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
