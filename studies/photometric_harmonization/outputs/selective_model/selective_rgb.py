"""Measure paired and held-out image quality using the original pilot's LPIPS and RGB metrics."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from selective_model import ARMS, predict


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)


def measure(root, stage):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from perceptual_metrics import evaluate, read
    from pilot import photo_metrics

    out = root / "outputs/selective_model"
    cache = root / f"work/selective-rgb-{stage}"
    cache.mkdir(exist_ok=True)
    cfg = json.loads((root / "outputs/research/pilot_12_views.json").read_text())
    cfg["exposure_mode"] = "attenuation_only"
    cases = ["mixed", "clean", "exposure"] if stage == "paired" else ["mixed"]
    cfg["schedule"] = dict.fromkeys(cases)
    (cache / "run.json").write_text(json.dumps(dict(config=cfg)))
    metrics = {}
    for s in (63, 83):
        for case in cases:
            sub = cache / f"scan{s}" / case
            if stage == "paired":
                bundle = root / f"work/selective-inputs/scan{s}/{case}/inputs.npz"
                with np.load(bundle) as z:
                    ids, raw = z["view_ids"], z["raw"]
                with np.load(root / f"work/field-observations/scan{s}/{case}/targets.npz") as z:
                    canonical = z["canonical"]
                for arm in (*ARMS, "raw"):
                    target = sub / arm
                    target.mkdir(parents=True, exist_ok=True)
                    if arm == "raw":
                        for v, im in zip(ids, raw):
                            Image.fromarray(im).save(target / f"{v:03}.png")
                    else:
                        predict(bundle, out / f"{arm}.pt", target)
                    for v, y in zip(ids, canonical):
                        metrics[s, case, arm, v] = photo_metrics(read(target / f"{v:03}.png"), y)
            else:
                for arm in (*ARMS, "mixed_raw"):
                    family = "extension-runs" if arm == "mixed_raw" else "selective-runs"
                    for seed in (0, 1, 2):
                        ev = root / f"work/{family}-{s}/seed_{seed}/{arm}/evaluation_6000"
                        name = f"{arm}_seed{seed}"
                        info = json.loads((ev / "metrics.json").read_text())
                        for v in cfg["heldout_views"]:
                            file = f"render_{v:03}.png"
                            link(ev / file, sub / name / "evaluation" / file)
                            metrics[s, case, name, v] = info["views"][str(v)]["heldout_rgb"]
    rows, meta = evaluate([cache], root / "work/data", "cuda")
    for row in rows:
        m = metrics[row["scene"], row["case"], row["method"], row["view"]]
        row.update({k: m[k] for k in ("psnr_db", "exact", "ssim", "gradient_mae")})
    assert len(rows) == len(metrics)
    with (out / f"rgb_{stage}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (out / f"rgb_{stage}_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["paired", "heldout"])
    a = p.parse_args()
    torch.set_num_threads(2)
    measure(a.root, a.stage)
