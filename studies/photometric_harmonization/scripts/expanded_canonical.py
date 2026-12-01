"""Audit the privileged true-photograph control against the two completed primary arms."""

import argparse
from pathlib import Path
import sys

import pandas as pd
import torch

from expanded_geometry import SCENES
from expanded_score import collect
from replicate_training_seeds import write_json
from summarize_gate import compare


def main(root):
    torch.set_num_threads(2)
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    dest = root / "outputs/expanded_preprocessing"
    refs = pd.read_csv(dest / "geometry_by_seed.csv").query("arm in ['raw','tone_residual']")
    rows, models, audit = [], [], {}
    for s in SCENES:
        _, views, records, proof = collect(root, s, ("canonical",))
        rows.extend(views)
        models.extend(records)
        audit[str(s)] = proof
    assert len(models) == 18 and len(rows) == 162
    df = pd.DataFrame(rows)
    df.to_csv(dest / "canonical_by_camera.csv", index=False)
    pd.DataFrame(models).to_csv(dest / "canonical_models.csv", index=False)
    keys = ["scene", "region", "arm", "seed"]
    seeds = (
        df.groupby(keys)[["mae_mm", "opacity20", "coverage", "bias_mm", "psnr_db", "ssim"]]
        .mean()
        .reset_index()
        .assign(step=6000)
    )
    seeds.to_csv(dest / "canonical_by_seed.csv", index=False)
    pairs = []
    for (scene, region), g in pd.concat([refs, seeds]).groupby(["scene", "region"]):
        for ref in ("raw", "tone_residual"):
            row = compare(g.to_dict("records"), "canonical", ref, scene)
            assert row["n_seed"] == 3
            pairs.append(dict(region=region, **row))
    pd.DataFrame(pairs).to_csv(dest / "canonical_comparisons.csv", index=False)
    write_json(dest / "canonical_audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
