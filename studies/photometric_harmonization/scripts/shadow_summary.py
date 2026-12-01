"""Join equal-object image scores, shadow diagnostics, held-out RGB and scanned geometry."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from shadow_geometry import ARMS, SCENES
from replicate_training_seeds import read_json, sha256


def main(root):
    out = root / "outputs/shadow_brightening"
    decision = read_json(out / "geometry_verdict.json")
    for name, checksum in decision["file_sha256"].items():
        assert sha256(out / name) == checksum
    models = out / "model"
    photos = pd.concat([pd.read_csv(models / f"photo_by_scene_{scene}.csv") for scene in SCENES])
    whole = (
        photos[photos.arm.isin(ARMS)]
        .groupby("arm")[["pooled_rmse", "pooled_psnr_db", "ssim", "saturated_fraction"]]
        .mean()
    )
    whole = whole.rename(
        columns={"pooled_rmse": "input_rmse", "pooled_psnr_db": "input_psnr_db", "ssim": "input_ssim"}
    )
    shadows = pd.read_csv(out / "shadow_region_summary.csv")
    arms = shadows[shadows.arm.isin(ARMS)].pivot(index="arm", columns="subset", values="rmse")
    np.testing.assert_allclose(whole.input_rmse, arms.whole.reindex(whole.index), atol=1e-7)
    summary = whole.join(arms[["darkened", "darkened_supported"]].add_suffix("_rmse"))
    perceptual = pd.read_csv(models / "photo_summary.csv").set_index("arm").mean_lpips_vgg
    summary["input_lpips_vgg"] = perceptual.reindex(summary.index)
    assert summary.input_lpips_vgg.notna().all()
    geometry = pd.read_csv(out / "geometry_by_scene.csv")
    for region, rows in geometry.groupby("region"):
        assert len(rows) == len(SCENES) * len(ARMS)
        stats = rows.groupby("arm")[["mae_mm", "opacity20", "coverage", "bias_mm"]].mean()
        summary = summary.join(stats.add_prefix(region.replace(" ", "_") + "_"))
    rgb = pd.read_csv(out / "rgb_by_scene.csv").groupby("arm")[["psnr_db", "ssim"]].mean()
    summary = summary.join(rgb.add_prefix("heldout_")).loc[list(ARMS)]
    summary.to_csv(out / "overall.csv")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root.resolve())
