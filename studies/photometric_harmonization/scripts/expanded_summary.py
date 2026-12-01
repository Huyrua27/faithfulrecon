"""Join equal-scene means for input quality, geometry and held-out rendering."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from replicate_training_seeds import read_json


def summarize(root):
    out = root / "outputs/expanded_preprocessing"
    photo = (
        pd.read_csv(root / "outputs/tone_residual/photo_summary.csv")
        .set_index("arm")
        .rename(
            columns={
                "pooled_rmse": "input_rmse",
                "pooled_psnr_db": "input_psnr_db",
                "mean_ssim": "input_ssim",
                "mean_lpips_vgg": "input_lpips",
            }
        )
    )
    photo = photo[["input_rmse", "input_psnr_db", "input_ssim", "input_lpips"]].copy()
    context = pd.read_csv(out / "classical_and_learned_photometry.csv")
    for arm, group in context.groupby("arm"):
        assert group.scene.nunique() == 6
        rmse = group.rmse.mean()
        if arm in photo.index:
            np.testing.assert_allclose(rmse, photo.loc[arm, "input_rmse"], atol=1e-7)
        else:
            photo.loc[arm, "input_rmse"] = rmse
            if (group.rmse > 0).all():
                photo.loc[arm, "input_psnr_db"] = (-20 * np.log10(group.rmse)).mean()
            per_scene_ssim = []
            for scene in group.scene:
                metrics = read_json(root / f"work/extension-base/scan{scene}/photos.json")["metrics"][arm]
                per_scene_ssim.append(
                    np.mean([v["ssim"] for camera, v in metrics["paired"].items() if int(camera) != 18])
                )
            photo.loc[arm, "input_ssim"] = np.mean(per_scene_ssim)
    classical = pd.read_csv(root / "outputs/tone_residual/classical_six_scenes.csv")
    classical["arm"] = classical.arm.replace({"local": "global_local"})
    for arm, group in classical.groupby("arm"):
        assert group.scene.nunique() == 6
        if arm in photo.index:
            np.testing.assert_allclose(group.pooled_rmse.mean(), photo.loc[arm, "input_rmse"], atol=1e-7)
        photo.loc[arm, ["input_rmse", "input_psnr_db", "input_ssim"]] = (
            group[["pooled_rmse", "pooled_psnr_db", "mean_ssim"]].mean().to_numpy()
        )
    photo["input_scenes"] = 6
    photo["privileged_targets"] = photo.index.isin(["canonical", "oracle_luma"])
    main = pd.read_csv(out / "geometry_by_seed.csv")
    canonical = pd.read_csv(out / "canonical_by_seed.csv")
    regions = ["full scan", "object"]
    models = pd.concat([main, canonical], ignore_index=True)
    summary = photo.copy()
    for arm, rows in models.groupby("arm"):
        summary.loc[arm, "geometry_scenes"] = rows.scene.nunique()
        for region in regions:
            g = (
                rows[rows.region == region]
                .groupby("scene")[["mae_mm", "opacity20", "coverage"]]
                .mean()
                .mean()
            )
            for metric in g.index:
                label = f"{region.replace(' ','_')}_{metric}"
                summary.loc[arm, label] = g.loc[metric]
    rgb = pd.read_csv(out / "rgb_heldout.csv")
    image = rgb.groupby(["scene", "arm", "seed"])[["psnr_db", "ssim", "lpips"]].mean()
    image = image.groupby(["scene", "arm"]).mean().groupby("arm").mean().add_prefix("heldout_")
    summary = summary.join(image)
    summary.to_csv(out / "overall_metrics.csv")
    print(summary.loc[["raw", "selective", "tone_residual", "canonical"]].round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root.resolve())
